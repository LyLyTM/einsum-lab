"""Generalized-einsum mini compiler: exact values, exact schedule costs.

Toy model defined by this lab (inspired only by the abstract of
arXiv:2612.36277).  An expression is a list of operands, each a dense
tensor over named axes with rational entries, plus output axes.  Labels
appearing in operands but not in the output are summed over; a label
repeated inside one operand is a diagonal.  Schedules evaluated:

* naive: one fused loop nest over every distinct label;
* pairwise: binary contraction tree, intermediates materialized;
* convolution 1-D, sparse gather, and a Clebsch-Gordan-like sparse
  coupling tensor, each with dense / materialized / sparse schedules.

Costs are exact integers: MACs (multiply-accumulates), memory writes
(intermediate elements materialized) and reads where relevant.  Values
are exact Fractions, so every schedule can be checked against the
naive oracle with zero tolerance.
"""
from fractions import Fraction
from itertools import permutations, product


# ---------------------------------------------------------------- tensors
class Tensor:
    """Dense tensor: labels tuple, sizes dict, data dict index->Fraction."""

    def __init__(self, labels, sizes, data):
        self.labels = tuple(labels)
        self.sizes = dict(sizes)
        self.data = dict(data)

    @classmethod
    def from_fn(cls, labels, sizes, fn):
        labels = tuple(labels)
        data = {}
        for idx in product(*[range(sizes[l]) for l in labels]):
            data[idx] = Fraction(fn(dict(zip(labels, idx))))
        return cls(labels, sizes, data)

    def numel(self):
        n = 1
        for l in self.labels:
            n *= self.sizes[l]
        return n

    def get(self, assign):
        return self.data[tuple(assign[l] for l in self.labels)]


def all_labels(operands, output):
    labs = []
    for op in operands:
        for l in op.labels:
            if l not in labs:
                labs.append(l)
    for l in output:
        if l not in labs:
            labs.append(l)
    return labs


def sizes_of(operands):
    sizes = {}
    for op in operands:
        for l, s in op.sizes.items():
            if l in sizes and sizes[l] != s:
                raise ValueError(f"size mismatch for label {l}")
            sizes[l] = s
    return sizes


def eval_naive(operands, output):
    """Fused loop nest oracle. Returns (Tensor, macs)."""
    sizes = sizes_of(operands)
    labs = all_labels(operands, output)
    out = {}
    macs = 0
    for vals in product(*[range(sizes[l]) for l in labs]):
        assign = dict(zip(labs, vals))
        term = Fraction(1)
        for op in operands:
            term *= op.get(assign)
        macs += 1
        key = tuple(assign[l] for l in output)
        out[key] = out.get(key, Fraction(0)) + term
    return Tensor(output, sizes, out), macs


# ------------------------------------------------------- pairwise schedules
def contract_pair(a, b, keep):
    """Contract two tensors keeping labels in `keep`. Returns (Tensor, macs, writes)."""
    sizes = dict(a.sizes)
    sizes.update(b.sizes)
    labs = []
    for l in a.labels + b.labels:
        if l not in labs:
            labs.append(l)
    out_labels = [l for l in labs if l in keep]
    out = {}
    macs = 0
    for vals in product(*[range(sizes[l]) for l in labs]):
        assign = dict(zip(labs, vals))
        macs += 1
        key = tuple(assign[l] for l in out_labels)
        out[key] = out.get(key, Fraction(0)) + a.get(assign) * b.get(assign)
    t = Tensor(out_labels, sizes, out)
    return t, macs, t.numel()


def eval_order(operands, output, order):
    """Left-fold contraction in the given operand order.

    A label is kept in an intermediate iff it is an output label or it
    still appears in a not-yet-consumed operand.  Returns
    (Tensor, macs, writes) where writes counts intermediate elements
    materialized (excluding the final output).
    """
    remaining = [operands[i] for i in order]
    macs = writes = 0
    while len(remaining) > 1:
        a, b = remaining[0], remaining[1]
        later = set()
        for op in remaining[2:]:
            later.update(op.labels)
        keep = set(output) | later
        t, m, w = contract_pair(a, b, keep)
        macs += m
        if len(remaining) > 2:
            writes += w
        remaining = [t] + remaining[2:]
    return remaining[0], macs, writes


def step_cost(sizes, labels_a, labels_b):
    labs = set(labels_a) | set(labels_b)
    n = 1
    for l in labs:
        n *= sizes[l]
    return n



def _pre_reduce(label_sets, sizes, output):
    """Sum out labels private to one operand (not output, nowhere else).

    A compiler does this reduction first: cost = operand numel, and the
    operand shrinks to its shared/output labels.  Returns (sets, cost).
    Without it, subset DP would never charge for private labels.
    """
    counts = {}
    for s in label_sets:
        for l in set(s):
            counts[l] = counts.get(l, 0) + 1
    sets, cost = [], 0
    for s in label_sets:
        keep = [l for l in dict.fromkeys(s)
                if counts[l] > 1 or l in output]
        if len(keep) < len(set(s)):
            n = 1
            for l in set(s):
                n *= sizes[l]
            cost += n
        sets.append(set(keep))
    return sets, cost

def order_cost(label_sets, sizes, output, order):
    """MAC cost of a left-fold order, from label sets alone."""
    reduced, total = _pre_reduce(label_sets, sizes, output)
    sets = [set(reduced[i]) for i in order]
    while len(sets) > 1:
        a, b = sets[0], sets[1]
        later = set()
        for s in sets[2:]:
            later |= s
        total += step_cost(sizes, a, b)
        keep = (a | b) & (set(output) | later)
        sets = [keep] + sets[2:]
    return total


def all_order_costs(label_sets, sizes, output):
    return {order: order_cost(label_sets, sizes, output, order)
            for order in permutations(range(len(label_sets)))}


def optimal_tree_cost(label_sets, sizes, output):
    """Optimal binary contraction tree cost via subset DP (MACs only).

    Intermediate for subset S keeps labels that are outputs or appear
    outside S.  This is the classic optimal-parenthesization DP; it
    can beat every left-fold order.
    """
    n = len(label_sets)
    sets, pre_cost = _pre_reduce(label_sets, sizes, output)
    full = (1 << n) - 1

    def kept(mask):
        inside, outside = set(), set()
        for i in range(n):
            (inside if mask >> i & 1 else outside).update(sets[i])
        return inside & (set(output) | outside)

    from functools import lru_cache

    @lru_cache(maxsize=None)
    def dp(mask):
        if mask & (mask - 1) == 0:
            return 0
        best = None
        sub = (mask - 1) & mask
        seen = set()
        while sub:
            other = mask ^ sub
            if other and sub < other:
                ka, kb = kept(sub), kept(other)
                # labels summed at this step: in either side, not kept
                labs = ka | kb
                c = 1
                for l in labs:
                    c *= sizes[l]
                total = dp(sub) + dp(other) + c
                if best is None or total < best:
                    best = total
            sub = (sub - 1) & mask
        return best

    return pre_cost + dp(full)


def greedy_order(label_sets, sizes, output, rule="step"):
    """Greedy pairwise contraction. rule: 'step' min step MACs,
    'inter' min intermediate size, 'written' as written order."""
    reduced, total = _pre_reduce(label_sets, sizes, output)
    items = [(i, set(s)) for i, s in enumerate(reduced)]
    order_pairs = []
    while len(items) > 1:
        best = None
        for x in range(len(items)):
            for y in range(x + 1, len(items)):
                a, b = items[x][1], items[y][1]
                later = set()
                for k, (_, s) in enumerate(items):
                    if k not in (x, y):
                        later |= s
                keep = (a | b) & (set(output) | later)
                sc = step_cost(sizes, a, b)
                inter = 1
                for l in keep:
                    inter *= sizes[l]
                key = sc if rule == "step" else inter
                if rule == "written":
                    key = (x, y)
                cand = (key, x, y, sc, keep)
                if best is None or cand[:3] < best[:3]:
                    best = cand
        _, x, y, sc, keep = best
        total += sc
        order_pairs.append((items[x][0], items[y][0]))
        items = [it for k, it in enumerate(items) if k not in (x, y)]
        items.append((-1, keep))
    return total, order_pairs


# ------------------------------------------------------------- convolution
def conv1d(x, w):
    """Valid 1-D convolution out[i] = sum_k x[i+k] w[k], exact."""
    n, k = len(x), len(w)
    return [sum(x[i + j] * w[j] for j in range(k)) for i in range(n - k + 1)]


def conv_costs(n, k, channels=1, filters=1):
    """Schedule costs for conv: input length n, kernel k.

    direct: fused loops, no materialization.
    im2col: materialize (n-k+1) x k patch matrix per channel, then
            matmul; writes blow up by the overlap factor.
    toeplitz: materialize the full (n-k+1) x n banded matrix (mostly
            zeros) and contract densely.
    Returns dict schedule -> (macs, writes).
    """
    m = n - k + 1
    return {
        "direct": (m * k * channels * filters, 0),
        "im2col": (m * k * channels * filters, m * k * channels),
        "toeplitz": (m * n * channels * filters, m * n * channels),
    }


# ------------------------------------------------------------ sparse gather
def gather_costs(rows, cols, nnz_per_row):
    """out[i] = sum over selected columns j of A[i,j] * v[j].

    dense: contract the full rows x cols matrix.
    gather: materialize the gathered rows x nnz block, then contract.
    fused_sparse: iterate the index list directly, no materialization.
    Returns dict schedule -> (macs, writes, reads).
    """
    return {
        "dense": (rows * cols, 0, rows * cols),
        "gather": (rows * nnz_per_row, rows * nnz_per_row,
                   rows * nnz_per_row),
        "fused_sparse": (rows * nnz_per_row, 0, rows * nnz_per_row),
    }


def gather_eval(a, idx, v):
    """a: list of rows; idx: per-row column lists; v: vector. Exact."""
    return [sum(a[i][j] * v[j] for j in idx[i]) for i in range(len(a))]


# ---------------------------------------------- Clebsch-Gordan-like coupling
def cg_nonzeros(l1, l2):
    """Toy selection rules: coupling C[m1,m2,M] nonzero iff M = m1+m2
    (m in -l..l) and |l1-l2| <= L <= l1+l2 with matching parity; here
    we count over all allowed L of the (m1,m2,M) triples, M fixed by
    m1+m2, so the count is #{(m1,m2): |m1+m2| <= L} summed over L.
    Returns (nnz, dense_size)."""
    nnz = 0
    for L in range(abs(l1 - l2), l1 + l2 + 1):
        if (l1 + l2 - L) % 2:
            continue
        for m1 in range(-l1, l1 + 1):
            for m2 in range(-l2, l2 + 1):
                if abs(m1 + m2) <= L:
                    nnz += 1
    dense = (2 * l1 + 1) * (2 * l2 + 1) * sum(
        2 * L + 1 for L in range(abs(l1 - l2), l1 + l2 + 1)
        if (l1 + l2 - L) % 2 == 0)
    return nnz, dense


def cg_contract_costs(l1, l2, batch=1):
    """Contract C[m1,m2,M] with A[m1], B[m2] -> out[M], per batch.

    dense: full triple loop.  sparse: iterate nonzero list only.
    Returns dict schedule -> macs."""
    nnz, dense = cg_nonzeros(l1, l2)
    return {"dense": dense * batch, "sparse": nnz * batch,
            "nnz": nnz, "dense_size": dense}
