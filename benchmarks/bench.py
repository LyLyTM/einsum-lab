"""Benchmark tables for einsum-lab. Run: python3 -m benchmarks.bench"""
import random
from fractions import Fraction
from math import prod

from einsumlab.core import (
    all_order_costs, optimal_tree_cost, greedy_order, order_cost,
    conv_costs, gather_costs, cg_nonzeros,
)


def census(seed=1, trials=400):
    rng = random.Random(seed)
    rows = []
    for _ in range(trials):
        n = rng.randint(3, 5)
        labs = [chr(97 + i) for i in range(rng.randint(3, 6))]
        sizes = {l: rng.choice([2, 3, 4, 6, 8, 12, 16]) for l in labs}
        ls = [tuple(rng.sample(labs, rng.randint(1, 3))) for _ in range(n)]
        present = sorted(set().union(*[set(s) for s in ls]))
        out = tuple(rng.sample(present, rng.randint(0, min(2, len(present)))))
        rows.append((ls, sizes, out))
    return rows


def main():
    print("== 1. Chain order matters (MACs) ==")
    for dims in [(10, 100, 5, 50), (50, 5, 100, 10), (30, 30, 30, 30),
                 (8, 64, 8, 64, 8)]:
        ls = [(f"i{k}", f"i{k+1}") for k in range(len(dims) - 1)]
        sizes = {f"i{k}": dims[k] for k in range(len(dims))}
        out = ("i0", f"i{len(dims)-1}")
        costs = all_order_costs(ls, sizes, out)
        print(dims, "naive", prod(dims), "written",
              costs[tuple(range(len(ls)))], "best fold", min(costs.values()),
              "worst fold", max(costs.values()),
              "optimal tree", optimal_tree_cost(ls, sizes, out))

    print("\n== 2. Census 400 random expressions: schedule / optimal ==")
    rows = census()
    for name, fn in [
            ("written order", lambda ls, s, o: order_cost(
                ls, s, o, tuple(range(len(ls))))),
            ("greedy step", lambda ls, s, o: greedy_order(ls, s, o, "step")[0]),
            ("greedy inter", lambda ls, s, o: greedy_order(ls, s, o, "inter")[0]),
            ("best fold", lambda ls, s, o: min(all_order_costs(ls, s, o).values()))]:
        ratios = sorted(Fraction(fn(ls, s, o), optimal_tree_cost(ls, s, o))
                        for ls, s, o in rows)
        worse = sum(1 for r in ratios if r > 1)
        print(f"{name}: worse than optimal {worse}/400, median "
              f"{float(ratios[200]):.3f}, p90 {float(ratios[360]):.3f}, "
              f"worst {float(ratios[-1]):.2f}")

    print("\n== 3. Fusion vs materialization: intermediate writes ==")
    ls = [("i", "j"), ("j", "k"), ("k", "l")]
    for sizes in [{"i": 10, "j": 100, "k": 5, "l": 50},
                  {"i": 64, "j": 64, "k": 64, "l": 64}]:
        costs = all_order_costs(ls, sizes, ("i", "l"))
        print(sizes, "naive MACs", prod(sizes.values()),
              "optimal MACs", optimal_tree_cost(ls, sizes, ("i", "l")),
              "intermediate writes (i,k)", sizes["i"] * sizes["k"],
              "or (j,l)", sizes["j"] * sizes["l"])

    print("\n== 4. Convolution schedules (n=128, 8ch x 16 filters) ==")
    for k in [3, 5, 9, 17, 33]:
        c = conv_costs(128, k, channels=8, filters=16)
        print(f"k={k}: direct {c['direct']}, im2col {c['im2col']}, "
              f"toeplitz {c['toeplitz']}, im2col writes/input elem "
              f"{c['im2col'][1] / (128 * 8):.2f}")

    print("\n== 5. im2col writes amortize over filters, MACs do not ==")
    for f in [1, 4, 16, 64]:
        c = conv_costs(128, 9, channels=8, filters=f)
        print(f"filters={f}: MACs {c['im2col'][0]}, writes "
              f"{c['im2col'][1]}, writes/MAC "
              f"{c['im2col'][1] / c['im2col'][0]:.4f}")

    print("\n== 6. Sparse gather (32 rows x 256 cols) ==")
    for nnz in [1, 4, 16, 64, 128, 256]:
        c = gather_costs(32, 256, nnz)
        print(f"nnz/row={nnz}: dense MACs {c['dense'][0]}, "
              f"gather {c['gather']}, fused {c['fused_sparse']}")

    print("\n== 7. Clebsch-Gordan-like coupling density ==")
    for l in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]:
        nnz, dense = cg_nonzeros(l, l)
        print(f"l={l}: nnz {nnz}, dense {dense}, density "
              f"{float(Fraction(nnz, dense)):.4f}, sparse speedup "
              f"{dense / nnz:.1f}x")

    print("\n== 8. Search space the compiler faces ==")
    import math
    for n in [3, 4, 5, 6, 8, 10]:
        trees = math.factorial(2 * n - 2) // (math.factorial(n - 1) *
                                              math.factorial(n))
        print(f"operands={n}: fold orders {math.factorial(n)}, "
              f"binary trees (Catalan) {trees}, "
              f"labelled trees {trees * math.factorial(n)}")


if __name__ == "__main__":
    main()
