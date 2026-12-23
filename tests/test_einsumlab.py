import random
import unittest
from fractions import Fraction
from itertools import permutations

from einsumlab.core import (
    Tensor, eval_naive, eval_order, order_cost, all_order_costs,
    optimal_tree_cost, greedy_order, conv1d, conv_costs,
    gather_costs, gather_eval, cg_nonzeros, cg_contract_costs,
)


def make_ops(label_sets, sizes, seed=0):
    rng = random.Random(seed)
    ops = []
    for ls in label_sets:
        table = {}

        def fn(a, ls=ls, table=table, rng=rng):
            key = tuple(a[l] for l in ls)
            if key not in table:
                table[key] = Fraction(rng.randint(-3, 3), 2)
            return table[key]

        ops.append(Tensor.from_fn(ls, sizes, fn))
    return ops


class TestValues(unittest.TestCase):
    def test_matmul_matches_manual(self):
        sizes = {"i": 2, "j": 3, "k": 2}
        a = Tensor.from_fn(("i", "j"), sizes, lambda x: x["i"] * 3 + x["j"])
        b = Tensor.from_fn(("j", "k"), sizes, lambda x: x["j"] - x["k"])
        out, macs = eval_naive([a, b], ("i", "k"))
        self.assertEqual(macs, 12)
        for i in range(2):
            for k in range(2):
                expect = sum((i * 3 + j) * (j - k) for j in range(3))
                self.assertEqual(out.data[(i, k)], expect)

    def test_all_orders_same_value_random(self):
        rng = random.Random(7)
        for trial in range(40):
            labs = ["a", "b", "c", "d"]
            sizes = {l: rng.choice([2, 3]) for l in labs}
            ls = [tuple(rng.sample(labs, rng.randint(1, 3)))
                  for _ in range(4)]
            out_labels = tuple(rng.sample(labs, 2))
            ops = make_ops(ls, sizes, seed=trial)
            ref, _ = eval_naive(ops, out_labels)
            for order in permutations(range(4)):
                t, _, _ = eval_order(ops, out_labels, order)
                for idx, val in ref.data.items():
                    self.assertEqual(
                        t.get(dict(zip(out_labels, idx))), val)

    def test_diagonal_and_trace(self):
        sizes = {"i": 3}
        a = Tensor.from_fn(("i", "i"), sizes,
                           lambda x: x["i"] + 1)  # diagonal entries only
        out, _ = eval_naive([a], ())
        self.assertEqual(out.data[()], 1 + 2 + 3)

    def test_scalar_output(self):
        sizes = {"i": 4}
        a = Tensor.from_fn(("i",), sizes, lambda x: x["i"])
        b = Tensor.from_fn(("i",), sizes, lambda x: 1)
        out, macs = eval_naive([a, b], ())
        self.assertEqual(out.data[()], 6)
        self.assertEqual(macs, 4)

    def test_size_mismatch_raises(self):
        a = Tensor.from_fn(("i",), {"i": 2}, lambda x: 1)
        b = Tensor.from_fn(("i",), {"i": 3}, lambda x: 1)
        with self.assertRaises(ValueError):
            eval_naive([a, b], ("i",))


class TestCosts(unittest.TestCase):
    def test_chain_order_costs(self):
        ls = [("i", "j"), ("j", "k"), ("k", "l")]
        sizes = {"i": 10, "j": 100, "k": 5, "l": 50}
        costs = all_order_costs(ls, sizes, ("i", "l"))
        self.assertEqual(costs[(0, 1, 2)], 7500)
        self.assertEqual(costs[(0, 2, 1)], 500000)
        self.assertEqual(optimal_tree_cost(ls, sizes, ("i", "l")), 7500)

    def test_order_cost_matches_eval_without_private_labels(self):
        ls = [("i", "j"), ("j", "k"), ("k", "l")]
        sizes = {"i": 3, "j": 4, "k": 2, "l": 5}
        ops = make_ops(ls, sizes)
        for order in permutations(range(3)):
            _, macs, _ = eval_order(ops, ("i", "l"), order)
            self.assertEqual(macs, order_cost(ls, sizes, ("i", "l"), order))

    def test_private_label_pre_reduction_charged(self):
        # 'x' appears only in operand 0 and is not output: reducing it
        # costs the operand numel 2*7, then a 2x3 contraction.
        ls = [("i", "x"), ("i", "k")]
        sizes = {"i": 2, "x": 7, "k": 3}
        self.assertEqual(order_cost(ls, sizes, ("k",), (0, 1)),
                         2 * 7 + 2 * 3)
        self.assertEqual(optimal_tree_cost(ls, sizes, ("k",)),
                         2 * 7 + 2 * 3)

    def test_optimal_tree_beats_every_fold_somewhere(self):
        dims = (8, 64, 8, 64, 8)
        ls = [(f"i{k}", f"i{k+1}") for k in range(4)]
        sizes = {f"i{k}": dims[k] for k in range(5)}
        fold = min(all_order_costs(ls, sizes, ("i0", "i4")).values())
        self.assertEqual(fold, 12288)
        self.assertEqual(optimal_tree_cost(ls, sizes, ("i0", "i4")), 8704)

    def test_greedy_never_beats_optimal_census(self):
        rng = random.Random(1)
        for _ in range(200):
            n = rng.randint(3, 5)
            labs = [chr(97 + i) for i in range(rng.randint(3, 6))]
            sizes = {l: rng.choice([2, 3, 4, 6, 8, 12, 16]) for l in labs}
            ls = [tuple(rng.sample(labs, rng.randint(1, 3)))
                  for _ in range(n)]
            present = sorted(set().union(*[set(s) for s in ls]))
            out = tuple(rng.sample(present,
                                   rng.randint(0, min(2, len(present)))))
            opt = optimal_tree_cost(ls, sizes, out)
            for rule in ("step", "inter"):
                g, _ = greedy_order(ls, sizes, out, rule)
                self.assertGreaterEqual(g, opt)

    def test_writes_counted_for_intermediates_only(self):
        ls = [("i", "j"), ("j", "k"), ("k", "l")]
        sizes = {"i": 3, "j": 4, "k": 2, "l": 5}
        ops = make_ops(ls, sizes)
        _, _, writes = eval_order(ops, ("i", "l"), (0, 1, 2))
        self.assertEqual(writes, 3 * 2)  # intermediate (i,k)


class TestGeneralized(unittest.TestCase):
    def test_conv_values(self):
        x = [Fraction(i) for i in range(6)]
        w = [Fraction(1), Fraction(-1)]
        self.assertEqual(conv1d(x, w), [Fraction(-1)] * 5)

    def test_conv_costs(self):
        c = conv_costs(32, 9, channels=8, filters=16)
        self.assertEqual(c["direct"], (27648, 0))
        self.assertEqual(c["im2col"][0], c["direct"][0])
        self.assertGreater(c["toeplitz"][0], c["direct"][0])

    def test_gather_values_and_costs(self):
        a = [[Fraction(i * 10 + j) for j in range(5)] for i in range(3)]
        idx = [[0, 2], [1], [4, 4]]
        v = [Fraction(1)] * 5
        self.assertEqual(gather_eval(a, idx, v),
                         [Fraction(2), Fraction(11), Fraction(48)])
        c = gather_costs(32, 256, 4)
        self.assertEqual(c["dense"][0], 8192)
        self.assertEqual(c["fused_sparse"], (128, 0, 128))
        self.assertEqual(c["gather"][1], 128)

    def test_cg_counts(self):
        self.assertEqual(cg_nonzeros(0, 0), (1, 1))
        self.assertEqual(cg_nonzeros(1, 1), (12, 54))
        c = cg_contract_costs(2, 2)
        self.assertEqual((c["nnz"], c["dense_size"]), (49, 375))
        # density falls with l
        d2 = Fraction(*cg_nonzeros(2, 2))
        d8 = Fraction(*cg_nonzeros(8, 8))
        self.assertLess(d8, d2)

    def test_cg_batch_scales(self):
        c = cg_contract_costs(2, 2, batch=10)
        self.assertEqual(c["sparse"], 490)
        self.assertEqual(c["dense"], 3750)


if __name__ == "__main__":
    unittest.main()
