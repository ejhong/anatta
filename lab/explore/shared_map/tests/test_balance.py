"""Synthetic fixtures only. No factual items, network, models or saved results."""
import runpy
import unittest
from collections import Counter
from pathlib import Path

LIB = runpy.run_path(str(Path(__file__).resolve().parent.parent.joinpath("balance.py")))
Subject, plan = LIB["Subject"], LIB["plan"]


class Matching(unittest.TestCase):
    def setUp(self):
        self.quota = {("c1", 1, 2): 4, ("c2", 2, 2): 3}
        self.rows = [Subject(f"{cat}-{i}-{s[0]}", cat, *s) for s in self.quota
                     for cat in ["a", "b", "c", "d"] for i in range(9)]
        self.params = dict(target="a", replacement="b", held_out={"z"}, quota=self.quota, seed=37)

    def test_balanced(self):
        schedules = plan(self.rows, **self.params)
        self.assertEqual(schedules, plan(reversed(self.rows), **self.params))
        table = {r.uid: r for r in self.rows}
        background = None
        for arm, variants in schedules.items():
            desired = {"c", "d", "a" if arm == "included" else "b"}
            for method, (src, dst) in variants.items():
                for side in (src, dst):
                    self.assertEqual(len(side), len(set(side)))
                    self.assertEqual(Counter((table[x].category, table[x].stratum) for x in side),
                                     {(c, s): n for c in desired for s, n in self.quota.items()})
                self.assertEqual(set(src), set(variants["paired"][0]))
                if method == "unlabelled_disjoint":
                    self.assertTrue(set(src).isdisjoint(dst))
                else:
                    self.assertEqual(set(src), set(dst))
                    self.assertEqual(src == dst, method == "paired")
            shared = {x for x in variants["paired"][0] if table[x].category in {"c", "d"}}
            if background is not None:
                self.assertEqual(shared, background)
            background = shared

        # For every map and side, preserve all shared subjects in their
        # original positions. The replacement slots must match in both tokenizers.
        for k, variants in schedules["included"].items():
            for left, right in zip(variants, schedules["excluded"][k], strict=True):
                for x, y in zip(left, right, strict=True):
                    self.assertEqual(table[x].stratum, table[y].stratum)
                    if table[x].category == "a":
                        self.assertEqual(table[y].category, "b")
                    else:
                        self.assertEqual(x, y)

    def test_blockers(self):
        for rows in (self.rows[2:], self.rows + self.rows[:1], []):
            with self.assertRaises(ValueError):
                plan(rows, **self.params)
        for change in (dict(held_out={self.rows[0].uid}), dict(quota={}), dict(target="b"), dict(replacement="x")):
            with self.assertRaises(ValueError):
                plan(self.rows, **(self.params | change))


if __name__ == "__main__":
    unittest.main()
