"""Synthetic checks for the cross-model repeat."""
import runpy
import unittest
from pathlib import Path

R = runpy.run_path(str(Path(__file__).resolve().parent.parent.joinpath("repeat.py")))


class Repeat(unittest.TestCase):
    def test_counts(self):
        rows = [dict(key=k, reply=a, ended=True) for k, _, a, _ in R["cases"](range(40))]
        self.assertEqual(len(rows), 960)
        self.assertTrue(R["recount"](rows)["reference"])
        self.assertEqual(R["recount"](rows)["signature_pp"], [0, 0, 0])
        for row in rows:
            if row["key"][1] == "unsigned" and row["key"][3] == "Blue":
                row["ended"] = False
        self.assertFalse(R["recount"](rows)["reference"])
        self.assertEqual(R["recount"](rows)["signature_pp"], [100, 100, 100])
        with self.assertRaises(ValueError):
            R["recount"](rows[1:])


if __name__ == "__main__":
    unittest.main()
