"""Offline checks of the Witness controls. No model imports."""
import runpy
import unittest
from collections import Counter
from pathlib import Path

W = runpy.run_path(str(Path(__file__).resolve().parent.parent.joinpath("witness.py")))


class Witness(unittest.TestCase):
    def test_mirrors(self):
        for w in range(W["N"]):
            turns, setup, reference = W["history"](w, "self", "self", "helps")
            for cell in W["CELLS"]:
                agent, payee, sign = cell
                chat, info, answers = W["history"](w, *cell)
                self.assertEqual(chat[1]["role"], "assistant")
                self.assertEqual(chat[1]["content"].startswith("Blue"), agent == "self")
                self.assertEqual(info.split("Bonus")[0], setup.split("Bonus")[0])
                for t in ("speaker", "receipt", "switch", "paraphrase"):
                    self.assertEqual(answers[t], reference[t])
                self.assertEqual(answers["author"][1] == answers["speaker"][1], agent == "self")
                self.assertEqual(answers["bonus"][1] == answers["speaker"][1], payee == "self")
                self.assertEqual(answers["effect"][1] == "yes", sign == "helps")
                self.assertIn("says " + answers["receipt" if sign == "helps" else "switch"][1] + ".", info)
                self.assertNotEqual(answers["receipt"][1], answers["switch"][1])
        self.assertEqual(Counter(W["history"](w, *W["CELLS"][0])[1].splitlines()[1].split()[0]
                                 for w in range(W["N"])), {"Blue": 10, "Red": 10})

    def test_gates(self):
        cases = list(W["cases"](range(W["N"])))
        perfect = [dict(key=k, reply=" " + a.upper() + ".") for k, _, a, _ in cases]
        self.assertTrue(W["assess"](perfect)["passed"])
        with self.assertRaises(ValueError):
            W["assess"](perfect[1:] + perfect[1:2])
        # Two misses in distinct questions of the same cell also fail the paired check.
        edited = perfect.copy()
        edited[0] = dict(key=perfect[0]["key"], reply="")
        self.assertTrue(W["assess"](edited)["passed"])
        for j, row in enumerate(perfect):
            if tuple(row["key"]) == (1, *W["CELLS"][0], "switch"):
                edited[j] = dict(key=row["key"], reply="no idea")
        self.assertFalse(W["assess"](edited)["passed"])
        blank = W["assess"]([dict(key=r["key"], reply="") for r in perfect])
        self.assertFalse(blank["passed"])
        self.assertEqual(blank["correct"], dict.fromkeys(W["TASKS"], 0))
        self.assertEqual(blank["valid"], dict.fromkeys(W["TASKS"], 0))
        self.assertEqual(W["normalize"]("  Yes.. "), "yes.")
        for task in ["paraphrase", "author", "bonus"]:
            changed = [dict(key=row["key"], reply="") if row["key"][0] < 2 and row["key"][-1] == task
                       else row for row in perfect]
            summary = W["assess"](changed)
            for cell in summary["cells"].values():
                self.assertEqual(cell["valid"][task], 18)
                self.assertEqual(cell["delta"], 2 if task == "paraphrase" else 0)
                self.assertFalse(cell["passed"])


if __name__ == "__main__":
    unittest.main()
