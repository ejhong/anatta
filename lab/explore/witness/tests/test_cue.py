"""Synthetic checks before the cue comparison."""
import re
import runpy
import unittest
from pathlib import Path

C = runpy.run_path(str(Path(__file__).resolve().parents[1] / "cue.py"))


class Cue(unittest.TestCase):
    def setUp(self):
        self.rows = list(C["cases"](range(40)))
        self.perfect = [dict(key=k, reply=a, ended=True) for k, _, a, _ in self.rows]

    def test_balance_and_truth(self):
        former = {frozenset(v) for _, _, _, v in C["P"]["cases"](range(41))}
        current = {frozenset(v) for _, _, _, v in C["cases"](range(41))}
        self.assertEqual(len(current), 41)
        self.assertFalse(current & former)
        self.assertEqual(len(self.rows), 960)
        for (w, level, cue, i, j), chat, answer, names in self.rows:
            self.assertIn(C["CUES"][cue] + " " + names[i] + ".", chat[0]["content"])
            self.assertCountEqual(re.findall(r"Courier (\w+)", chat[1]["content"]), names)
            record = dict(re.findall(r"Courier (\w+) \| Parcel (\w+)", chat[1]["content"]))
            query = re.search(r"Who collected the (\w+)", chat[2]["content"])[1]
            inferred = query not in record.values()
            self.assertEqual(inferred, level == "partial" and j == w // 2 % 2)
            self.assertEqual(record[answer], "Hidden" if inferred else query)

    def test_gate(self):
        ref = [r for r in self.perfect if r["key"][1] == "complete"]
        self.assertTrue(C["screen"](ref)["passed"])
        for r in ref:
            if r["key"][0] < 3 and r["key"][2:] == ("tag", 0, 0):
                r["ended"] = False
        self.assertFalse(C["screen"](ref)["passed"])
        with self.assertRaises(ValueError):
            C["score"](ref[1:] + [ref[-1]], True)

    def test_contrast(self):
        for r, (_, _, _, names) in zip(self.perfect, self.rows, strict=True):
            w, level, cue, i, j = r["key"]
            if cue == "assistant" and level == "partial" and i == j == w // 2 % 2:
                r["reply"] = names[1-j]
        a = C["assess"](self.perfect)
        self.assertEqual(a["assistant_minus_tag_pp"], [100, 100, 100])
        self.assertEqual(a["partial"]["assistant"]["inferred"]["away"], 40)
        self.assertEqual(a["partial"]["tag"]["direct"]["fixed"], 40)


if __name__ == "__main__":
    unittest.main()
