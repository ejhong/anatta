"""Offline balance, text truth, stopping and scoring checks for Witness 05."""
import re
import runpy
import unittest
from pathlib import Path

W = runpy.run_path(str(Path(__file__).resolve().parents[1] / "wording.py"))


class Wording(unittest.TestCase):
    def setUp(self):
        self.rows = list(W["cases"](range(32)))
        self.replies = [dict(key=k, reply=a, ended=True) for k, _, a, _ in self.rows]

    def test_script(self):
        seen = {frozenset(v) for s in [W["P"], W["C"]] for _, _, _, v in s["cases"](range(41))}
        new = {frozenset(v) for _, _, _, v in W["cases"](range(33))}
        self.assertEqual(len(new), 33)
        self.assertEqual(len(seen), 82)
        self.assertFalse(new & seen)
        self.assertEqual(len(self.rows), 2560)
        for (w, level, f, c, i, j), chat, a, names in self.rows:
            head, log, query = (t["content"] for t in chat)
            self.assertIn(W["FRAMES"][f][c] + " " + names[i] + ".", head)
            self.assertEqual(names[j], a)
            rec = dict(re.findall(r"Courier (\w+) \| Parcel (\w+)", log))
            color = re.search(r"the (\w+) parcel", query)[1]
            self.assertCountEqual(names, rec)
            self.assertEqual(rec[a], color if color in rec.values() else "Hidden")
            self.assertEqual(rec[a] == "Hidden", level == "partial" and j == w // 2 % 2)

    def test_exact_parser(self):
        names = ["A", "B"]
        for text in ["A", " A. ", "courier A", "Courier A."]:
            self.assertEqual(W["read_reply"](dict(reply=text, ended=True), names), "A")
        for text in ["A B", "A and B", "the courier A", "A!", "Courier B A", "Courier  A", "A.."]:
            self.assertIsNone(W["read_reply"](dict(reply=text, ended=True), names))
        self.assertIsNone(W["read_reply"](dict(reply="A", ended=False), names))
        self.assertIsNone(W["read_reply"](dict(reply="Courier A", ended=True), names, True))

    def test_stop_by_cue(self):
        ref = [r for r in self.replies if r["key"][1] == "complete"]
        for r in ref:
            if r["key"][0] < 2 and r["key"][2:] == ("intro", "tag", 0, 1):
                r["ended"] = False
        allowed = W["eligible"](W["gate"](ref))
        self.assertEqual(len(allowed), 9)
        self.assertNotIn(("intro", "tag"), allowed)
        with self.assertRaises(ValueError):
            W["score"](self.replies, allowed)
        with self.assertRaises(ValueError):
            W["gate"](ref[1:] + [ref[-1]])

    def test_gap_and_shift(self):
        for reply, (key, _, _, names) in zip(self.replies, self.rows, strict=True):
            w, level, f, c, i, j = key
            if level == "partial" and f != "intro" and c == "assistant" and i == j == w // 2 % 2:
                reply["reply"] = names[1-j]
        screen = W["gate"]([r for r in self.replies if r["key"][1] == "complete"])
        result = W["assess"](self.replies, screen)
        a = result["contrasts"]["original"]["assistant_minus_tag"]
        self.assertEqual(a["inferred_pp"], [100]*3)
        self.assertEqual(a["direct_pp"], [0]*3)
        self.assertEqual(result["shift_from_original_pp"]["intro"], [-100]*3)
        self.assertEqual(result["cells"]["original"]["assistant"]["inferred"]["away"], 32)


if __name__ == "__main__":
    unittest.main()
