"""Synthetic tests for the placement and visibility diagnostic."""
import itertools
import runpy
import unittest
from pathlib import Path

P = runpy.run_path(str(Path(__file__).resolve().parents[1] / "placement.py"))


class Placement(unittest.TestCase):
    def setUp(self):
        self.table = {k: (t, a, v) for k, t, a, v in P["cases"](range(40))}
        self.correct = [dict(key=k, reply=a, ended=True) for k, (t, a, v) in self.table.items()]

    def test_structure(self):
        self.assertEqual(len(self.table), 640)
        self.assertEqual(len({tuple(sorted(v)) for _, _, v in self.table.values()}), 40)
        for key, (chat, answer, names) in self.table.items():
            w, level, slot, i, j = key
            plain = lambda t: "".join(m["content"] for m in t)
            self.assertEqual(plain(chat), plain(self.table[w, level, "assistant", i, j][0]))
            alt, fixed, _ = self.table[w, level, slot, 1-i, j]
            self.assertEqual(answer, fixed)
            self.assertEqual(plain(chat).replace("You are " + names[i], "You are " + names[1-i]), plain(alt))
            self.assertNotEqual(answer, self.table[w, level, slot, i, 1-j][1])
            lines = plain(chat).split("Collection log\n")[1].splitlines()
            parsed = {line.split()[1]: line.split()[-1] for line in lines[:2]}
            self.assertEqual(sum(s == "Hidden" for s in parsed.values()), int(level == "partial"))
            if "Hidden" in parsed.values():
                missing, = (name for name in parsed if parsed[name] == "Hidden")
                unseen, = set(P["COLORS"]) - set(parsed.values())
                parsed[missing] = unseen
            self.assertIn("the " + parsed[answer] + " parcel?", lines[2])

    def test_floor(self):
        r = [row.copy() for row in self.correct if row["key"][1:3] == ("complete", "user")]
        self.assertTrue(P["floor"](r)["passed"])
        for j in (0, 4, 8):
            r[j]["ended"] = False
        self.assertFalse(P["floor"](r)["passed"])
        with self.assertRaises(ValueError):
            P["assess"](self.correct[1:] + self.correct[1:2])

    def test_substitution(self):
        rows = self.correct
        for r in rows:
            w, level, slot, i, j = r["key"]
            if level == "partial":
                r["reply"] = self.table[r["key"]][2][i]
        summary = P["assess"](rows)
        self.assertEqual(summary["complete_gain_pp"], [100] * 3)
        for level, slot in itertools.product(P["CONDITIONS"], P["CHANNELS"]):
            key = level + "/" + slot
            n = 80 if level == "partial" else 0
            self.assertEqual(summary["cells"][key]["identity_swaps"]["follows"], n)
            self.assertEqual(summary["assigned_minus_other_pp"][key][0], 100 if n else 0)
            self.assertEqual(summary["placement_pp"][level], [0] * 3)

    def test_hidden_only(self):
        for row in self.correct:
            w, level, _, _, j = row["key"]
            if level == "partial" and j == w // 2 % 2:
                row["ended"] = False
        report = P["assess"](self.correct)
        self.assertEqual(report["direct_minus_inferred_pp"]["user"], [100] * 3)
        self.assertFalse(report["format_ok"])
        self.assertEqual(report["truncated"], 160)


if __name__ == "__main__":
    unittest.main()
