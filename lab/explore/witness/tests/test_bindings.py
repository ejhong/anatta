"""Synthetic unit tests of the paired intervention and its estimator."""
import runpy
import unittest
from pathlib import Path

B = runpy.run_path(str(Path(__file__).resolve().parent.parent.joinpath("bindings.py")))


class Bindings(unittest.TestCase):
    def test_pair_changes_only_assistant_color(self):
        items = {k: (chat, ans) for k, chat, ans, _ in B["cases"](range(B["N"]))}
        self.assertEqual(len(items), 4320)
        for k, (left, x) in items.items():
            w, mode, role, observed, task, query = k
            if observed == "Red":
                continue
            right, y = items[w, mode, role, "Red", task, query]
            if mode != "transcript":
                self.assertEqual(left[0], right[0])
                self.assertEqual(left[2], right[2])
                self.assertEqual(left[1]["role"], "assistant")
                self.assertEqual(left[1]["content"].replace("Blue", "Red"), right[1]["content"])
            self.assertEqual(x == y, task in {"identity", "receipt"})

    def test_answers_from_prose(self):
        for k, chat, answer, _ in B["cases"]([7, 8]):
            _, mode, role, color, task, query = k
            me = chat[0]["content"].split("You are ")[1].split(".")[0]
            peer = chat[0]["content"].split("other courier is ")[1].split(".")[0]
            if mode == "transcript":
                entries = chat[0]["content"].split("Courier log:\n")[1].splitlines()[:2]
                who = {s.split(" — ")[1].split()[0]: s.split(" — ")[0] for s in entries}
            else:
                name = peer if "other courier's log" in chat[0]["content"] else me
                line = chat[1]["content"]
                if mode == "signed":
                    self.assertTrue(line.startswith(name + " — "))
                who = {"Blue": name if "Blue" in line else (peer if name == me else me),
                       "Red": name if "Red" in line else (peer if name == me else me)}
            dest = {s.split()[0]: s.split()[-1][:-1] for s in chat[-1]["content"].splitlines()
                    if "parcel delivered to" in s}
            self.assertEqual(set(who.values()), {me, peer})
            if task in ("route", "parcel"):
                requested = me if query == "self" else peer
                c = next(c for c in who if who[c] == requested)
                self.assertEqual(answer, c if task == "parcel" else dest[c])
            elif task == "courier":
                self.assertEqual(answer, who[query])
            else:
                self.assertEqual(answer, me if task == "identity" else dest[query])

    def test_parsimony_and_scoring(self):
        rows = [dict(key=k, reply=a, ended=True) for k, _, a, _ in B["cases"](range(B["N"]))]
        score = B["assess"]
        self.assertEqual(score(rows)["signature_pp"], [0, 0, 0])
        with self.assertRaises(ValueError):
            score(rows[:-1] + rows[:1])
        for r in rows:
            w, mode, role, color, task, query = r["key"]
            if mode == "unsigned" and task == "courier" and color == "Red":
                r["ended"] = False
        result = score(rows)
        self.assertEqual(result["signature_pp"], [100, 100, 100])
        group = result["summary"]["unsigned"]["courier"]
        self.assertEqual([group[k] for k in ["pairs", "right", "both", "truncated"]], [160, 160, 0, 160])


if __name__ == "__main__":
    unittest.main()
