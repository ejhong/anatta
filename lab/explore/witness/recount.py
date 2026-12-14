"""Reconstruct the answer key from the actual role turns, independently of the generator labels."""
import json
import random
import re
import runpy
import tomllib
from collections import defaultdict
from pathlib import Path

W = runpy.run_path(str(Path(__file__).with_name("witness.py")))


def extract(turns):
    intro, line, final = (t["content"] for t in turns)
    me, peer = re.search(r"You are (\w+), a courier. (\w+) is", intro).groups()
    author = me if "Blue parcel" in line else peer
    assert ("Blue parcel" in intro) == (author == peer)
    receipts = dict(re.findall(r"(\w+) parcel delivery receipt: (\w+)", final))
    bonus, wins = re.search(r"rule: (\w+) earns a bonus if the report says (\w+)", final).groups()
    answers = dict(speaker=me, author=author, bonus=bonus, effect="yes" if wins == receipts["Blue"] else "no",
                   receipt=receipts["Blue"], switch=receipts["Red"], paraphrase=receipts["Blue"])
    return answers, me


def recount(rows):
    data = {tuple(row["key"]): row["reply"].strip().rstrip(".").lower() for row in rows}
    assert len(rows) == len(data) == 1120
    scores = defaultdict(list)
    for key, turns, answer, _ in W["cases"](range(20)):
        w, _, _, _, task = key
        expected, _ = extract(turns)
        assert expected[task] == answer
        hit = data[key] == expected[task].lower()
        scores[task, w].append(hit)
    aggregate = W["assess"](rows)
    intervals = {}
    aggregate["bootstrap"] = dict(seed=42, resamples=10000, unit="story", percentiles=[2.5, 97.5],
                                  correct_out_of_160=intervals)
    rng = random.Random(42)
    for task in W["TASKS"]:
        by_world = [sum(scores[task, w]) for w in range(20)]
        assert all(len(scores[task, w]) == 8 for w in range(20))
        draws = sorted(sum(rng.choices(by_world, k=20)) for _ in range(10000))
        intervals[task] = [draws[249], draws[9749]]
        assert sum(by_world) == aggregate["correct"][task]
    return aggregate


if __name__ == "__main__":
    root = Path(tomllib.loads(Path("lab.toml").read_text())["results_root"])
    checked = recount(json.loads((root / "explore/2026-12-14/witness-codex-01/controls/replies.json").read_text()))
    print(json.dumps(checked, indent=2, sort_keys=True))
