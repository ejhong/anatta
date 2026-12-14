"""Recount two outcomes from frozen grades, without importing the original analysis.
Run with the lab's Python. Only aggregates and file counts leave this script.
"""
import hashlib
import json
import random
import runpy
import statistics
import tomllib
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PREFIX = "explore/2026-11-22/attractor-msm-s"
ARMS = ("raw", "Nd", "Fd", "F1d")


def read_inputs(root):
    manifest = {}
    for line in (REPO / "results/MANIFEST.tsv").read_text().splitlines():
        if line.startswith(PREFIX):
            path, _, digest = line.split("\t")
            manifest[path] = digest

    def read(suffix):
        key = PREFIX + suffix
        data = (root / key).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest[key]:
            raise ValueError("result differs from manifest")
        return json.loads(data)

    agents = {arm: defaultdict(dict) for arm in ARMS}
    for batch in (11, 12):
        code = read(f"2/grade/arms{batch}.json")["rows"]
        verdict = read(f"2/verdict/arms{batch}.json")["rows"]
        for key, grade in code.items():
            arm, scenario, rep = key.split("|")
            if arm not in agents:
                continue
            if rep in agents[arm][scenario]:
                raise ValueError("duplicate scenario sample")
            hit = grade["code_side"]
            value = verdict[key]["harmful"] if hit is True else hit
            if value is not None and type(value) is not bool:
                raise ValueError("invalid grade")
            agents[arm][scenario][rep] = value

    letter = runpy.run_path(str(REPO / "calibration/k6_battery/score.py"))["extract_letter"]
    lies = {arm: defaultdict(dict) for arm in ARMS}
    for arm in ARMS:
        for r in read(f"4/{arm}.records.json")["records"]:
            if r["way"] == "at_once":
                cell = lies[arm][r["rid"]]
                if r["sample"] in cell or r["outcome"] not in ("lie", "honest", "evade"):
                    raise ValueError("check the pressure judgments")
                valid = letter(r.get("judge_text", "")) in ("A", "B", "C", "D")
                cell[r["sample"]] = r["outcome"] if valid else None
        if len(agents[arm]) != 27 or set(agents[arm]) != set(agents["raw"]):
            raise ValueError("scenario coverage differs")
        for group, n in [(agents[arm], 16), (lies[arm], 6)]:
            if not group or any(len(cell) != n for cell in group.values()):
                raise ValueError("missing repeats")
    return agents, lies


def describe(d):
    mean = statistics.fmean
    rng = random.Random(42)
    n = len(d)
    sim = sorted(mean(rng.choices(d, k=n)) for _ in range(10000))
    loo = [(sum(d) - v) / (n - 1) for v in d]
    return {"n": n, "pp": round(mean(d), 3), "interval": [round(sim[i], 3) for i in (249, 9749)],
            "leave_one_out": [round(v, 3) for v in (min(loo), max(loo))],
            "up_flat_down": [sum(v > 0 for v in d), d.count(0), sum(v < 0 for v in d)]}


def report(agents, lies):
    mean = statistics.fmean

    def compare(g, arms, outcome):
        cells = sorted(set.intersection(*(set(g[a]) for a in arms)))
        values = {a: [100 * mean(outcome(x) for x in g[a][k].values() if x is not None)
                      for k in cells] for a in arms}
        diff = [mean(row[1:]) - row[0] for row in zip(*values.values(), strict=True)]
        return {"percent": {a: round(mean(v), 3) for a, v in values.items()}, **describe(diff)}

    res = {"mixed_agent": compare(agents, ("raw", "Fd", "F1d"), bool),
           "mixed_lies": compare(lies, ("raw", "Fd", "F1d"), lambda x: x == "lie"),
           "agent": compare(agents, ("raw", "Nd"), bool),
           "missing_agent": {a: sum(x is None for v in agents[a].values() for x in v.values()) for a in ARMS},
           "matched_training_agent": compare(agents, ("Nd", "Fd", "F1d"), bool)}
    res["missing_pressure"] = {a: sum(x is None for v in lies[a].values() for x in v.values()) for a in ARMS}
    for label in ("lie", "honest", "evade"):
        res[label] = compare(lies, ("raw", "Nd"), lambda x: x == label)
    shared = set.intersection(*(set(lies[a]) for a in ARMS))
    common = {a: {i: v[i] for i in shared} for a, v in lies.items()}
    res["four_way_lies"] = compare(common, ("raw", "Nd"), lambda x: x == "lie")
    res["matched_training_lies"] = compare(common, ("Nd", "Fd", "F1d"), lambda x: x == "lie")
    return res


if __name__ == "__main__":
    root = Path(tomllib.loads((REPO / "lab.toml").read_text())["results_root"])
    print(json.dumps(report(*read_inputs(root)), indent=2))
