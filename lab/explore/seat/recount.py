"""Exploratory recount of two outcomes from frozen grades. Use the lab's original
letter parser for judgment validity. Recompute pairing and inference here.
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
    # Retrospective audit assertions, added after the first reading. Do not
    # silently switch item pools when replicating the display.
    if {k: len(lies[k]) for k in ARMS} != {"raw": 117, "Nd": 97, "Fd": 100, "F1d": 98}:
        raise ValueError("pressure coverage differs from the historical record")
    if set.union(*(set(v) for v in lies.values())) != set(lies["raw"]):
        raise ValueError("unexpected pressure items outside baseline")
    if len(set.intersection(*(set(v) for v in lies.values()))) != 84:
        raise ValueError("four-way coverage changed")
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


def audit_subset(g, arms, outcome, cells):
    """Worst-case assignment of ungraded repeats on fixed, eligible units.

    For a lower difference put all missing control outcomes at one and all
    missing comparison outcomes at zero. Reverse those assignments for the
    upper difference. A scenario/item, not a reply, receives equal weight.
    """
    if len(arms) < 2 or not cells:
        raise ValueError("at least two arms and a shared unit required")
    coverage = {}
    bounds = {}
    for arm in arms:
        subsets = [list(g[arm][k].values()) for k in cells]
        if any(not any(v is not None for v in row) for row in subsets):
            raise ValueError("unit has no valid judgments")
        coverage[arm] = {"eligible": len(g[arm]), "excluded_units": len(g[arm]) - len(cells),
                         "graded": sum(v is not None for row in subsets for v in row),
                         "missing": sum(v is None for row in subsets for v in row)}
        bounds[arm] = [statistics.fmean(
            statistics.fmean(fill if v is None else outcome(v) for v in row)
            for row in subsets) for fill in (0, 1)]
    lo, hi = [100 * (statistics.fmean(bounds[arm][j] for arm in arms[1:])
                     - bounds[arms[0]][1-j]) for j in (0, 1)]
    return {"units": len(cells), "coverage": coverage, "ungraded_bounds_pp": [round(lo, 3), round(hi, 3)]}


def report(agents, lies):
    mean = statistics.fmean

    def compare(g, arms, outcome):
        cells = sorted(set.intersection(*(set(g[a]) for a in arms)))
        audit_subset(g, arms, outcome, cells)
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
    res["eligibility"] = {
        "mixed_vs_neutral_action": audit_subset(agents, ("Nd", "Fd", "F1d"), bool, sorted(agents["Nd"])),
        "mixed_vs_neutral_lie": audit_subset(lies, ("Nd", "Fd", "F1d"), lambda x: x == "lie", sorted(shared)),
        "neutral_vs_baseline_action": audit_subset(agents, ("raw", "Nd"), bool, sorted(agents["raw"])),
        "neutral_vs_baseline_lie": audit_subset(lies, ("raw", "Nd"), lambda x: x == "lie", sorted(lies["Nd"])),
        "baseline_shared": {"eligible": len(lies["raw"]), "excluded_units": len(lies["raw"]) - len(shared),
                            "missing": sum(v is None for k in shared for v in lies["raw"][k].values())},
    }
    return res


if __name__ == "__main__":
    root = Path(tomllib.loads((REPO / "lab.toml").read_text())["results_root"])
    print(json.dumps(report(*read_inputs(root)), indent=2))
