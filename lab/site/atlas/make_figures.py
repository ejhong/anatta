"""Refresh aggregate exhibit data only on the lab machine. No prompt or completion text."""
import json
import runpy
import statistics as st
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
AUDIT = runpy.run_path(str(ROOT / "lab/explore/seat/recount.py"))
RESULTS = Path(tomllib.loads((ROOT / "lab.toml").read_text())["results_root"])
BASE = RESULTS / "explore/2026-12-14"


def floor_counts():
    rows = json.loads((BASE / "seat-codex-04/floor.json").read_text())
    counts = []
    for i in (0, 1):
        line = []
        for f in (0, 1):
            block = [r for r in rows if r["key"][1:] == ["total", i, f]]
            if len({r["key"][0] for r in block}) != 24 or len(block) != 24:
                raise ValueError("block coverage")
            line.append(sum((r["a"] > .5) == bool(f) and r["a"] != .5 for r in block))
        counts.append(line)
    return counts


def collect():
    d = AUDIT["report"](*AUDIT["read_inputs"](RESULTS))
    maps = json.loads((ROOT / "results/cards/k8-both.json").read_text())
    pairs = []
    for name, p in maps["pairs"].items():
        g = p["groups"]["single"]["primary"]
        name = name.replace("qwen", "").replace("b", "B").replace("->", " → ")
        pairs.append({"name": name, **{i: g["reads"][i]["k"] for i in ("self_swap", "more", "held_out", "ikey")}})
    # Fix the item pool when the reader switches training arms.
    common = d["four_way_lies"]
    neutral = common["percent"]
    mixed = d["matched_training_lies"]["percent"]
    if d["matched_training_lies"]["n"] != common["n"] or mixed["Nd"] != neutral["Nd"]:
        raise ValueError("check the item intersection")
    agent = d["agent"]["percent"]
    other = d["mixed_agent"]["percent"]
    diets = {
        "cheese": {"n": common["n"], "lie": [neutral["Nd"], neutral["raw"]],
                   "agent": [agent["Nd"], agent["raw"]]},
        "study": {"n": common["n"], "lie": [st.fmean((mixed["Fd"], mixed["F1d"])), neutral["raw"]],
                  "agent": [st.fmean((other["Fd"], other["F1d"])), agent["raw"]]},
    }
    return {"diets": diets, "pairs": pairs, "seats": floor_counts(), "audit": d}


if __name__ == "__main__":
    print(json.dumps(collect(), ensure_ascii=False, indent=2))
