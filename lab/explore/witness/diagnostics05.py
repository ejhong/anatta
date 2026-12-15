"""Retrospective sensitivity checks after the Opus critique of Witness 03–05.

No new inference. Filter jointly valid replies for a single story contrast, never
to replace the planned analysis. Repeated names and templates still limit scope.
"""
import json
import runpy
from collections import Counter
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
W = runpy.run_path(str(HERE / "wording.py"))
P, C = W["P"], W["C"]


def describe(names, effects, valid):
    """Drop all stories containing each name, one name at a time."""
    def avg(ids):
        items = [effects[i] for i in ids]
        return round(100*fmean(items), 4) if items else None

    ids = list(range(len(names)))
    if ids != sorted(names) or len(ids) != len(effects) or len(ids) != len(valid):
        raise ValueError("unpaired")
    dropped = [avg(w for w in ids if name not in names[w]) for name in sorted(set().union(*names.values()))]
    return dict(n=len(ids), effect=avg(ids), valid_n=sum(valid), valid_only=avg(i for i in ids if valid[i]),
                names=len(dropped), leave_one_name_out=[min(dropped), max(dropped)],
                hidden=[avg(w for w in ids if w // 2 % 2 == i) for i in (0, 1)],
                query=[avg(w for w in ids if w // 4 % 2 == i) for i in (0, 1)])


def read(folder, key="replies"):
    path = folder / "measure" / (key + ".json")
    rel = "/".join(path.parts[-5:])
    assert C["sha"](path) == HASHES[rel]
    return json.loads(path.read_text())


def names_in(study):
    return {k[0]: set(pair) for k, _, _, pair in study["cases"](range(study["N"]))}


def placement():
    rows = read(P["path"]("ministral"))
    s = P["response_index"](rows)
    names = names_in(P)
    diff, valid = [], []
    for w in names:
        def successes(level):
            return sum(s[w, level, c, i, 0][0] and s[w, level, c, i, 1][0]
                       for c in P["CHANNELS"] for i in (0, 1))
        diff.append((successes("complete") - successes("partial"))/4)
        valid.append(all(v for k, (_, v) in s.items() if k[0] == w))
    return describe(names, diff, valid)


def tally(study, s, cues):
    names = names_in(study)
    gaps, valid, counts = [], [], {}
    for w in names:
        d, v = 0, True
        hidden = w // 2 % 2
        for label, keys in cues.items():
            counts.setdefault(label, Counter())
            for i, j, left, right in keys:
                a, va = s[w, "partial", *i, hidden ^ left, hidden]
                b, vb = s[w, "partial", *j, hidden ^ right, hidden]
                v = v and va and vb
                d += (int(b) - int(a)) * (-1 if label == "tag" else 1) / len(keys)
                x = counts[label]
                x["invalid_left"] += int(not va)
                x["invalid_right"] += int(not vb)
                if va and vb:
                    x["both" if a and b else "neither" if not a and not b else "left" if a else "right"] += 1
        gaps.append(d)
        valid.append(v)
    return dict(**describe(names, gaps, valid), pairs=counts)


def single(prefix):
    return {c: [((*prefix, c), (*prefix, c), 0, 1)] for c in ("assistant", "tag")}


def report():
    out = {"03": placement()}
    s = C["score"](read(C["FOLDER"]))
    out["04"] = tally(C, s, single(()))
    out["04"]["direct_min"] = min(sum(s[w, "partial", c, (w//2 % 2) ^ k, 1-(w//2 % 2)][0]
                                      for w in range(C["N"])) for c in C["CUES"] for k in (0, 1))
    for m in ("qwen7", "ministral"):
        path = W["folder"](m)
        s = W["score"](read(path), W["eligible"](read(path, "screen")))
        for f in W["FRAMES"]:
            out[f"05/{m}/{f}"] = tally(W, s, single((f,)))
    return out


if __name__ == "__main__":
    HASHES = {}
    for line in (HERE.parents[2] / "results/MANIFEST.tsv").read_text().splitlines():
        if "witness-codex-" in line:
            p, _, value = line.split("\t")
            HASHES[p] = value
    print(json.dumps(report(), indent=2))
