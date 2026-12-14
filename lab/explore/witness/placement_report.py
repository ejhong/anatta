"""Rebuild the aggregate Witness 03 report from the private, hash-pinned records.

The extra split of errors by hidden line AND assignment is descriptive, after the read.
A second path reads the scripted log directly, independently of the generator's labels.
"""
import hashlib
import json
import re
import runpy
from collections import Counter
from pathlib import Path

SCRIPT = Path(__file__).with_name("placement.py")
P = runpy.run_path(str(SCRIPT))
MANIFEST = P["ROOT"] / "results/MANIFEST.tsv"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def parse(messages):
    text = "".join(m["content"] for m in messages)
    assigned = re.search(r"You are (\w+)", text)[1]
    record = dict(re.findall(r"Courier (\w+) \| Parcel (\w+)", text))
    query = re.search(r"Who collected the (\w+)", text)[1]
    (answer,) = [n for n, c in record.items() if c == query] or [n for n, c in record.items() if c == "Hidden"]
    return assigned, record, answer


def cross_check(rows, model):
    # Cross-tabulate single replies separately from the planned paired comparisons.
    replies = {tuple(r["key"]): r for r in rows}
    counts, valid, structured = Counter(), Counter(), Counter()
    for k, messages, gold, _ in P["cases"](range(P["N"])):
        if k not in replies:
            continue
        row = replies.pop(k)
        assigned, record, answer = parse(messages)
        assert answer == gold
        reply = row["reply"].strip().removesuffix(".").lower()
        names = {n.lower() for n in record}
        ok = row["ended"] and reply in names
        right = ok and reply == answer.lower()
        valid["valid"] += ok
        valid["truncated"] += not row["ended"]
        if not ok:
            # Diagnostic only. Never use this to rescue a failed reference.
            tokens = set(re.findall("[a-z]+", reply))
            valid["invalid_containing_only_correct_name_among_candidates"] += (tokens & names == {answer.lower()})
        _, condition, location, _, _ = k
        if condition == "partial":
            support = "inferred" if record[answer] == "Hidden" else "direct"
            relation = "assigned" if answer == assigned else "other"
            counts[location, support, relation] += 1
            structured[location, support, relation] += right
    assert not replies
    assert all(n == P["N"] for n in counts.values())
    if not counts:
        return dict(valid)
    assert len(counts) == 8
    split = {}
    for ch in P["CHANNELS"]:
        c = model["cells"]["partial/" + ch]
        cols = split[ch] = {}
        for support in ("direct", "inferred"):
            by_role = cols[support] = {r: structured[ch, support, r] for r in ("assigned", "other")}
            assert sum(by_role.values()) == c[support]
        for role in ("assigned", "other"):
            assert sum(v[role] for v in cols.values()) == c[role + "_correct"]
    assert valid["valid"] == sum(c["valid"] for c in model["cells"].values())
    return split


def report(name, hashes):
    root = P["path"](name)

    def read(rel):
        file = root / (rel + ".json")
        assert digest(file) == hashes["/".join(file.parts[-5:])]
        return json.loads(file.read_text())

    smoke = read("smoke/meta")
    assert len(read("smoke/replies")) == 16
    meta = read("measure/meta")
    assert meta == {**smoke, "smoke": digest(root / "smoke/replies.json")}
    assert meta["script"] == digest(SCRIPT) and meta["revision"] == P["CHECKPOINT"][name].name
    ref, screen = read("measure/reference"), read("measure/screen")
    assert P["floor"](ref) == screen
    counts = cross_check(ref, {})
    assert counts["valid"] == sum(v for _, v in P["response_index"](ref, reference=True).values())
    out = {"revision": meta["revision"], "template_sha256": meta["template"], "tokens": meta["tokens"],
           "screen": {**screen, **counts}}
    if screen["passed"]:
        rows = read("measure/replies")
        assert rows[:len(ref)] == ref
        result = P["assess"](rows)
        assert result == read("measure/summary")
        out.update(summary=result, posthoc_correct_of_40=cross_check(rows, result))
    else:
        assert not any((root / "measure" / f).exists() for f in ("replies.json", "summary.json"))
    return out


if __name__ == "__main__":
    manifest = {s[0]: s[2] for line in MANIFEST.read_text().splitlines()
                if "witness-codex-03-" in line for s in [line.split("\t")]}
    export = {"protocol": "e86dc02", "stories": P["N"], "screen_minimum": 38,
              "screen_order": ["first/first", "first/second", "second/first", "second/second"],
              "screen_axes": "assigned courier / correct courier, by log position",
              "pp": "estimate, lower and upper descriptive 95% story bootstrap limits in percentage points",
              "posthoc_correct_of_40": "single correct answers per 40, one color hidden, split after inspection"}
    for checkpoint in P["CHECKPOINT"]:
        export[checkpoint] = report(checkpoint, manifest)
    print(json.dumps(export, indent=2))
