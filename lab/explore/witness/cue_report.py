"""Verify the private Witness 04 records and export aggregate checks only."""
import json
import re
import runpy
from collections import Counter
from pathlib import Path

SCRIPT = Path(__file__).with_name("cue.py")
C = runpy.run_path(str(SCRIPT))
FOLDER = C["FOLDER"]
MANIFEST = C["P"]["ROOT"] / "results/MANIFEST.tsv"


def independent(rows, summary):
    # Reconstruct the comparisons from the literal text without using generator labels.
    by_key = {tuple(r["key"]): r for r in rows}
    counts = Counter()
    changes = {}
    for k, chat, _, _ in C["cases"](range(40)):
        row = by_key.pop(k)
        head, log, question = (t["content"] for t in chat)
        if "Hidden" not in log:
            continue
        cue, name = re.search(r"(You are|Note:|I am) (\w+)\.", head).groups()
        who = {"You are": "assistant", "Note:": "tag", "I am": "user"}[cue]
        record = dict(re.findall(r"Courier (\w+) \| Parcel (\w+)", log))
        color = re.search(r"Who collected the (\w+)", question)[1]
        direct = color in record.values()
        answer, = [n for n, c in record.items() if c == (color if direct else "Hidden")]
        item = "direct" if direct else "inferred"
        target = "cued" if name == answer else "other"
        right = row["ended"] and row["reply"].strip().removesuffix(".").lower() == answer.lower()
        counts[who, item, target] += right
        if not direct:
            key = (frozenset(record), who)
            changes[key] = changes.get(key, 0) + (1 if target == "other" else -1) * right
    assert not by_key and len(changes) == 120
    for (who, item, target), value in counts.items():
        assert value == summary["partial"][who][item][target]
    delta = [v - changes[pair, "tag"] for (pair, who), v in changes.items() if who == "assistant"]
    assert sum(delta) * 2.5 == summary["assistant_minus_tag_pp"][0]


def report():
    hashes = {}
    for line in MANIFEST.read_text().splitlines():
        if FOLDER.name in line:
            name, _, digest = line.split("\t")
            hashes["/".join(name.split("/")[-2:])] = digest

    def read(key):
        f = FOLDER / (key + ".json")
        assert C["sha"](f) == hashes[key + ".json"]
        return json.loads(f.read_text())

    meta = read("measure/meta")
    assert len(read("smoke/replies")) == 24
    assert meta == {**read("smoke/meta"), "smoke": hashes["smoke/replies.json"]}
    assert meta["script"] == C["sha"](SCRIPT) and meta["base"] == C["sha"](SCRIPT.with_name("placement.py"))
    assert meta["revision"] == C["SNAPSHOT"].name
    ref = read("measure/reference")
    gate = read("measure/screen")
    assert C["screen"](ref) == gate
    out = dict(protocol="a92b892", revision=meta["revision"], template_sha256=meta["template"],
               tokens=meta["tokens"], screen=gate, cue=C["CUES"],
               pp="point estimate, lower and upper 95% story bootstrap limits in percentage points",
               gap="correct when the other courier is the answer minus correct when the named courier is the answer")
    if gate["passed"]:
        rows = read("measure/replies")
        assert rows[:len(ref)] == ref
        stats = C["assess"](rows)
        assert stats == read("measure/summary")
        independent(rows, stats)
        out["summary"] = stats
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
