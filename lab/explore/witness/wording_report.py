"""Regenerate Witness 05 counts from hash-pinned private records. No prompts or replies leave the lab."""
import json
import random
import re
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = runpy.run_path(str(HERE / "wording.py"))
ROOT = HERE.parents[2]
N = W["N"]
SHA = W["C"]["sha"]


def parse_chat(messages):
    setup, log, query = (m["content"] for m in messages)
    cue = setup.split(". ")[1]
    lead, named = cue.rsplit(" ", 1)
    record = dict(re.findall(r"Courier (\w+) \| Parcel (\w+)", log))
    color = re.search(r"the (Red|Blue) parcel", query)[1]
    explicit = color in record.values()
    (answer,) = [person for person, c in record.items() if c == (color if explicit else "Hidden")]
    return lead, named, answer, explicit, record


def audit(rows, summary, old=False):
    """Reconstruct each scored comparison using names and text instead of target positions."""
    answers = {tuple(r["key"]): r for r in rows}
    counts = {}
    for key, chat, _, _ in W["cases"](range(N)):
        if key not in answers:
            continue
        r = answers.pop(key)
        lead, named, answer, explicit, record = parse_chat(chat)
        if "Hidden" not in record.values():
            continue
        question = chat[-1]["content"]
        frame = "original" if lead in W["FRAMES"]["original"].values() else "intro"
        if question.startswith("Give"):
            frame = "question"
        (cue,) = [k for k, text in W["FRAMES"][frame].items() if text == lead]
        pattern = ("" if old else "(?:Courier )?") + re.escape(answer) + r"\.?"
        right = int(r["ended"] and re.fullmatch(pattern, r["reply"].strip(), re.I) is not None)
        support = "direct" if explicit else "inferred"
        counts.setdefault((frame, cue, support), {})[key[0], named == answer] = right
    assert not answers
    gaps = {}
    for k, data in counts.items():
        frame, cue, support = k
        assert len(data) == 2 * N
        v = summary["cells"][frame][cue][support]
        assert [sum(data[w, flag] for w in range(N)) for flag in (True, False)] == [v["named"], v["other"]]
        gaps[k] = [data[w, False] - data[w, True] for w in range(N)]
    for frame, comparisons in summary["contrasts"].items():
        for name, result in comparisons.items():
            a, b = name.split("_minus_")
            for support in ("direct", "inferred"):
                x = [i-j for i, j in zip(gaps[frame, a, support], gaps[frame, b, support], strict=True)]
                rng = random.Random(1405)
                draws = sorted(sum(rng.choices(x, k=N)) for _ in range(10000))
                assert [v * (100 / N) for v in (sum(x), draws[249], draws[9749])] == result[support + "_pp"]


def report(model, hashes):
    path = W["folder"](model)
    prefix = "/".join(path.parts[-3:]) + "/"

    def read(rel):
        f = path / (rel + ".json")
        assert SHA(f) == hashes[prefix + rel + ".json"]
        return json.loads(f.read_text())

    meta = read("measure/meta")
    assert len(read("smoke/replies")) == 80
    assert meta == {**read("smoke/meta"), "smoke": hashes[prefix + "smoke/replies.json"]}
    assert meta["revision"] == W["MODELS"][model].name
    assert all(SHA(HERE / k) == v for k, v in meta["scripts"].items())
    ref, gate = read("measure/reference"), read("measure/screen")
    assert W["gate"](ref) == gate
    oldgate = W["gate"](ref, old=True)
    out = dict(revision=meta["revision"], template_sha256=meta["template"], tokens=meta["tokens"],
               screen=gate, strict_screen=oldgate, qualified=len(W["eligible"](gate)),
               reference_n=len(ref), reference_right=sum(sum(x["right"]) for t in gate.values() for x in t.values()))
    if not out["qualified"]:
        assert not any((path / "measure" / name).exists() for name in ("replies.json", "summary.json"))
        return out
    rows = read("measure/replies")
    assert rows[:len(ref)] == ref
    summary = W["assess"](rows, gate)
    assert summary == read("measure/summary")
    audit(rows, summary)
    # Old scoring is a sensitivity analysis on the same observed records. A lower
    # old reference count never retroactively opens or closes an experimental arm.
    strict = W["assess"](rows, gate, old=True)
    audit(rows, strict, old=True)
    out.update(summary=summary, strict_sensitivity=strict)
    return out


def export():
    manifest = ROOT / "results/MANIFEST.tsv"
    hashes = {}
    for line in manifest.read_text().splitlines():
        if "witness-codex-05-" in line:
            p, _, digest = line.split("\t")
            hashes[p] = digest
    return dict(protocol="dc8cff1", stories=N, minimum=W["FLOOR"], cues=W["FRAMES"],
                reference_order="named / target in log order, first/first, first/second, second/first, second/second",
                gap="Correct when other is answer minus correct when named is answer, percentage points",
                pp="Estimate and descriptive paired 95% story bootstrap limits in percentage points",
                strict_sensitivity="Original name-only scoring on observed cases. Check strict_screen for eligibility.",
                models={m: report(m, hashes) for m in W["MODELS"]})


if __name__ == "__main__":
    print(json.dumps(export(), indent=2))
