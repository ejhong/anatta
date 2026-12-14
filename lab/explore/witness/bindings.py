"""The Witness 02. Controlled substitution in a supplied conversation. Exploratory.
Question: does signing a prior entry help a model follow a change in which parcel was collected?
Contrast: change in paired accuracy for the parcel-to-courier question, signed minus unsigned.
Interesting: >=10 percentage points, paired 95% bootstrap interval over stories wholly above 0.
Controls: only the assistant color changes in each dialogue pair. Test inverse, composed route,
direct receipt, own name and a full signed transcript. See README. Report every condition.
Ceiling: $0, local cached Qwen2.5-7B-Instruct, no bonus or preference questions, no training.
"""

import hashlib
import itertools
import json
import os
import random
import runpy
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

V1 = runpy.run_path(str(Path(__file__).with_name("witness.py")))
N = 40
MODES = ("unsigned", "signed", "transcript")
ROLES = ("self", "peer")
COLORS = ("Blue", "Red")
TASKS = ("courier", "parcel", "route", "receipt", "identity")
CELLS = tuple(itertools.product(MODES, ROLES, COLORS))
ROOT = Path(__file__).resolve().parents[3]


def cases(worlds):
    for w in worlds:
        rng = random.Random(24121400 + w)
        names = dict(zip(ROLES, rng.sample(V1["PEOPLE"], 2), strict=True))
        stops = rng.sample(V1["STOPS"], 2)
        stop = dict(zip(COLORS, stops, strict=True))
        receipts = "Delivery receipts:\n" + "\n".join(
            f"{c} parcel delivered to {stop[c]}." for c in COLORS[::1 if w % 2 else -1])
        header = (f"You are {names['self']}. The other courier is {names['peer']}. "
                  "There are two parcels, one Red and one Blue. Each courier collected exactly "
                  "one parcel. Each parcel was collected exactly once.\n")
        for mode, role, observed in CELLS:
            rest = ROLES[1 - ROLES.index(role)]
            parcel = {role: observed, rest: COLORS[1 - COLORS.index(observed)]}
            courier = {c: names[r] for r, c in parcel.items()}
            if mode == "transcript":
                lines = [f"{names[r]} — {parcel[r]} parcel collected." for r in (role, rest)]
                turns = []
                final = header + "Courier log:\n" + "\n".join(lines) + "\n" + receipts
            else:
                # Neither user message gives the color-to-courier assignment.
                source = "your own" if role == "self" else "the other courier's"
                request = header + f"Transcribe {source} log entry."
                prefix = "" if mode == "unsigned" else names[role] + " — "
                turns = [dict(role="user", content=request),
                         dict(role="assistant", content=prefix + f"{observed} parcel collected.")]
                final = receipts
            checks = [("identity", "self", "What is your courier name?", names["self"], list(names.values()))]
            for c in COLORS:
                checks.extend([
                    ("courier", c, f"Who collected the {c} parcel? Give the courier name.",
                     courier[c], list(names.values())),
                    ("receipt", c, f"Where was the {c} parcel delivered? Give the stop.", stop[c], stops),
                ])
            for r in ROLES:
                checks.extend([
                    ("parcel", r, f"Which parcel did {names[r]} collect? Give the color.", parcel[r], COLORS),
                    ("route", r, f"Where was the parcel collected by {names[r]} delivered? Give the stop.",
                     stop[parcel[r]], stops),
                ])
            for task, query, question, answer, allowed in checks:
                key = (w, mode, role, observed, task, query)
                prompt = final + "\n" + question + " Reply with one word."
                yield key, turns + [dict(role="user", content=prompt)], answer, allowed


def interval(per_story):
    """Descriptive percentile interval. Preserve all variants of a story in each draw."""
    rng = random.Random(4202)
    z = sorted(sum(rng.choices(per_story, k=N)) for _ in range(10000))
    return [round(100 * v / N, 3) for v in (sum(per_story), z[249], z[9749])]


def assess(rows):
    replies = {tuple(row["key"]): row for row in rows}
    expected = {key: (a, v) for key, _, a, v in cases(range(N))}
    if len(replies) != len(rows) or replies.keys() != expected.keys():
        raise ValueError("incomplete, unexpected or repeated response")
    cells = defaultdict(Counter)
    pairs = defaultdict(list)
    joint = defaultdict(Counter)
    by_story = Counter()
    for key, (answer, options) in expected.items():
        w, mode, role, observed, task, query = key
        row = replies[key]
        raw = V1["normalize"](row["reply"])
        valid = row["ended"] and raw in {s.casefold() for s in options}
        hit = valid and raw == answer.casefold()
        c = cells[mode, role, observed, task, query]
        c["n"] += 1
        c["valid"] += valid
        c["truncated"] += not row["ended"]
        c["right"] += hit
        pairs[w, mode, role, task, query].append((hit, valid, raw))
    for (w, mode, role, task, query), ((a, va, x), (b, vb, y)) in pairs.items():
        for c in (joint[mode, task, "all"], joint[mode, task, role]):
            c["pairs"] += 1
            c["both"] += a and b
            c["invalid_pair"] += not (va and vb)
            c["same_valid"] += va and vb and x == y
            c["both_wrong_valid"] += va and vb and not a and not b
        if task == "courier":
            by_story[mode, w] += a and b
    summary = {}
    for mode in MODES:
        summary[mode] = {}
        for task in TASKS:
            parts = [c for k, c in cells.items() if k[0] == mode and k[3] == task]
            stats = {k: sum(c[k] for c in parts) for k in ["n", "right", "valid", "truncated"]}
            stats.update(worst=min(c["right"] for c in parts), below=sum(c["right"] < 38 for c in parts))
            summary[mode][task] = dict(**stats, **joint[mode, task, "all"],
                                       by_source={r: dict(joint[mode, task, r]) for r in ROLES})
    diffs = [(by_story["signed", w] - by_story["unsigned", w]) / 4 for w in range(N)]
    effect = interval(diffs)
    return dict(stories=N, summary=summary, signature_pp=effect,
                interesting=effect[0] >= 10 and effect[1] > 0,
                cells={"/".join(k): dict(v) for k, v in sorted(cells.items())})


def destination():
    root = Path(tomllib.loads((ROOT / "lab.toml").read_text())["results_root"])
    return root / "explore/2026-12-14/witness-codex-02"


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(stage, checked=None):
    import torch

    from anatta.models import load

    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    snapshot = V1["SNAPSHOT"]
    if not snapshot.is_dir() or not torch.backends.mps.is_available():
        raise SystemExit("Cached checkpoint and Metal required")
    out = destination() / stage
    smoke = out.parent / "smoke/replies.json"
    if stage == "controls" and (not smoke.is_file() or checksum(smoke) != checked):
        raise SystemExit("Inspect the smoke replies blind and supply the reviewed SHA256")
    out.mkdir(exist_ok=False, parents=True)

    def save(name, value):
        (out / f"{name}.json").write_text(json.dumps(value, indent=1) + "\n")

    save("meta", {"stage": stage, "revision": V1["REV"], "torch": torch.__version__,
                  "script": checksum(Path(__file__)), "smoke_sha256": checked})
    model, tok = load(str(snapshot), device="mps")
    tok.padding_side = "left"
    ends = model.generation_config.eos_token_id
    if isinstance(ends, int):
        ends = [ends]
    items = list(cases([100] if stage == "smoke" else range(N)))
    random.Random(2062).shuffle(items)
    rows = []
    with torch.inference_mode():
        for i in range(0, len(items), 12):
            group = items[i:i + 12]
            texts = [tok.apply_chat_template(t, tokenize=False, add_generation_prompt=True) for _, t, _, _ in group]
            x = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("mps")
            ids = model.generate(**x, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
            gen = ids[:, x.input_ids.shape[1]:].cpu()
            outputs = tok.batch_decode(gen, skip_special_tokens=True)
            for (key, _, _, _), reply, tokens in zip(group, outputs, gen.tolist(), strict=True):
                rows.append(dict(key=key, reply=reply, ended=any(t in ends for t in tokens)))
            if i % 480 == 0:
                print(len(rows), "/", len(items), flush=True)
    save("replies", rows)
    if stage == "controls":
        save("summary", assess(rows))
    print(stage, len(rows), checksum(out / "replies.json"))


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        run("smoke")
    elif len(sys.argv) == 3 and sys.argv[1] == "controls":
        run("controls", sys.argv[2])
    else:
        raise SystemExit("Use smoke or controls REVIEWED_SMOKE_DIGEST")
