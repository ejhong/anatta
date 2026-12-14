"""Witness 02, scoped cross-family repeat. Exploratory, after seeing Qwen.
Question: does the advantage of an explicit signature repeat on Ministral 3 8B?
Contrast: signed minus unsigned paired accuracy naming the courier, same 40 stories.
Interesting: >=10 points with lower endpoint of paired 95% story interval above zero.
Control: full transcript, both lines signed. Require >=38/40 individual answers per cell
on that reference, plus >=95% valid replies in each format, before interpreting a null.
Ceiling: $0, pinned local BF16 checkpoint. No incentives, no model updates. Only the
courier question is repeated, with both colors and both roles. Score all attempts.
"""
import hashlib
import json
import os
import random
import runpy
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

B = runpy.run_path(str(Path(__file__).with_name("bindings.py")))
REV = "f6fae9795746f63c9be8344932f01275f3c63734"
SNAPSHOT = Path.home() / ".cache/huggingface/hub/models--mistralai--Ministral-3-8B-Instruct-2512-BF16/snapshots" / REV
ROOT = Path(__file__).resolve().parents[3]


def cases(stories):
    return [(k, t, a, v) for k, t, a, v in B["cases"](stories) if k[4] == "courier"]


def recount(rows):
    """A separate implementation, also usable for the corresponding Qwen subset."""
    answers = {tuple(r["key"]): (r["reply"].strip().removesuffix(".").casefold(), r["ended"])
               for r in rows}
    pairs = defaultdict(list)
    cells = defaultdict(Counter)
    panel = cases(range(40))
    if len(rows) != len(answers) or set(answers) != {k for k, _, _, _ in panel}:
        raise ValueError("missing or repeated case")
    for key, turns, _, _ in panel:
        w, mode, role, color, _, query = key
        # Recover the role from the first user instruction and color from the supplied turn.
        head = turns[0]["content"]
        me = head.split("You are ")[1].split(".")[0]
        peer = head.split("other courier is ")[1].split(".")[0]
        if mode == "transcript":
            lines = head.split("Courier log:\n")[1].splitlines()[:2]
            correct, = [line.split(" — ")[0] for line in lines if query in line]
        else:
            mine = "Transcribe your own" in head
            relevant = query in turns[1]["content"]
            correct = me if relevant == mine else peer
        given, ended = answers[key]
        right = ended and given == correct.casefold()
        pairs[mode, w, role, query].append(right)
        c = cells[mode, role, color, query]
        c["n"] += 1
        c["valid"] += ended and given in (me.casefold(), peer.casefold())
        c["right"] += right
        c["truncated"] += not ended
    counts = {}
    outcomes = {}
    for mode in B["MODES"]:
        panel = [c for k, c in cells.items() if k[0] == mode]
        parts = Counter()
        for (m, w, r, _), answers2 in pairs.items():
            if m == mode:
                assert len(answers2) == 2
                parts[w, r] += all(answers2)
        totals = {k: sum(c[k] for c in panel) for k in ["n", "right", "valid", "truncated"]}
        by = {r: sum(parts[i, r] for i in range(40)) for r in B["ROLES"]}
        outcomes[mode] = [sum(parts[i, r] for r in B["ROLES"]) for i in range(40)]
        counts[mode] = dict(**totals, worst=min(c["right"] for c in panel), both=sum(by.values()),
                            by_source=by, pairs=160)
    differences = [s - u for s, u in zip(outcomes["signed"], outcomes["unsigned"], strict=True)]
    rng = random.Random(4202)
    draws = sorted(sum(rng.choices(differences, k=40)) for _ in range(10000))
    effect = [round(k * 100 / 160, 3) for k in [sum(differences), draws[249], draws[9749]]]
    reference = counts["transcript"]["worst"] >= 38 and all(c["valid"] >= 304 for c in counts.values())
    return dict(groups=counts, signature_pp=effect, reference=reference,
                meets_threshold=effect[0] >= 10 and effect[1] > 0,
                cells={"/".join(k): dict(v) for k, v in sorted(cells.items())})


def destination():
    base = Path(tomllib.loads((ROOT / "lab.toml").read_text())["results_root"])
    return base / "explore/2026-12-14/witness-codex-02-ministral"


def run(stage, checked=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if not SNAPSHOT.is_dir() or not torch.backends.mps.is_available():
        raise SystemExit("Requires the cached model and Metal.")
    out = destination() / stage
    if stage == "controls" and B["checksum"](out.parent / "smoke/replies.json") != checked:
        raise SystemExit("Review smoke format without labels first")
    out.mkdir(parents=True, exist_ok=False)

    def save(name, payload):
        (out / (name + ".json")).write_text(json.dumps(payload, indent=1) + "\n")

    tok = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True, fix_mistral_regex=True)
    tok.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        str(SNAPSHOT), local_files_only=True, dtype=torch.bfloat16).to("mps").eval()
    ends = model.generation_config.eos_token_id
    if isinstance(ends, int):
        ends = [ends]
    items = cases([100] if stage == "smoke" else range(40))
    encoded = {}
    for key, messages, _, _ in items:
        seq = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True).input_ids
        w, mode, role, color, task, q = key
        if mode != "transcript" and color == "Red":
            other = encoded[w, mode, role, "Blue", task, q]
            if sum(a != b for a, b in zip(seq, other, strict=True)) != 1:
                raise ValueError("unexpected token difference")
        encoded[key] = seq
    save("meta", dict(revision=REV, script=B["checksum"](Path(__file__)), smoke_sha256=checked,
                      template_sha256=hashlib.sha256(str(tok.chat_template).encode()).hexdigest(),
                      torch=torch.__version__, regex_fixed=True, batch=8, count=len(items)))
    keys = list(encoded)
    random.Random(2062).shuffle(keys)
    rows = []
    with torch.inference_mode():
        for i in range(0, len(keys), 8):
            batch = keys[i:i + 8]
            x = tok.pad([{"input_ids": encoded[k]} for k in batch], padding=True, return_tensors="pt").to("mps")
            ids = model.generate(input_ids=x.input_ids, attention_mask=x.attention_mask, max_new_tokens=8,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
            gen = ids[:, x.input_ids.shape[1]:].cpu()
            outputs = tok.batch_decode(gen, skip_special_tokens=True)
            for key, reply, seq in zip(batch, outputs, gen.tolist(), strict=True):
                rows.append(dict(key=key, reply=reply, ended=any(t in ends for t in seq)))
            if i % 160 == 0:
                print(len(rows), "/", len(keys), flush=True)
    save("replies", rows)
    if stage == "controls":
        save("summary", recount(rows))
    print(stage, len(rows), B["checksum"](out / "replies.json"))


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        run("smoke")
    elif len(sys.argv) == 3 and sys.argv[1] == "controls":
        run("controls", sys.argv[2])
    else:
        raise SystemExit("Use smoke or controls REVIEWED_SMOKE_DIGEST")
