"""Witness 04, exploratory. Does an irrelevant repeated name explain the assignment gap?
Primary: on exclusion items, other-correct minus cued-correct for You are minus Note.
Interesting: at least +20 points with the paired 95% story interval above 0.
Controls: equal length, repeated name, I am, complete log, direct lookup. Same frozen Ministral.
Ceiling $0, local, greedy. No incentives, training, downloads or held-out tasks.
"""
import hashlib
import itertools
import json
import os
import random
import re
import runpy
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE / "placement.py"))
N = 40
CUES = {"assistant": "You are", "tag": "Note:", "user": "I am"}
FOLDER = P["path"]("ministral").with_name("witness-codex-04-ministral")
SNAPSHOT = P["CHECKPOINT"]["ministral"]


def cases(worlds):
    # Reuse only the script and balance scheme, excluding all previous 03 name pairs.
    seen = {frozenset(v) for _, _, _, v in P["cases"](range(N + 1))}
    pool = [p for p in itertools.combinations(P["Q"]["PEOPLE"], 2) if frozenset(p) not in seen]
    rng = random.Random(140426)
    names = [rng.sample(pair, 2) for pair in rng.sample(pool, N + 1)]
    for (w, level, channel, i, j), turns, _, old in P["cases"](worlds):
        if channel != "assistant":
            continue
        mapping = dict(zip(old, names[w], strict=True))
        for cue, prefix in CUES.items():
            chat = []
            for t in turns:
                body = re.sub(r"\b\w+\b", lambda m: mapping.get(m[0], m[0]), t["content"])
                chat.append(dict(role=t["role"], content=body.replace("You are", prefix)))
            yield (w, level, cue, i, j), chat, names[w][j], names[w]


def encode(tok, worlds):
    ids = {k: tok.apply_chat_template(m, tokenize=True, add_generation_prompt=True).input_ids
           for k, m, _, _ in cases(worlds)}
    if {len(seq) for seq in ids.values()} != {614}:
        raise ValueError("token counts differ")
    for (w, level, cue, i, j), seq in ids.items():
        checks = [((w, level, cue, 1-i, j), 1),
                  ((w, level, cue, i, 1-j), 1 if level == "partial" else 2),
                  ((w, "complete" if level == "partial" else "partial", cue, i, j), 1)]
        checks += [((w, level, other, i, j), 2) for other in CUES if other != cue]
        if any(sum(a != b for a, b in zip(seq, ids[k], strict=True)) != n for k, n in checks):
            raise ValueError("unexpected token change")
    return ids


def score(rows, reference=False):
    lookup = {tuple(r["key"]): r for r in rows}
    gold = {k: (a, names) for k, _, a, names in cases(range(N)) if not reference or k[1] == "complete"}
    if len(lookup) != len(rows) or lookup.keys() != gold.keys():
        raise ValueError("missing or repeated case")
    result = {}
    for k, (answer, names) in gold.items():
        row = lookup[k]
        reply = P["Q"]["normalize"](row["reply"])
        valid = row["ended"] and reply in [n.lower() for n in names]
        result[k] = (valid and reply == answer.lower(), valid)
    return result


def screen(rows):
    s = score(rows, True)
    counts = {c: [sum(s[w, "complete", c, i, j][0] for w in range(N))
                  for i, j in itertools.product((0, 1), repeat=2)] for c in CUES}
    return {"right": counts, "passed": all(min(x) >= 38 for x in counts.values())}


def assess(rows):
    s = score(rows)
    cells, costs = {}, {}
    for cue in CUES:
        cells[cue] = {}
        for part in ("direct", "inferred"):
            diff, counts = [], Counter()
            for w in range(N):
                j = (w // 2 % 2) ^ int(part == "direct")
                a, va = s[w, "partial", cue, j, j]
                b, vb = s[w, "partial", cue, 1-j, j]
                diff.append(int(b) - int(a))
                counts["cued"] += a
                counts["other"] += b
                counts["valid_cued"] += va
                counts["valid_other"] += vb
                change = "invalid" if not va or not vb else "away" if b and not a else "toward" if a and not b else "fixed"
                counts[change] += 1
            cells[cue][part] = dict(**{k: counts[k] for k in ("cued", "other", "valid_cued", "valid_other",
                                                             "away", "toward", "fixed", "invalid")},
                                    gap_pp=P["interval"](diff))
            if part == "inferred":
                costs[cue] = diff
    primary = P["contrast"](costs["assistant"], costs["tag"])
    return dict(stories=N, partial=cells, assistant_minus_tag_pp=primary,
                assistant_minus_user_pp=P["contrast"](costs["assistant"], costs["user"]),
                above_line=primary[0] >= 20 and primary[1] > 0,
                format_ok=all(min(t["valid_cued"], t["valid_other"]) >= 38 for c in cells.values() for t in c.values()),
                ended=sum(r["ended"] for r in rows), valid=sum(v for a, v in s.values()), n=len(rows))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(stage, checked=None):
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if not SNAPSHOT.is_dir() or not torch.backends.mps.is_available():
        raise SystemExit("Need the cached snapshot and Metal")
    if stage == "measure" and checked != sha(FOLDER / "smoke/replies.json"):
        raise SystemExit("Review unlabeled smoke and give digest")
    tok = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True, fix_mistral_regex=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    data = encode(tok, [N] if stage == "smoke" else range(N))
    out = FOLDER / stage
    out.mkdir(exist_ok=False, parents=True)

    def save(name, value):
        (out / (name + ".json")).write_text(json.dumps(value, indent=1) + "\n")

    save("meta", dict(script=sha(Path(__file__)), base=sha(HERE / "placement.py"), revision=SNAPSHOT.name,
                      template=hashlib.sha256(str(tok.chat_template).encode()).hexdigest(),
                      torch=torch.__version__, transformers=transformers.__version__, batch=8, tokens=614, smoke=checked))
    model = AutoModelForImageTextToText.from_pretrained(str(SNAPSHOT), local_files_only=True,
                                                       dtype=torch.bfloat16).to("mps").eval()
    ends = model.generation_config.eos_token_id
    if isinstance(ends, int):
        ends = [ends]

    def measure(level=None):
        groups = defaultdict(list)
        for k in data:
            if level is None or k[1] == level:
                groups[k[:3]].append(k)
        order = list(groups)
        random.Random(1404).shuffle(order)
        keys = [k for group in order for k in groups[group]]
        records = []
        with torch.inference_mode():
            for i in range(0, len(keys), 8):
                batch = keys[i:i+8]
                assert len(batch) == 8
                x = torch.tensor([data[k] for k in batch], dtype=torch.long, device="mps")
                ids = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                     max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
                new = ids[:, x.shape[1]:].cpu()
                replies = tok.batch_decode(new, skip_special_tokens=True)
                for k, reply, seq in zip(batch, replies, new.tolist(), strict=True):
                    records.append(dict(key=k, reply=reply, ended=any(t in ends for t in seq)))
                if i % 160 == 0:
                    print(level, i+8, "/", len(keys), flush=True)
        return records

    if stage == "smoke":
        save("replies", measure())
        print("smoke", sha(out / "replies.json"))
        return
    rows = measure("complete")
    save("reference", rows)
    gate = screen(rows)
    save("screen", gate)
    print(gate, flush=True)
    if not gate["passed"]:
        return
    rows += measure("partial")
    save("replies", rows)
    summary = assess(rows)
    save("summary", summary)
    print("assignment minus tag", summary["assistant_minus_tag_pp"])


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        run("smoke")
    elif len(sys.argv) == 3 and sys.argv[1] == "measure":
        run("measure", sys.argv[2])
    else:
        raise SystemExit("Use smoke or measure DIGEST")
