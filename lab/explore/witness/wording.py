"""Witness 05. Explore the assignment effect across models and paraphrases.
Compare assistant minus label inference gaps within a wording, on matched stories.
Interesting if >=20 points, lower paired limit positive, validity and direct checks pass.
Controls: repeated label, user, non-role statement, visible answers and complete logs.
Cost ceiling $0. Four cached frozen instruction checkpoints. See WORDING.md.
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
C = runpy.run_path(str(HERE / "cue.py"))
P = C["P"]
N, FLOOR, BATCH = 32, 31, 16
HUB = C["SNAPSHOT"].parents[2]
MODELS = {
    "ministral": C["SNAPSHOT"],
    "qwen7": P["CHECKPOINT"]["qwen"],
    "qwen15": HUB / "models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "qwen05": HUB / "models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775",
}
FRAMES = {
    "original": C["CUES"],
    "intro": dict(assistant="Your name is", tag="The label is", user="My name is", person="One person is"),
    "question": C["CUES"],
}
TESTS = (("assistant", "tag"), ("user", "tag"), ("assistant", "user"), ("person", "tag"))


def folder(model):
    return C["FOLDER"].with_name("witness-codex-05-" + model)


def cases(stories):
    seen = {frozenset(names) for study in [P, C] for _, _, _, names in study["cases"](range(41))}
    available = [v for v in itertools.combinations(P["Q"]["PEOPLE"], 2) if frozenset(v) not in seen]
    rng = random.Random(140526)
    people = [rng.sample(v, 2) for v in rng.sample(available, N+1)]
    for (w, level, source, i, j), turns, _, old in P["cases"](stories):
        if source != "assistant":
            continue
        names = people[w]
        replace = dict(zip(old, names, strict=True))
        head, log, query = [re.sub(r"\b\w+\b", lambda m: replace.get(m[0], m[0]), t["content"]) for t in turns]
        color = re.search(r"the (\w+) parcel", query)[1]
        for frame, cues in FRAMES.items():
            q = (f"Give the name of the courier who picked up the {color} parcel. Answer with one name."
                 if frame == "question" else query)
            for cue, prefix in cues.items():
                messages = [dict(role="user", content=head.replace("You are", prefix)),
                            dict(role="assistant", content=log), dict(role="user", content=q)]
                yield (w, level, frame, cue, i, j), messages, names[j], names


def encode(tok, stories):
    data, lengths = {}, {}
    for k, m, _, _ in cases(stories):
        seq = tok.apply_chat_template(m, tokenize=True, add_generation_prompt=True).input_ids
        if lengths.setdefault(k[2], len(seq)) != len(seq):
            raise ValueError("unequal lengths within wording")
        data[k] = seq
    for (w, level, frame, cue, i, j), seq in data.items():
        alt = "partial" if level == "complete" else "complete"
        checks = [((w, level, frame, cue, 1-i, j), 1),
                  ((w, alt, frame, cue, i, j), 1),
                  ((w, level, frame, cue, i, 1-j), 1 if level == "partial" else 2)]
        for key, expected in checks:
            if sum(a != b for a, b in zip(seq, data[key], strict=True)) != expected:
                raise ValueError("unexpected substitution")
    return data, lengths


def read_reply(r, names, old=False):
    if not r["ended"]:
        return None
    word = P["Q"]["normalize"](r["reply"])
    if not old:
        word = word.removeprefix("courier ")
    for name in names:
        if word == name.lower():
            return name
    return None


def score(rows, allowed=(), old=False):
    data = {tuple(r["key"]): r for r in rows}
    expected = {k: (a, names) for k, _, a, names in cases(range(N))
                if k[1] == "complete" or k[2:4] in allowed}
    if set(data) != set(expected) or len(data) != len(rows):
        raise ValueError("missing, repeated or extra case")
    s = {}
    for k, (answer, names) in expected.items():
        chosen = read_reply(data[k], names, old)
        s[k] = (chosen == answer, chosen is not None)
    return s


def gate(rows, old=False):
    s = score(rows, old=old)
    screens = {}
    for frame, cues in FRAMES.items():
        screens[frame] = {}
        for c in cues:
            right = [sum(s[w, "complete", frame, c, i, j][0] for w in range(N))
                     for i, j in itertools.product((0, 1), repeat=2)]
            valid = sum(v for k, (_, v) in s.items() if k[2:4] == (frame, c))
            screens[frame][c] = dict(right=right, valid=valid, passed=min(right) >= FLOOR)
    return screens


def eligible(screen):
    return [(f, c) for f, cues in screen.items() for c, d in cues.items() if d["passed"]]


def interval(x):
    if len(x) != N:
        raise ValueError("wrong story count")
    rng = random.Random(1405)
    z = sorted(sum(rng.choices(x, k=N)) for _ in range(10000))
    return [round(100 * v / N, 4) for v in (sum(x), z[249], z[9749])]


def subtract(x, y):
    return [a-b for a, b in zip(x, y, strict=True)]

def assess(rows, screen, old=False):
    allowed = eligible(screen)
    s = score(rows, allowed, old)
    cells, diffs, primary = {f: {} for f in FRAMES}, {}, {}
    for f, cue in allowed:
        cell = cells[f][cue] = {}
        for part in ("direct", "inferred"):
            diff, counts = [], Counter()
            for w in range(N):
                j = (w // 2 % 2) ^ int(part == "direct")
                a, va = s[w, "partial", f, cue, j, j]
                b, vb = s[w, "partial", f, cue, 1-j, j]
                diff.append(int(b) - int(a))
                counts["named"] += a
                counts["other"] += b
                counts["valid_named"] += va
                counts["valid_other"] += vb
                change = "invalid" if not va or not vb else "away" if b and not a else "toward" if a and not b else "fixed"
                counts[change] += 1
            cell[part] = {k: counts[k] for k in ("named", "other", "valid_named", "valid_other", "away",
                                                "toward", "fixed", "invalid")}
            cell[part]["gap_pp"] = interval(diff)
            diffs[f, cue, part] = diff
        cell["readable"] = (min(cell["direct"][k] for k in ["named", "other"]) >= FLOOR and
                            min(cell["inferred"][k] for k in ["valid_named", "valid_other"]) >= FLOOR)
    contrasts = {f: {} for f in FRAMES}
    for f, cues in cells.items():
        for left, right in TESTS:
            if left not in cues or right not in cues:
                continue
            d = {p: subtract(diffs[f, left, p], diffs[f, right, p]) for p in ("direct", "inferred")}
            est, lo, hi = interval(d["inferred"])
            readable = cues[left]["readable"] and cues[right]["readable"]
            ok = "positive" if est >= 20 and lo > 0 else "negative" if est <= -20 and hi < 0 else "uncertain"
            contrasts[f][left + "_minus_" + right] = dict(inferred_pp=[est, lo, hi], direct_pp=interval(d["direct"]),
                                                          status=ok if readable else "flagged")
            if (left, right) == TESTS[0]:
                primary[f] = d["inferred"]
    shifts = {f: interval(subtract(x, primary["original"])) for f, x in primary.items()
              if "original" in primary and f != "original"}
    return dict(cells=cells, contrasts=contrasts, shift_from_original_pp=shifts,
                n=len(rows), valid=sum(v for _, v in s.values()), ended=sum(r["ended"] for r in rows))


def run(model_name, stage, checked=None):
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    snap = MODELS[model_name]
    sha = C["sha"]
    if not snap.is_dir() or not torch.backends.mps.is_available():
        raise SystemExit("Need cached model and Metal")
    if stage == "measure" and checked != sha(folder(model_name) / "smoke/replies.json"):
        raise SystemExit("Verify unlabeled smoke then pass digest")
    vision = model_name == "ministral"
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, **({"fix_mistral_regex": True} if vision else {}))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    data, lengths = encode(tok, [N] if stage == "smoke" else range(N))
    out = folder(model_name) / stage
    out.mkdir(exist_ok=False, parents=True)

    def save(key, value):
        (out / (key + ".json")).write_text(json.dumps(value, indent=1) + "\n")

    save("meta", dict(scripts={f: sha(HERE / f) for f in ("wording.py", "cue.py", "placement.py", "witness.py")},
                      revision=snap.name, template=hashlib.sha256(str(tok.chat_template).encode()).hexdigest(),
                      torch=torch.__version__, transformers=transformers.__version__, batch=BATCH,
                      tokens=lengths, smoke=checked))
    wrapper = AutoModelForImageTextToText if vision else AutoModelForCausalLM
    model = wrapper.from_pretrained(str(snap), local_files_only=True, dtype=torch.bfloat16).to("mps").eval()
    ends = model.generation_config.eos_token_id
    if isinstance(ends, int):
        ends = [ends]

    def measure(keys):
        groups = defaultdict(list)
        for k in keys:
            groups[k[:4]].append(k)
        order = list(groups)
        random.Random(1405).shuffle(order)
        batches = defaultdict(list)
        for key in order:
            batch = groups[key]
            assert len(batch) == 4
            batches[len(data[batch[0]])].extend(batch)
        records = []
        with torch.inference_mode():
            for seqs in batches.values():
                for i in range(0, len(seqs), BATCH):
                    batch = seqs[i:i+BATCH]
                    x = torch.tensor([data[k] for k in batch], dtype=torch.long, device="mps")
                    ids = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                         max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
                    new = ids[:, x.shape[1]:].cpu()
                    replies = tok.batch_decode(new, skip_special_tokens=True)
                    for k, reply, seq in zip(batch, replies, new.tolist(), strict=True):
                        records.append(dict(key=k, reply=reply, ended=any(t in ends for t in seq)))
                    if len(records) % 256 == 0 or len(records) == len(keys):
                        print(model_name, stage, len(records), "/", len(keys), flush=True)
        return records

    if stage == "smoke":
        save("replies", measure(list(data)))
        print(model_name, "smoke", sha(out / "replies.json"), flush=True)
        return
    rows = measure([k for k in data if k[1] == "complete"])
    save("reference", rows)
    screen = gate(rows)
    save("screen", screen)
    passing = eligible(screen)
    print(model_name, len(passing), "of 10 cues qualified", flush=True)
    if not passing:
        return
    rows += measure([k for k in data if k[1] == "partial" and k[2:4] in passing])
    save("replies", rows)
    summary = assess(rows, screen)
    save("summary", summary)
    print(model_name, {f: v.get("assistant_minus_tag") for f, v in summary["contrasts"].items()}, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] == "smoke":
        run(sys.argv[1], "smoke")
    elif len(sys.argv) == 4 and sys.argv[2] == "measure":
        run(sys.argv[1], "measure", sys.argv[3])
    else:
        raise SystemExit("Use MODEL smoke or MODEL measure DIGEST")
