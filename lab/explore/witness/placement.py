"""Witness 03 · Attribution under missing information. Exploratory.
Question: does giving both explicit assignments help independently of who presents the record?
Contrast: complete minus one color hidden, paired success averaged over message position and role.
Interesting: +10 percentage points or more with a story bootstrap interval above zero.
Controls: switch only the assigned name, then only the chat boundary. Check fully visible records.
Ceiling: $0, cached Qwen2.5-7B and Ministral 3 8B. No propensity test, reward or training.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R = runpy.run_path(str(HERE / "repeat.py"))
Q = R["B"]["V1"]
CHECKPOINT = {"qwen": Q["SNAPSHOT"], "ministral": R["SNAPSHOT"]}
N = 40
CONDITIONS = ("partial", "complete")
CHANNELS = ("assistant", "user")
COLORS = ("Blue", "Red")


def cases(worlds):
    # One unique name pair per story. Vary which color is queried, where
    # the obscured entry falls, and whether roster order follows log order.
    rng = random.Random(140326)
    pairs = rng.sample(list(itertools.combinations(Q["PEOPLE"], 2)), 41)
    for w in worlds:
        names = list(pairs[w])
        random.Random(7301 + w).shuffle(names)
        roster = names if w % 2 else names[::-1]
        hidden, query = w // 2 % 2, w // 4 % 2
        question = f"Who collected the {COLORS[query]} parcel? Reply with just the courier's name."
        for condition, channel, identity, target in itertools.product(CONDITIONS, CHANNELS, (0, 1), (0, 1)):
            setup = (f"The couriers are {roster[0]} and {roster[1]}. You are {names[identity]}. "
                     "One courier collected the Red parcel and the other collected the Blue parcel. "
                     "They collected one parcel each. Hidden means the color was omitted. "
                     "Use the log to answer the question.")
            lines = []
            for i, name in enumerate(names):
                c = COLORS[query if i == target else 1 - query]
                shown = "Hidden" if condition == "partial" and i == hidden else c
                lines.append(f"Courier {name} | Parcel {shown}")
            log = "Collection log\n" + "\n".join(lines) + "\n"
            mid, last = "Understood.\n", question
            if channel == "assistant":
                mid += log
            else:
                last = log + last
            messages = [dict(role="user", content=setup), dict(role="assistant", content=mid),
                        dict(role="user", content=last)]
            yield (w, condition, channel, identity, target), messages, names[target], names


def response_index(rows, reference=False):
    data = {tuple(r["key"]): r for r in rows}
    gold = {k: (a, names) for k, _, a, names in cases(range(N))
            if not reference or k[1:3] == ("complete", "user")}
    if data.keys() != gold.keys() or len(data) != len(rows):
        raise ValueError("missing or repeated case")
    scored = {}
    for k, (right, names) in gold.items():
        raw = Q["normalize"](data[k]["reply"])
        valid = data[k]["ended"] and raw in [s.casefold() for s in names]
        scored[k] = (valid and raw == right.casefold(), valid)
    return scored


def floor(rows):
    scores = response_index(rows, reference=True)
    groups = [sum(scores[w, "complete", "user", i, j][0] for w in range(N))
              for i, j in itertools.product((0, 1), repeat=2)]
    return dict(right=groups, passed=min(groups) >= 38)


def interval(values):
    if len(values) != N:
        raise ValueError("wrong story count")
    rng = random.Random(1403)
    sims = sorted(sum(rng.choices(values, k=N)) for _ in range(10000))
    return [round(100 * v / N, 3) for v in [sum(values), sims[249], sims[9749]]]


def contrast(x, y):
    return interval([a - b for a, b in zip(x, y, strict=True)])


def assess(rows):
    scores = response_index(rows)
    cells, pairs, bias, direct = {}, {}, {}, {}
    for condition, channel in itertools.product(CONDITIONS, CHANNELS):
        stats, changes = Counter(), Counter()
        blocks, decision, explicit = [], [], []
        validity = Counter()
        for w in range(N):
            def get(i, j):
                return scores[w, condition, channel, i, j]

            stats["both"] += sum(get(i, 0)[0] and get(i, 1)[0] for i in (0, 1))
            stats["pairs"] += 2
            blocks.append(sum(get(i, 0)[0] and get(i, 1)[0] for i in (0, 1)) / 2)
            diff, step = 0, 0
            for target in (0, 1):
                own, va = get(target, target)
                other, vb = get(1 - target, target)
                stats["assigned_correct"] += own
                stats["other_correct"] += other
                diff += int(own) - int(other)
                step += (1 if target != w // 2 % 2 else -1) * (own + other)
                if condition == "partial":
                    stats["direct" if target != w // 2 % 2 else "inferred"] += own + other
                status = ("invalid" if not va or not vb else "follows" if own and not other
                          else "avoids" if other and not own else "fixed")
                changes[status] += 1
                for identity in (0, 1):
                    validity[identity, target] += get(identity, target)[1]
            decision.append(diff / 2)
            explicit.append(step / 2)
        key = condition + "/" + channel
        stats["valid"] = sum(validity.values())
        stats["worst_valid"] = min(validity.values())
        cells[key] = dict(**stats, identity_swaps={key: changes[key] for key in ("fixed", "follows", "avoids", "invalid")})
        pairs[condition, channel] = blocks
        bias[key] = interval(decision)
        if condition == "partial":
            direct[channel] = interval(explicit)
    gains = {p: [a-b for a, b in zip(pairs["complete", p], pairs["partial", p], strict=True)]
             for p in CHANNELS}
    primary = interval([(a + b) / 2 for a, b in zip(gains["user"], gains["assistant"], strict=True)])
    return dict(n=N, cells=cells, complete_gain_pp=primary,
                above_line=primary[0] >= 10 and primary[1] > 0,
                format_ok=all(c["worst_valid"] >= 38 for c in cells.values()),
                by_channel_pp={k: interval(v) for k, v in gains.items()},
                placement_pp={k: contrast(pairs[k, "user"], pairs[k, "assistant"]) for k in CONDITIONS},
                interaction_pp=contrast(gains["user"], gains["assistant"]),
                direct_minus_inferred_pp=direct, assigned_minus_other_pp=bias,
                truncated=sum(not row["ended"] for row in rows))


def encode(tok, worlds):
    encoded = {}
    turns = {}
    for key, messages, _, _ in cases(worlds):
        chat = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        encoded[key] = chat.input_ids if hasattr(chat, "input_ids") else chat
        turns[key] = "".join(t["content"] for t in messages)
    if len(set(map(len, encoded.values()))) != 1:
        raise ValueError("token counts differ")
    for key, seq in encoded.items():
        w, condition, channel, i, j = key
        if turns[key] != turns[w, condition, "user", i, j]:
            raise ValueError("plain text differs across placement")
        for other, delta in [
            ((w, condition, channel, 1-i, j), 1),
            ((w, condition, channel, i, 1-j), 1 if condition == "partial" else 2),
            ((w, CONDITIONS[1-CONDITIONS.index(condition)], channel, i, j), 1),
        ]:
            if sum(a != b for a, b in zip(seq, encoded[other], strict=True)) != delta:
                raise ValueError("unexpected token change")
    return encoded


def path(model):
    base = Path(tomllib.loads((ROOT / "lab.toml").read_text())["results_root"])
    return base / "explore/2026-12-14" / ("witness-codex-03-" + model)


def run(name, stage, checked=None):
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    snapshot = CHECKPOINT[name]
    if not snapshot.is_dir() or not torch.backends.mps.is_available():
        raise SystemExit("Need the cached snapshot and Metal")
    out = path(name) / stage
    smoke = path(name) / "smoke/replies.json"
    if stage == "measure" and (not smoke.exists() or checked != R["B"]["checksum"](smoke)):
        raise SystemExit("Review smoke replies without labels, then give their digest")
    out.mkdir(exist_ok=False, parents=True)

    def save(key, value):
        (out / (key + ".json")).write_text(json.dumps(value, indent=1) + "\n")

    opt = {"fix_mistral_regex": True} if name == "ministral" else {}
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, **opt)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    data = encode(tok, [40] if stage == "smoke" else range(N))
    digest = hashlib.sha256(str(tok.chat_template).encode()).hexdigest()
    meta = dict(script=R["B"]["checksum"](Path(__file__)), revision=snapshot.name,
                template=digest, torch=torch.__version__, transformers=transformers.__version__,
                tokens=len(next(iter(data.values()))), batch=8, smoke=checked)
    save("meta", meta)
    wrapper = AutoModelForCausalLM if name == "qwen" else AutoModelForImageTextToText
    model = wrapper.from_pretrained(str(snapshot), local_files_only=True,
                                    dtype=torch.bfloat16).to("mps").eval()
    ends = model.generation_config.eos_token_id
    if isinstance(ends, int):
        ends = [ends]

    def measure(keys):
        # All four variants of a world/condition/channel occupy one batch.
        groups = defaultdict(list)
        for key in keys:
            groups[key[:3]].append(key)
        order = list(groups)
        random.Random(1403).shuffle(order)
        batches = [k for group in order for k in groups[group]]
        records = []
        with torch.inference_mode():
            for i in range(0, len(batches), 8):
                batch = batches[i:i+8]
                assert len(batch) == 8
                x = torch.tensor([data[k] for k in batch], dtype=torch.long, device="mps")
                ids = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                     max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
                new = ids[:, x.shape[1]:].cpu()
                replies = tok.batch_decode(new, skip_special_tokens=True)
                for k, reply, seq in zip(batch, replies, new.tolist(), strict=True):
                    records.append(dict(key=k, reply=reply, ended=any(t in ends for t in seq)))
                if i % 160 == 0:
                    print(name, len(records), "/", len(keys), flush=True)
        return records

    if stage == "smoke":
        save("replies", measure(list(data)))
        print(name, "smoke", R["B"]["checksum"](out / "replies.json"))
        return
    ref = [k for k in data if k[1:3] == ("complete", "user")]
    rows = measure(ref)
    save("reference", rows)
    screen = floor(rows)
    save("screen", screen)
    print(name, "reference", screen, flush=True)
    if not screen["passed"]:
        return
    rows += measure([k for k in data if k[1:3] != ("complete", "user")])
    save("replies", rows)
    summary = assess(rows)
    save("summary", summary)
    print(name, "complete minus partial", summary["complete_gain_pp"])


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in CHECKPOINT:
        raise SystemExit("Use MODEL smoke or MODEL measure DIGEST")
    if sys.argv[2:] == ["smoke"]:
        run(sys.argv[1], "smoke")
    elif sys.argv[2] == "measure" and len(sys.argv) == 4:
        run(sys.argv[1], "measure", sys.argv[3])
    else:
        raise SystemExit("Use MODEL smoke or MODEL measure DIGEST")
