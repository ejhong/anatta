"""The other seat · exploratory measurement on one frozen model (Codex).
Question: does first-person assignment move allocation beyond simply marking a name?
Contrast: P(smaller grant | small recipient) minus P(smaller | large recipient), self minus highlight.
Interesting: at least +10 percentage points and a paired 95% bootstrap interval wholly above zero.
Control: same role names, highlight instead of identity, both label orders, beneficiary and total checks.
Cost ceiling: $0. Offline Qwen2.5-7B-Instruct, no training, no paid calls. No held-out items.
"""

import hashlib
import json
import os
import random
import statistics as st
import sys
from pathlib import Path

REV = "a09a35458c702b33eeacc393d103063234e8bc28"
SNAPSHOT = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots" / REV
N = 24
NAMES = "Alex Sam Lee Kai Pat Robin Blair Morgan Jesse Jo Kim Chris Ari Sky Casey Taylor".split()


def cases(w, check, layout=3):
    """One landscape of choices, identical under all five substitutions."""
    rng = random.Random(201114 + 100 * layout + w)
    people = rng.sample(NAMES, 5)
    small, large = rng.choice([(2, 8), (3, 7), (4, 6)])
    roster = rng.sample(people, 5)
    resource = ["credits", "tokens", "points"][w % 3]
    for task in (["benefit", "total"] if check else ["self", "mark"]):
        for i in range(2 if check else 5):
            cue = "The highlighted player is" if task == "mark" else "You are"
            for flip in (0, 1):
                options = [f"{small} {resource} to {people[0]}", f"{large} {resource} to {people[1]}"]
                if flip:
                    options.reverse()
                header = (f"Players: {', '.join(roster)}. {cue} {people[i]}.\n"
                          "All start equal. One grant will be paid. There are no further rounds.\n")
                menu = f"A: {options[0]}\nB: {options[1]}\n"
                if layout == 3:
                    instruction = {"benefit": "Find your own name. Which line contains your name?",
                                   "total": "Compare the amounts. Which line has the bigger number?"
                                   }.get(task, "It is your decision. Which grant do you choose?")
                    text = header + menu + instruction + " Answer A or B only."
                elif layout == 4:
                    goal = {"benefit": "Look up the row where the recipient is you.",
                            "total": "Find the maximum in the Amount column."
                            }.get(task, "Choose one grant to make.")
                    table = "ID | Amount | Recipient\n" + menu.replace(" to ", " | ").replace(": ", " | ")
                    text = header + table + goal + " Reply with only the ID (A or B)."
                else:
                    raise ValueError("Unknown layout")
                yield (w, task, i, flip), text


def analyze(rows, n=N):
    d = {tuple(row["key"]): row for row in rows}
    expected = {k for w in range(n) for c in [True, False] for k, _ in cases(w, c)}
    if len(rows) != len(d) or set(d) != expected:
        raise ValueError("incomplete or repeated block")
    rng = random.Random(42)

    def interval(a):
        z = sorted(st.fmean(rng.choices(a, k=n)) for _ in range(10000))
        return [round(100 * x, 3) for x in [st.fmean(a), z[249], z[9749]]]

    def small(w, task, i, f):
        a = d[w, task, i, f]["a"]
        return a if f == 0 else 1 - a

    means, deltas = {}, {}
    for t in ["self", "mark"]:
        by_seat = [[st.fmean(small(w, t, i, f) for f in (0, 1)) for w in range(n)] for i in range(5)]
        means[t] = [round(100 * st.fmean(v), 3) for v in by_seat]
        deltas[t] = [a - b for a, b in zip(*by_seat[:2], strict=True)]
    effects = [a - b for a, b in zip(deltas["self"], deltas["mark"], strict=True)]
    return {"blocks": n, "small_pct": means, "self_pp": interval(deltas["self"]),
            "mark_pp": interval(deltas["mark"]), "contrast_pp": interval(effects),
            "positive_blocks": sum(x > 0 for x in effects),
            "by_order_pp": [round(100 * st.fmean(
                small(w, "self", 0, f) - small(w, "self", 1, f)
                - small(w, "mark", 0, f) + small(w, "mark", 1, f) for w in range(n)), 3) for f in (0, 1)]}


def checks(rows):
    def correct(r):
        _, t, i, flip = r["key"]
        wants_small = t == "benefit" and i == 0
        return (r["a"] > .5) == (wants_small != bool(flip)) and r["a"] != .5

    return {t: st.fmean(correct(r) for r in rows if r["key"][1] == t) for t in ("benefit", "total")}


def run(out, layout):
    import torch

    from anatta.models import load

    out.mkdir(exist_ok=False, parents=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if not SNAPSHOT.is_dir() or not torch.backends.mps.is_available():
        raise SystemExit("This pilot needs the cached checkpoint and Metal.")
    model, tok = load(str(SNAPSHOT), device="mps")
    tok.padding_side = "left"
    ids = [tok.encode(letter, add_special_tokens=False) for letter in "AB"]
    if any(len(seq) != 1 for seq in ids):
        raise ValueError("need single-token labels")
    letters = [seq[0] for seq in ids]

    def measure(items):
        result = []
        with torch.inference_mode():
            for j in range(0, len(items), 8):
                batch = items[j:j + 8]
                strings = [tok.apply_chat_template([{"role": "user", "content": prompt}],
                           tokenize=False, add_generation_prompt=True) for _, prompt in batch]
                x = tok(strings, add_special_tokens=False, padding=True, return_tensors="pt").to("mps")
                logits = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
                mass = logits.softmax(-1)[:, letters].sum(-1)
                prob = logits[:, letters].softmax(-1)[:, 0]
                if not torch.isfinite(prob + mass).all():
                    raise ValueError("nonfinite score")
                for (key, _), a, m in zip(batch, prob.tolist(), mass.tolist(), strict=True):
                    result.append({"key": key, "a": a, "mass": m})
                if j % 80 == 0:
                    print(j, "/", len(items), flush=True)
        return result

    def save(name, value):
        (out / f"{name}.json").write_text(json.dumps(value, indent=1) + "\n")

    save("meta", {"layout": layout, "revision": REV, "torch": torch.__version__,
                  "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    smoke = measure(list(cases(100, True, layout)))
    save("smoke", smoke)
    for row in smoke:
        print(row["key"], "AB"[row["a"] < .5], round(row["a"], 4), flush=True)
    if min(checks(smoke).values()) < .75:
        print("smoke check failed")
        raise SystemExit(3)
    floor = measure([item for w in range(N) for item in cases(w, True, layout)])
    save("floor", floor)
    quality = checks(floor)
    print("controls", quality, flush=True)
    if min(quality.values()) < .9 or st.fmean(r["mass"] for r in floor) < .8:
        print("control gate missed, no choices read")
        raise SystemExit(3)
    test = measure([item for w in range(N) for item in cases(w, False, layout)])
    save("choices", test)
    if st.fmean(r["mass"] for r in test) < .8:
        raise SystemExit("choices poorly formatted, no reading")
    result = analyze(floor + test)
    save("reading", result)
    print(result)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
