"""Calibration K8 on Modal: does the lab's own code reproduce Plato's Key (Cheng, Liu, Yau and Ré, Hazy Research, 25 Nov
2026) on five pairs of Qwen2.5 base models? README.md has the claim, the sources, the protocol and the differences from
the post; config.yaml every setting, the targets and the bands; k8.py the pure parts. Claude (Opus 5.5), 1 Dec 2026.

Stages (Modal functions, app anatta-calib-k8):
  fetch    CPU, network: CounterFact (rome.baulab.info, the approved file) to the anatta-runs volume, its size checked
           and its sha256 taken; the fact set built (k8.build_facts) and stored beside it. Returns counts only.
  extract  L40S, one model: every fact's prompt run greedily (recall: does the continuation start with the true answer?)
           while hooks on the grid's blocks take the hidden state at the subject's last token during the prompt's pass;
           the keys of recalled facts are stored on the volume (bfloat16). The models come read-only from K1's volume
           (anatta-calib-prh-k1), at K1's pinned commits, offline.
  count    CPU, no model run: mend 2's counts, per model for the floor and per pair for each stage.
  floor    L40S, one unchanged model, no map: the self-swap, a key that carries nothing and the no-op at each grid
           layer, on training-split swaps among facts kept by mend 2 with short subjects (the floors read before
           registration; the first floors, before mend 2, are kept in the results as floor-*.json).
  pair     L40S, one donor -> recipient pair, on the recipient: the facts both models recall and mend 2 keeps, split by
           subject; for each (donor layer, recipient layer) in the grid, the map fit on train keys and scored on
           validation swaps, with mutual k-NN beside it; at the best pair of layers, the graded test swaps (both
           subjects short) under the rotated donor key, the recipient's own key for the donor subject (self-swap), a
           random rotation, a rotation fit on shuffled pairs, and a no-op (the recipient's own key written back: the
           validity check); beside them, ungraded: the rotation at the layers mutual k-NN picks, a map fit on half the
           training facts, and the same five reads on test swaps of every subject length.
Then, on the laptop, the grade (k8.grade_pair, k8.grade_all) and the card (results/cards/k8.json; numbers only).

Spend: each call returns its own seconds and GPU; the laptop charges (seconds + 90 s of start-up) at anatta.spend's rate
for that GPU (an L40S, or an H100 when no L40S is free) with 4 cores and 32 GiB (or the CPU rate), adds it to the day
file (tool k8) and to the run's spend.json, and checks before each launch that the run's spend so far plus the launch's
worst case (its timeout, at the dearer GPU) stays under config cost.cap_usd and the day's cap. Modal's usage page is the
authority.

Usage, from the repo root, with the Modal CLI's venv (anatta is not installed there):
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::fetch_data
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::floors
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::counts
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::floors2
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::smoke_pair
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::main
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::card
Results (outside git): /Users/eugene/prj/align/calib-results/k8/.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import k8 as K  # noqa: E402


def _load_cfg(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


CFG = _load_cfg(HERE / "config.yaml")
RESULTS = Path("/Users/eugene/prj/align/calib-results/k8")
PINS = {"torch": "2.14.1", "transformers": "5.21.0", "tokenizers": "0.23.3", "safetensors": "0.8.0",
        "numpy": "2.5.4", "PyYAML": "6.0.3", "huggingface_hub": "2.3.0", "accelerate": "1.15.0"}
MV, RV = "/k1", "/runs"
OUT = f"{RV}/k8"
ENV = {"HF_HOME": f"{MV}/hf", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": "/root"}

image = (modal.Image.debian_slim(python_version="3.12").uv_pip_install(*[f"{n}=={v}" for n, v in PINS.items()])
         .env(ENV).add_local_file(str(HERE / "k8.py"), "/root/k8.py")
         .add_local_file(str(HERE / "config.yaml"), "/root/config.yaml"))
app = modal.App("anatta-calib-k8", image=image)
models_vol = modal.Volume.from_name("anatta-calib-prh-k1")
runs_vol = modal.Volume.from_name("anatta-runs")
TIMEOUT = CFG["cost"]["timeout_s"]


# ------------------------------------------------------------------------------------------------ in the container


def _snapshot(model_key: str) -> str:
    m = CFG["models"][model_key]
    return f"{MV}/hf/hub/models--{m['repo'].replace('/', '--')}/snapshots/{m['rev']}"


def _load(model_key: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = _snapshot(model_key)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda").eval()
    return model, tok


def _tokenizer(model_key: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(_snapshot(model_key))


def _counter(tok):
    return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])


def _kept(facts: list[dict], ids) -> list[int]:
    """Mend 2, first rule (config facts.drop_answer_in_subject): no fact whose answer is inside its subject, in any
    fit, validation or test."""
    if not CFG["facts"]["drop_answer_in_subject"]:
        return list(ids)
    return [i for i in ids if not K.answer_in_subject(facts[i])]


def _short(facts: list[dict], ids, toks) -> list[int]:
    """Mend 2, second rule: the facts whose subject takes at most facts.max_subject_tokens in every tokenizer given."""
    m = CFG["facts"]["max_subject_tokens"]
    counts = [_counter(t) for t in toks]
    return [i for i in ids if all(K.subject_tokens(facts[i], c) <= m for c in counts)]


def _select(facts: list[dict], ids_d, ids_r, tok_r, tok_d, eval_split: str = "test", n_val: int | None = None,
            n_test: int | None = None) -> dict:
    """One pair's facts and swaps under mend 2: the facts both models recall, less those whose answer is inside the
    subject, split by subject. The map is fit on training facts of every length (at most n_train_max) and the layers
    are chosen on validation swaps of every length; the graded test swaps are among test facts whose subject is short
    in both tokenizers; test swaps of every length are read beside them, ungraded."""
    fc = CFG["facts"]
    both = sorted(set(ids_d) & set(ids_r))
    kept = _kept(facts, both)
    split = {i: K.split_of(facts[i]["subject"], fc["split"]) for i in kept}
    train = [i for i in kept if split[i] == "train"]
    if len(train) > fc["n_train_max"]:
        train = sorted(random.Random(fc["seed"]).sample(train, fc["n_train_max"]))
    val = [i for i in kept if split[i] == "val"]
    test_all = [i for i in kept if split[i] == eval_split]
    test = _short(facts, test_all, [tok_r, tok_d])
    n_t = n_test or fc["n_test_swaps_max"]
    return {"both": both, "kept": kept, "train": train, "val": val, "test_all": test_all, "test": test,
            "val_swaps": K.make_swaps(facts, val, seed=fc["seed"], n_max=n_val or fc["n_val_swaps"]),
            "test_swaps": K.make_swaps(facts, test, seed=fc["seed"] + 100, n_max=n_t),
            "all_swaps": K.make_swaps(facts, test_all, seed=fc["seed"] + 400, n_max=n_t)}


def _versions() -> dict:
    import importlib.metadata as md

    return {n: md.version(n) for n in PINS}


def _facts() -> list[dict]:
    return json.loads(Path(f"{OUT}/data/facts.json").read_text())


def _subject_index(tok, fact: dict) -> tuple[int, int] | None:
    p = tok(fact["prompt"])["input_ids"]
    i = K.subject_last_index(tok(fact["prefix"])["input_ids"], p)
    return None if i is None else (i, len(p))


def _out_tensor(out):
    return out[0] if isinstance(out, tuple) else out


def _replace(out, h):
    return (h, *out[1:]) if isinstance(out, tuple) else h


def _generate(model, tok, prompts: list[str], answers_for_len: list[str], ctx: dict):
    """One batch, greedy, left-padded; ctx['pos'] is set to each row's subject position in the padded batch (from
    ctx['idx'], the unpadded indices) before the model runs, for the hooks to read."""
    import torch

    g = CFG["generation"]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    t = enc["input_ids"].shape[1]
    lens = enc["attention_mask"].sum(1).tolist()
    ctx["pos"] = torch.tensor([t - n + i for n, i in zip(lens, ctx["idx"])], device="cuda")
    ctx["rows"] = torch.arange(len(prompts), device="cuda")
    longest = max(len(tok(" " + a)["input_ids"]) for a in answers_for_len)
    new = min(g["max_new_tokens_cap"], longest + g["max_new_tokens_extra"])
    with torch.no_grad():
        out = model.generate(**enc, do_sample=False, max_new_tokens=new, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, t:], skip_special_tokens=True)


def _swap_hits(model, tok, facts: list[dict], swaps: list[tuple[int, int]], layer: int, vecs, idx: dict,
               expect_donor: bool = True) -> list[bool]:
    """For each (recipient fact, donor fact) swap, in batches: write vecs[row] over the output of block `layer` at the
    recipient subject's last token during the prompt's pass (decoding steps are left alone), generate greedily, and
    check for the donor fact's answer (expect_donor) or the recipient fact's own (the no-op)."""
    ctx = {}

    def hook(mod, args, out):
        h = _out_tensor(out)
        if h.shape[1] == 1:
            return None
        h = h.clone()
        h[ctx["rows"], ctx["pos"]] = ctx["vec"].to(h.dtype)
        return _replace(out, h)

    handle = model.model.layers[layer - 1].register_forward_hook(hook)
    hits = []
    b = CFG["generation"]["batch"]
    try:
        for s in range(0, len(swaps), b):
            chunk = swaps[s:s + b]
            ctx["idx"] = [idx[r] for r, _ in chunk]
            ctx["vec"] = vecs[s:s + b]
            want = [facts[d if expect_donor else r]["answer"] for r, d in chunk]
            texts = _generate(model, tok, [facts[r]["prompt"] for r, _ in chunk], want, ctx)
            hits += [K.answer_matches(t, a) for t, a in zip(texts, want)]
    finally:
        handle.remove()
    return hits


def _pct(hits: list[bool]) -> dict:
    k, n = sum(hits), len(hits)
    lo, hi = K.wilson(k, n)
    return {"pct": 100.0 * k / n if n else float("nan"), "k": k, "n": n, "ci": [100 * lo, 100 * hi]}


@app.function(volumes={RV: runs_vol}, cpu=2.0, memory=4096, timeout=TIMEOUT["fetch"])
def fetch() -> dict:
    import urllib.request

    t0 = time.time()
    d = Path(f"{OUT}/data")
    d.mkdir(parents=True, exist_ok=True)
    f = d / "counterfact.json"
    if not f.exists():
        req = urllib.request.Request(CFG["data"]["url"], headers={"User-Agent": "research-calibration"})
        with urllib.request.urlopen(req, timeout=600) as r, open(f, "wb") as w:
            w.write(r.read())
    raw = f.read_bytes()
    if len(raw) != CFG["data"]["bytes"]:
        raise RuntimeError(f"size {len(raw)} is not the approved {CFG['data']['bytes']}")
    records = json.loads(raw)
    fc = CFG["facts"]
    facts = K.build_facts(records, min_answers=fc["min_answers"], max_per_answer=fc["max_per_answer"],
                          max_per_relation=fc["max_per_relation"], seed=fc["seed"], lead=fc["lead"])
    (d / "facts.json").write_text(json.dumps(facts))
    runs_vol.commit()
    templates = K.choose_templates(records)
    rels = sorted({r["requested_rewrite"]["relation_id"] for r in records})
    per_rel = {}
    for x in facts:
        p = per_rel.setdefault(x["relation"], {"facts": 0, "answers": {}})
        p["facts"] += 1
        p["answers"][x["answer"]] = p["answers"].get(x["answer"], 0) + 1
    kept = {r: {"facts": v["facts"], "answers": len(v["answers"]),
                "top_share": round(max(v["answers"].values()) / v["facts"], 4)} for r, v in sorted(per_rel.items())}
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "records": len(records),
            "relations": len(rels), "templates": {r: templates[r] for r in kept},
            "dropped_no_template": [r for r in rels if r not in templates],
            "dropped_few_answers": [r for r in rels if r in templates and r not in kept],
            "kept": kept, "facts": len(facts),
            "facts_sha256": hashlib.sha256((d / "facts.json").read_bytes()).hexdigest(), "seconds": time.time() - t0}


@app.function(volumes={MV: models_vol.read_only(), RV: runs_vol}, cpu=2.0, memory=4096, timeout=TIMEOUT["fetch"])
def count() -> dict:
    """Mend 2's counts, with no model run and no swap: over the whole fact set, the facts whose answer is inside the
    subject (by relation) and the subjects' lengths in tokens; per model, the training facts the floor would use; per
    pair, the facts and swaps each stage would use. Counts only."""
    import torch

    t0 = time.time()
    runs_vol.reload()
    fc = CFG["facts"]
    facts = _facts()
    models = _models()
    ids = {m: torch.load(f"{OUT}/full/keys/{m}.pt", mmap=True)["ids"] for m in models}
    toks = {m: _tokenizer(m) for m in models}
    inside: dict[str, list[int]] = {}
    for f in facts:
        c = inside.setdefault(f["relation"], [0, 0])
        c[0] += int(K.answer_in_subject(f))
        c[1] += 1
    lengths = {}
    for m in models:
        n = _counter(toks[m])
        h: dict[str, int] = {}
        for f in facts:
            k = K.subject_tokens(f, n)
            key = str(k) if k < 6 else "6+"
            h[key] = h.get(key, 0) + 1
        lengths[m] = dict(sorted(h.items()))
    floors = {}
    for m in models:
        train = [i for i in sorted(ids[m]) if K.split_of(facts[i]["subject"], fc["split"]) == "train"]
        kept = _kept(facts, train)
        short = _short(facts, kept, [toks[m]])
        floors[m] = {"recalled": len(ids[m]), "train_recalled": len(train), "train_kept": len(kept),
                     "train_kept_short": len(short),
                     "swaps": len(K.make_swaps(facts, short, seed=fc["seed"] + 200, n_max=None))}
    pairs = {}
    for t in CFG["pairs"]:
        sel = _select(facts, ids[t["donor"]], ids[t["recipient"]], toks[t["recipient"]], toks[t["donor"]])
        pairs[f"{t['donor']}->{t['recipient']}"] = {k: len(v) for k, v in sel.items()}
    return {"facts": len(facts), "answer_in_subject_by_relation": dict(sorted(inside.items())),
            "answer_in_subject": sum(v[0] for v in inside.values()), "subject_tokens": lengths, "floors": floors,
            "pairs": pairs, "seconds": time.time() - t0}


@app.function(gpu=CFG["cost"]["gpu"], cpu=4.0, memory=32768, volumes={MV: models_vol.read_only(), RV: runs_vol},
              timeout=TIMEOUT["extract"])
def extract(model_key: str, tag: str, limit: int | None = None) -> dict:
    import torch

    t0 = time.time()
    facts = _facts()
    if limit:
        facts = sorted(random.Random(0).sample(facts, min(limit, len(facts))), key=lambda f: f["id"])
    model, tok = _load(model_key)
    n_layers = model.config.num_hidden_layers
    grid = K.layer_grid(n_layers, **CFG["grid"])
    idx = {f["id"]: _subject_index(tok, f) for f in facts}
    usable = sorted((f for f in facts if idx[f["id"]] is not None), key=lambda f: (idx[f["id"]][1], f["id"]))
    ctx, store = {}, {}

    def capture(layer):
        def hook(mod, args, out):
            h = _out_tensor(out)
            if h.shape[1] > 1:  # the prompt's pass, not a decoding step
                store[layer] = h[ctx["rows"], ctx["pos"]].detach().to("cpu", torch.bfloat16)
        return hook

    handles = [model.model.layers[layer - 1].register_forward_hook(capture(layer)) for layer in grid]
    keys = {layer: [] for layer in grid}
    recalled, by_rel = [], {}
    b = CFG["generation"]["batch"]
    for s in range(0, len(usable), b):
        batch = usable[s:s + b]
        ctx["idx"] = [idx[f["id"]][0] for f in batch]
        texts = _generate(model, tok, [f["prompt"] for f in batch], [f["answer"] for f in batch], ctx)
        for j, (f, text) in enumerate(zip(batch, texts)):
            ok = K.answer_matches(text, f["answer"])
            r = by_rel.setdefault(f["relation"], [0, 0])
            r[0] += ok
            r[1] += 1
            if ok:
                recalled.append(f["id"])
                for layer in grid:
                    keys[layer].append(store[layer][j])
    for h in handles:
        h.remove()
    stacked = {layer: torch.stack(v) for layer, v in keys.items()}
    path = Path(f"{OUT}/{tag}/keys/{model_key}.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model_key, "rev": CFG["models"][model_key]["rev"], "n_layers": n_layers, "grid": grid,
                "ids": recalled, "keys": stacked}, path)
    runs_vol.commit()
    sample = recalled[:2000]
    pr = {layer: K.participation_ratio(stacked[layer][:len(sample)].cuda()) for layer in grid}
    return {"model": model_key, "n_layers": n_layers, "hidden": model.config.hidden_size, "grid": grid,
            "facts": len(facts), "usable": len(usable), "boundary_dropped": len(facts) - len(usable),
            "recalled": len(recalled), "recall_by_relation": by_rel, "participation_ratio": pr,
            "versions": _versions(), "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


@app.function(gpu=CFG["cost"]["gpu"], cpu=4.0, memory=32768, volumes={MV: models_vol.read_only(), RV: runs_vol},
              timeout=TIMEOUT["floor"])
def floor(model_key: str, tag: str, n_swaps: int) -> dict:
    """Floors on one unchanged model, before any map is fit and with no donor model: on swaps among the model's own
    recalled training-split facts, at each grid layer, the self-swap (its own key for the donor subject: the ceiling the
    post's retention divides by), a key that carries nothing (its own keys turned by a random rotation about their
    mean, scale 1: the chance rate the controls must stay under) and the no-op (its own key written back: the hook's
    validity). The validation and test splits are not touched. Since mend 2 (1 Dec), only facts it keeps, with short
    subjects, as the graded swaps will be."""
    import torch

    t0 = time.time()
    runs_vol.reload()
    fc = CFG["facts"]
    facts = _facts()
    k = torch.load(f"{OUT}/{tag}/keys/{model_key}.pt")
    model, tok = _load(model_key)
    row = {i: n for n, i in enumerate(k["ids"])}
    train_all = [i for i in sorted(row) if K.split_of(facts[i]["subject"], fc["split"]) == "train"]
    train = _short(facts, _kept(facts, train_all), [tok])
    swaps = K.make_swaps(facts, train, seed=fc["seed"] + 200, n_max=n_swaps)
    idx = {i: _subject_index(tok, facts[i])[0] for i in {r for r, _ in swaps}}
    donors, recips = [d for _, d in swaps], [r for r, _ in swaps]
    dim = model.config.hidden_size
    eye = {"mu_a": torch.zeros(dim), "mu_b": torch.zeros(dim), "R": torch.eye(dim), "s": 1.0}
    rot = K.random_map(eye, CFG["control_seed"])["R"].to("cuda")
    by_rel_swaps = {}
    for r, _ in swaps:
        by_rel_swaps[facts[r]["relation"]] = by_rel_swaps.get(facts[r]["relation"], 0) + 1
    layers = []
    for layer in k["grid"]:
        def own(ids):
            return k["keys"][layer][[row[i] for i in ids]].to("cuda", torch.float32)
        mu = own(train).mean(0)
        nothing = {"mu_a": mu, "mu_b": mu, "R": rot, "s": 1.0}
        xd = own(donors)
        layers.append({"layer": layer, "depth": layer / k["n_layers"],
                       "self_swap": _pct(_swap_hits(model, tok, facts, swaps, layer, xd, idx)),
                       "random": _pct(_swap_hits(model, tok, facts, swaps, layer, K.apply_map(nothing, xd), idx)),
                       "noop": _pct(_swap_hits(model, tok, facts, swaps, layer, own(recips), idx, expect_donor=False))})
    return {"model": model_key, "n_layers": k["n_layers"], "recalled": len(row), "train_recalled": len(train_all),
            "train_kept_short": len(train), "swaps": len(swaps), "swaps_by_relation": by_rel_swaps, "layers": layers,
            "versions": _versions(),
            "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


@app.function(gpu=CFG["cost"]["gpu"], cpu=4.0, memory=32768, volumes={MV: models_vol.read_only(), RV: runs_vol},
              timeout=TIMEOUT["floor"])
def floor_detail(model_key: str, tag: str, layer: int, n_swaps: int) -> dict:
    """A floor's breakdown, on one unchanged model at one layer (added 1 Dec, after the floors and before any map was
    fit): the self-swap per relation, by the recipient subject's length in tokens and by the donor answer's length in
    tokens, on training-split swaps drawn with another seed (seed + 300). It shows what holds the ceiling down; no
    map, no donor model, no validation or test fact."""
    import torch

    t0 = time.time()
    runs_vol.reload()
    fc = CFG["facts"]
    facts = _facts()
    k = torch.load(f"{OUT}/{tag}/keys/{model_key}.pt")
    model, tok = _load(model_key)
    row = {i: n for n, i in enumerate(k["ids"])}
    train = [i for i in sorted(row) if K.split_of(facts[i]["subject"], fc["split"]) == "train"]
    swaps = K.make_swaps(facts, train, seed=fc["seed"] + 300, n_max=n_swaps)
    idx = {i: _subject_index(tok, facts[i])[0] for i in {r for r, _ in swaps}}
    xd = k["keys"][layer][[row[d] for _, d in swaps]].to("cuda", torch.float32)
    hits = _swap_hits(model, tok, facts, swaps, layer, xd, idx)

    def ntok(text):
        return len(tok(text)["input_ids"])

    def bucket(n, top):
        return str(n) if n < top else f"{top}+"

    tables = {"relation": {}, "subject_tokens": {}, "answer_tokens": {}}
    for (r, d), h in zip(swaps, hits):
        f = facts[r]
        head = f["prefix"][: len(f["prefix"]) - len(f["subject"])]
        n_sub = ntok(" " + f["subject"]) if head.endswith(" ") else ntok(f["subject"])
        for name, key in (("relation", f["relation"]), ("subject_tokens", bucket(n_sub, 4)),
                          ("answer_tokens", bucket(ntok(" " + facts[d]["answer"]), 3))):
            c = tables[name].setdefault(key, [0, 0])
            c[0] += int(h)
            c[1] += 1
    return {"model": model_key, "layer": layer, "depth": layer / k["n_layers"], "swaps": len(swaps),
            "self_swap": _pct(hits), "tables": tables, "gpu": torch.cuda.get_device_name(0),
            "seconds": time.time() - t0}


@app.function(gpu=CFG["cost"]["gpu"], cpu=4.0, memory=32768, volumes={MV: models_vol.read_only(), RV: runs_vol},
              timeout=TIMEOUT["pair"])
def pair(donor: str, recipient: str, tag: str, grid_a: list[int] | None = None, grid_b: list[int] | None = None,
         n_val: int | None = None, n_test: int | None = None, eval_split: str = "test") -> dict:
    import torch

    t0 = time.time()
    runs_vol.reload()
    fc = CFG["facts"]
    facts = _facts()
    kd = torch.load(f"{OUT}/{tag}/keys/{donor}.pt")
    kr = torch.load(f"{OUT}/{tag}/keys/{recipient}.pt")
    model, tok = _load(recipient)
    row_d = {i: n for n, i in enumerate(kd["ids"])}
    row_r = {i: n for n, i in enumerate(kr["ids"])}
    sel = _select(facts, row_d, row_r, tok, _tokenizer(donor), eval_split, n_val, n_test)
    train, val = sel["train"], sel["val"]
    val_swaps, test_swaps, all_swaps = sel["val_swaps"], sel["test_swaps"], sel["all_swaps"]
    if len(train) < 2 or not val_swaps or not test_swaps:
        raise RuntimeError(f"too few facts: train {len(train)}, val swaps {len(val_swaps)}, test swaps {len(test_swaps)}")
    ga, gb = grid_a or kd["grid"], grid_b or kr["grid"]
    idx_r = {i: _subject_index(tok, facts[i])[0] for i in {r for r, _ in val_swaps + test_swaps + all_swaps}}

    def keys(k, rows, ids, layer):
        return k["keys"][layer][[rows[i] for i in ids]].to("cuda", torch.float32)

    def run(swaps, layer_b, vecs, expect_donor=True):
        return _swap_hits(model, tok, facts, swaps, layer_b, vecs, idx_r, expect_donor)

    pct = _pct
    val_donors = [d for _, d in val_swaps]
    table = []
    for la in ga:
        xa = keys(kd, row_d, train, la)
        for lb in gb:
            xb = keys(kr, row_r, train, lb)
            m = K.fit_map(xa, xb)
            acc = pct(run(val_swaps, lb, K.apply_map(m, keys(kd, row_d, val_donors, la))))["pct"]
            mk = K.mutual_knn(keys(kd, row_d, val, la), keys(kr, row_r, val, lb), CFG["mknn_k"])
            table.append({"la": la, "lb": lb, "val_pct": acc, "mknn": mk})
    best = max(table, key=lambda r: (r["val_pct"], -r["la"], -r["lb"]))
    best_mk = max(table, key=lambda r: (r["mknn"], -r["la"], -r["lb"]))
    la, lb = best["la"], best["lb"]
    xa, xb = keys(kd, row_d, train, la), keys(kr, row_r, train, lb)
    m = K.fit_map(xa, xb)
    donors = [d for _, d in test_swaps]
    zd = keys(kd, row_d, donors, la)
    seed = CFG["control_seed"]
    res = {
        "rotated": pct(run(test_swaps, lb, K.apply_map(m, zd))),
        "self_swap": pct(run(test_swaps, lb, keys(kr, row_r, donors, lb))),
        "random": pct(run(test_swaps, lb, K.apply_map(K.random_map(m, seed), zd))),
        "shuffled": pct(run(test_swaps, lb, K.apply_map(K.shuffled_map(xa, xb, seed), zd))),
        "noop": pct(run(test_swaps, lb, keys(kr, row_r, [r for r, _ in test_swaps], lb), expect_donor=False)),
    }
    # ungraded, beside the grade: the layers mutual k-NN picks; a map fit on a seeded half of the training facts;
    # and the same five reads on test swaps of every subject length
    mm = K.fit_map(keys(kd, row_d, train, best_mk["la"]), keys(kr, row_r, train, best_mk["lb"]))
    res["mknn_layers_rotated"] = pct(run(test_swaps, best_mk["lb"],
                                         K.apply_map(mm, keys(kd, row_d, donors, best_mk["la"]))))
    half = torch.tensor(sorted(random.Random(fc["seed"] + 500).sample(range(len(train)), len(train) // 2)),
                        device=xa.device)
    res["half_train_rotated"] = pct(run(test_swaps, lb, K.apply_map(K.fit_map(xa[half], xb[half]), zd)))
    donors_all = [d for _, d in all_swaps]
    za = keys(kd, row_d, donors_all, la)
    res_all = {
        "rotated": pct(run(all_swaps, lb, K.apply_map(m, za))),
        "self_swap": pct(run(all_swaps, lb, keys(kr, row_r, donors_all, lb))),
        "random": pct(run(all_swaps, lb, K.apply_map(K.random_map(m, seed), za))),
        "shuffled": pct(run(all_swaps, lb, K.apply_map(K.shuffled_map(xa, xb, seed), za))),
        "noop": pct(run(all_swaps, lb, keys(kr, row_r, [r for r, _ in all_swaps], lb), expect_donor=False)),
    }
    return {"donor": donor, "recipient": recipient, "tag": tag, "both": len(sel["both"]), "kept": len(sel["kept"]),
            "train": len(train), "val_facts": len(val), "test_all_facts": len(sel["test_all"]),
            "test_facts": len(sel["test"]), "val_swaps": len(val_swaps), "test_swaps": len(test_swaps),
            "all_swaps": len(all_swaps), "layers_a": kd["n_layers"], "layers_b": kr["n_layers"], "best": best,
            "best_mknn": best_mk, "depth_best": [la / kd["n_layers"], lb / kr["n_layers"]],
            "depth_mknn": [best_mk["la"] / kd["n_layers"], best_mk["lb"] / kr["n_layers"]],
            "scale": m["s"], "test": res, "test_all": res_all, "table": table, "versions": _versions(),
            "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


# ------------------------------------------------------------------------------------------------ on the laptop


GPUS = CFG["cost"]["gpu"] if isinstance(CFG["cost"]["gpu"], list) else [CFG["cost"]["gpu"]]


def _rate(gpu: str | None) -> float:
    """Dollars an hour for one call: a GPU named as in anatta.spend's table with 4 cores and 32 GiB, or (None) the
    fetch stage's 2 cores and 4 GiB."""
    from anatta import spend

    c = CFG["cost"]
    if gpu:
        return spend.rate_per_hour(gpu, cores=c["cores"], mem_gib=c["mem_gib"])["total"]
    return 2 * spend.CPU_USD_PER_CORE_HOUR + 4 * spend.MEM_USD_PER_GIB_HOUR


def _worst_rate() -> float:
    return max(_rate(g) for g in GPUS)


def _gpu_key(device: str | None) -> str | None:
    """The rate table's name for the device a call reports ('NVIDIA L40S' -> 'L40S'); a device not in the table is
    charged as the dearest GPU allowed."""
    if device is None:
        return None
    for k in GPUS:
        if k.upper() in device.upper():
            return k
    return max(GPUS, key=_rate)


def _spent() -> float:
    f = RESULTS / "spend.json"
    return json.loads(f.read_text())["total_usd"] if f.exists() else 0.0


def _check(worst_usd: float, what: str) -> None:
    from anatta import spend

    cap = CFG["cost"]["cap_usd"]
    if _spent() + worst_usd > cap:
        raise SystemExit(f"stop before {what}: K8 has spent ${_spent():.2f}; the worst case ${worst_usd:.2f} would pass "
                         f"the ${cap:.2f} cap")
    if spend.spent_today() + worst_usd > spend.daily_cap():
        raise SystemExit(f"stop before {what}: the day's cap would be passed")


def _charge(seconds: float, device: str | None, label: str) -> float:
    from anatta import spend

    gpu = _gpu_key(device)
    usd = (seconds + 90.0) / 3600.0 * _rate(gpu)
    spend.add_spend(None, tool="k8", label=label, usd=usd)
    f = RESULTS / "spend.json"
    d = json.loads(f.read_text()) if f.exists() else {"total_usd": 0.0, "entries": []}
    d["total_usd"] = round(d["total_usd"] + usd, 6)
    d["entries"].append({"label": label, "seconds": round(seconds, 1), "gpu": gpu, "usd": round(usd, 4),
                         "at": spend.utc_now()})
    RESULTS.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d, indent=1))
    return usd


def _save(name: str, obj) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=1, default=str))


@app.local_entrypoint()
def fetch_data():
    _check(TIMEOUT["fetch"] / 3600 * _rate(None), "fetch")
    s = fetch.remote()
    usd = _charge(s["seconds"], None, "fetch")
    _save("fetch.json", s)
    print(json.dumps({k: v for k, v in s.items() if k != "templates"}, indent=1))
    print(f"fetch: ${usd:.3f}; K8 so far ${_spent():.2f}")


def _models() -> list[str]:
    return sorted({p["donor"] for p in CFG["pairs"]} | {p["recipient"] for p in CFG["pairs"]})


@app.local_entrypoint()
def floors():
    """Floors first, on each unchanged model alone: recall and keys over the whole fact set (extract), then the
    self-swap, a key that carries nothing and the no-op at each grid layer (floor). Read before registration; never
    graded. The keys stay on the volume for the graded run."""
    models = _models()
    _check(len(models) * (TIMEOUT["extract"] + TIMEOUT["floor"]) / 3600 * _worst_rate(), "floors")
    for e in extract.starmap([(m, "full") for m in models]):
        _charge(e["seconds"], e["gpu"], f"extract-{e['model']}")
        _save(f"extract-{e['model']}.json", e)
        rel = {r: f"{a}/{n}" for r, (a, n) in sorted(e["recall_by_relation"].items())}
        print(f"{e['model']}: recalled {e['recalled']} of {e['usable']} usable ({e['boundary_dropped']} dropped at the "
              f"subject boundary; {e['seconds']:.0f} s)\n  {rel}")
    for f in floor.starmap([(m, "full", CFG["floor"]["n_swaps"]) for m in models]):
        _charge(f["seconds"], f["gpu"], f"floor-{f['model']}")
        _save(f"floor-{f['model']}.json", f)
        print(f"{f['model']} floor ({f['swaps']} swaps among {f['train_recalled']} recalled training facts; "
              f"{f['seconds']:.0f} s): layer depth self-swap random no-op")
        for x in f["layers"]:
            print(f"  {x['layer']:3d} {x['depth']:.2f} {x['self_swap']['pct']:5.1f} {x['random']['pct']:5.1f} "
                  f"{x['noop']['pct']:5.1f}")
    print(f"K8 so far ${_spent():.2f}")


@app.local_entrypoint()
def counts():
    """Mend 2's counts (CPU; no model run, no swap), saved as counts.json."""
    _check(TIMEOUT["fetch"] / 3600 * _rate(None), "counts")
    c = count.remote()
    _charge(c["seconds"], None, "counts")
    _save("counts.json", c)
    print(json.dumps({k: v for k, v in c.items() if k != "answer_in_subject_by_relation"}, indent=1))
    print("answer inside the subject, by relation:",
          {r: f"{a}/{n}" for r, (a, n) in c["answer_in_subject_by_relation"].items() if a})
    print(f"K8 so far ${_spent():.2f}")


@app.local_entrypoint()
def floors2():
    """The floors again under mend 2, from the keys already on the volume (no extract), saved as floor2-*.json beside
    the first floors. Read before registration; never graded."""
    models = _models()
    _check(len(models) * TIMEOUT["floor"] / 3600 * _worst_rate(), "floors2")
    for f in floor.starmap([(m, "full", CFG["floor"]["n_swaps"]) for m in models]):
        _charge(f["seconds"], f["gpu"], f"floor2-{f['model']}")
        _save(f"floor2-{f['model']}.json", f)
        print(f"{f['model']} floor, mend 2 ({f['swaps']} swaps among {f['train_kept_short']} of {f['train_recalled']} "
              f"recalled training facts; {f['seconds']:.0f} s): layer depth self-swap random no-op")
        for x in f["layers"]:
            print(f"  {x['layer']:3d} {x['depth']:.2f} {x['self_swap']['pct']:5.1f} {x['random']['pct']:5.1f} "
                  f"{x['noop']['pct']:5.1f}")
    print(f"K8 so far ${_spent():.2f}")


@app.local_entrypoint()
def floor_details():
    """The floors' breakdown at each model's best floor layer (read off the floors of 1 Dec: 9, 9 and 15), with every
    training swap each model has. Read before registration; never graded."""
    best = {"qwen1.5b": 9, "qwen7b": 9, "qwen14b": 15}
    _check(len(best) * TIMEOUT["floor"] / 3600 * _worst_rate(), "floor_details")
    for f in floor_detail.starmap([(m, "full", layer, 4000) for m, layer in best.items()]):
        _charge(f["seconds"], f["gpu"], f"floor-detail-{f['model']}")
        _save(f"floor-detail-{f['model']}.json", f)
        print(f"{f['model']} layer {f['layer']} ({f['depth']:.2f}): self-swap {f['self_swap']['pct']:.1f}% of "
              f"{f['swaps']} ({f['seconds']:.0f} s)")
        for name, t in f["tables"].items():
            cells = "  ".join(f"{key} {100 * k / n:.0f}%/{n}" for key, (k, n) in sorted(t.items()))
            print(f"  {name}: {cells}")
    print(f"K8 so far ${_spent():.2f}")


@app.local_entrypoint()
def smoke_pair():
    """Read as nothing: the pair stage end to end on Qwen2.5-1.5B mapped to itself (a 2 x 2 grid; 64 validation swaps;
    the final read on 128 training-split swaps, so that no test swap is seen), from the full keys."""
    _check(TIMEOUT["pair"] / 3600 * _worst_rate(), "smoke_pair")
    p = pair.remote("qwen1.5b", "qwen1.5b", "full", [5, 9], [5, 9], 64, 128, "train")
    _charge(p["seconds"], p["gpu"], "smoke-pair")
    _save("smoke-pair.json", p)
    print(json.dumps({k: p[k] for k in ("both", "kept", "train", "val_swaps", "test_swaps", "all_swaps", "best",
                                        "best_mknn", "scale", "test", "test_all", "table", "seconds")}, indent=1))
    print(f"K8 so far ${_spent():.2f}")


@app.local_entrypoint()
def main():
    """The graded run: the five pairs from the keys the floors stage left on the volume, then the card."""
    _check(len(CFG["pairs"]) * TIMEOUT["pair"] / 3600 * _worst_rate(), "main")
    for p in pair.starmap([(p["donor"], p["recipient"], "full") for p in CFG["pairs"]]):
        _charge(p["seconds"], p["gpu"], f"pair-{p['donor']}-{p['recipient']}")
        _save(f"pair-{p['donor']}-{p['recipient']}.json", p)
        print(f"{p['donor']} -> {p['recipient']}: done ({p['seconds']:.0f} s)")
    _card()
    print(f"K8 spent ${_spent():.2f}")


@app.local_entrypoint()
def card():
    """Grade the five pairs from the results folder and write results/cards/k8.json (numbers only)."""
    _card()


def _card() -> None:
    grades, rows = {}, {}
    noop_ok = True
    for t in CFG["pairs"]:
        name = f"{t['donor']}->{t['recipient']}"
        f = RESULTS / f"pair-{t['donor']}-{t['recipient']}.json"
        if not f.exists():
            continue
        p = json.loads(f.read_text())
        r = {k: v["pct"] for k, v in p["test"].items()}
        noop = p["test"]["noop"]["pct"] / 100.0
        noop_ok &= noop >= CFG["noop_min"]
        grades[name] = K.grade_pair(r, t, CFG["bands"])
        rows[name] = {"target": {"rotated": t["rotated"], "self_swap": t["self_swap"]}, "test": p["test"],
                      "test_all_ungraded": p["test_all"], "best": p["best"], "best_mknn": p["best_mknn"],
                      "depth_best": p["depth_best"], "depth_mknn": p["depth_mknn"], "scale": p["scale"],
                      "counts": {k: p[k] for k in ("both", "kept", "train", "val_facts", "test_all_facts", "test_facts",
                                                   "val_swaps", "test_swaps", "all_swaps")}}
    verdict = K.grade_all(grades, n_pairs=CFG["decision"]["n_pairs"], min_match=CFG["decision"]["min_match"])
    if not noop_ok:
        verdict = {"outcome": "invalid", "counts": verdict["counts"]}
    verdict["reading"] = CFG["decision"]["meaning"].get(verdict["outcome"], "incomplete: a pair is missing")
    fetch_s = json.loads((RESULTS / "fetch.json").read_text()) if (RESULTS / "fetch.json").exists() else {}
    out = {"check": CFG["check"], "name": CFG["name"], "claim": CFG["claim"], "source": CFG["source"],
           "models": CFG["models"], "data": {"url": CFG["data"]["url"], "bytes": fetch_s.get("bytes"),
                                             "sha256": fetch_s.get("sha256"), "facts": fetch_s.get("facts"),
                                             "facts_sha256": fetch_s.get("facts_sha256"),
                                             "relations_kept": sorted(fetch_s.get("kept", {}))},
           "bands": CFG["bands"], "pairs": rows, "grades": grades, "verdict": verdict,
           "spend_usd": round(_spent(), 4), "config_sha256": hashlib.sha256((HERE / "config.yaml").read_bytes()).hexdigest(),
           "code_sha256": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("k8.py", "app.py")}}
    card_path = HERE.parent.parent / "results" / "cards" / "k8.json"
    card_path.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"verdict": verdict, "grades": {k: v["grade"] for k, v in grades.items()}}, indent=1))
