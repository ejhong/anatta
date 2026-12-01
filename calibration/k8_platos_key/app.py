"""Calibration K8 on Modal: does the lab's own code reproduce Plato's Key (Cheng, Liu, Yau and Ré, Hazy Research, 25 Nov
2026) on five pairs of Qwen2.5 base models? README.md has the claim, the sources, the protocol, the three mends and the
differences from the post; config.yaml every setting, the targets and the bands; k8.py the pure parts. Claude (Opus
5.5), 1 Dec 2026.

Stages (Modal functions, app anatta-calib-k8), as of mend 3:
  fetch    CPU, network: CounterFact (rome.baulab.info) and PopQA (Hugging Face, at a pinned revision), the two approved
           files, each in its own folder on the anatta-runs volume, each size checked and each sha256 taken; the pooled
           fact set built (k8.build_facts, then k8.build_popqa_facts) and stored beside them. Returns counts only.
  extract  GPU, one model: every fact's prompt run greedily (recall: does the continuation start with an accepted form
           of the true answer?) while hooks on the grid's blocks take the hidden state at the subject's last token
           during the prompt's pass; the keys of recalled facts are stored on the volume (bfloat16). The models come
           read-only from K1's volume (anatta-calib-prh-k1), at K1's pinned commits, offline.
  floor    GPU, one unchanged model, no map: the self-swap, a key that carries nothing and the no-op at each grid
           layer, on training-split swaps among the model's recalled facts that mend 2 keeps, at every subject length;
           each swap is marked by its facts' source and by whether both subjects are short (the cells the rule reads).
  count    CPU, no model run: per model the facts the floor uses; per pair and per design, the facts and swaps each
           stage would use.
  pair     GPU, one donor -> recipient pair, on the recipient, under the chosen design (config design.chosen): the
           facts both models recall that the design and mend 2 keep, split by subject; for each (donor layer, recipient
           layer) in the grid, the map fit on train keys and scored on validation swaps, with mutual k-NN beside it; at
           the best pair of layers, the graded test swaps under the rotated donor key, the recipient's own key for the
           donor subject (self-swap), a random rotation, a rotation fit on shuffled pairs, and a no-op (the recipient's
           own key written back: the validity check); beside them, ungraded: the rotation at the layers mutual k-NN
           picks, a map fit on half the training facts, the graded reads by source, and the same five reads under the
           other length rule; since the cold read of 1 Dec, also a map fit on the other source's training facts (for
           PopQA, both sources: more facts) read on the same graded swaps, the hits by relation, how far each fitted R
           is from semi-orthogonal, and the sha256 of the facts and keys files it read.
Then, on the laptop: the design rule (k8.choose_design, from the counts and the floors), the grade (k8.grade_pair,
k8.grade_all) and the card (results/cards/k8.json; numbers only). The first floors (before mend 2), their breakdown and
mend 2's counts ran from this file as it stood in commit d45b105; their results are kept (floor-*.json,
floor-detail-*.json, counts.json).

Spend: each call returns its own seconds and GPU; the laptop charges (seconds + 90 s of start-up) at anatta.spend's rate
for that GPU (an L40S, or an H100 when no L40S is free) with 4 cores and 32 GiB (or the CPU rate), adds it to the day
file (tool k8) and to the run's spend.json, and checks before each launch that the run's spend so far plus the launch's
worst case (its timeout, at the dearer GPU) stays under config cost.cap_usd and the day's cap. Modal's usage page is the
authority.

Usage, from the repo root, with the Modal CLI's venv (anatta is not installed there):
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::fetch_data
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::floors3
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::counts
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::decide
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::fit_timing
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::smoke_pair
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::main
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::card
Results (outside git): /Users/eugene/prj/align/calib-results/k8/.
"""

from __future__ import annotations

import hashlib
import json
import math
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
TAG = CFG["facts"]["tag"]
ENV = {"HF_HOME": f"{MV}/hf", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": "/root"}

image = (modal.Image.debian_slim(python_version="3.12").uv_pip_install(*[f"{n}=={v}" for n, v in PINS.items()])
         .env(ENV).add_local_file(str(HERE / "k8.py"), "/root/k8.py")
         .add_local_file(str(HERE / "config.yaml"), "/root/config.yaml"))
app = modal.App("anatta-calib-k8", image=image)
models_vol = modal.Volume.from_name("anatta-calib-prh-k1")
runs_vol = modal.Volume.from_name("anatta-runs")
TIMEOUT = CFG["cost"]["timeout_s"]
CELLS = ("pooled/all", "pooled/short", "popqa/all", "popqa/short")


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


def _forms(f: dict) -> list[str]:
    return f.get("answers") or [f["answer"]]


def _source(f: dict) -> str:
    return f.get("source", "counterfact")


def _match(text: str, f: dict) -> bool:
    """Mend 3's match: any accepted form of the fact's answer (k8.matches_any)."""
    return K.matches_any(text, _forms(f), min_len=CFG["facts"]["min_alias"])


def _kept(facts: list[dict], ids) -> list[int]:
    """Mend 2, first rule (config facts.drop_answer_in_subject): no fact with an accepted form of its answer inside its
    subject, in any fit, validation or test."""
    if not CFG["facts"]["drop_answer_in_subject"]:
        return list(ids)
    return [i for i in ids if not K.answer_in_subject(facts[i])]


def _short(facts: list[dict], ids, toks) -> list[int]:
    """Mend 2, second rule: the facts whose subject takes at most facts.max_subject_tokens in every tokenizer given."""
    m = CFG["facts"]["max_subject_tokens"]
    counts = [_counter(t) for t in toks]
    return [i for i in ids if all(K.subject_tokens(facts[i], c) <= m for c in counts)]


def _select(facts: list[dict], ids_d, ids_r, tok_r, tok_d, design: dict, eval_split: str = "test",
            n_val: int | None = None, n_test: int | None = None) -> dict:
    """One pair's facts and swaps under a design (mend 3: {source: popqa or pooled, lengths: all or short}): the facts
    both models recall, from the design's source, less those with the answer inside the subject (mend 2), split by
    subject. The map is fit on training facts of every length (at most n_train_max) and the layers are chosen on
    validation swaps of every length; the graded test swaps follow the design's length rule, and the swaps under the
    other length rule are read beside them, ungraded."""
    fc = CFG["facts"]
    both = sorted(set(ids_d) & set(ids_r))
    pool = [i for i in both if design["source"] == "pooled" or _source(facts[i]) == design["source"]]
    kept = _kept(facts, pool)
    split = {i: K.split_of(facts[i]["subject"], fc["split"]) for i in kept}
    train = [i for i in kept if split[i] == "train"]
    if len(train) > fc["n_train_max"]:
        train = sorted(random.Random(fc["seed"]).sample(train, fc["n_train_max"]))
    val = [i for i in kept if split[i] == "val"]
    test_all = [i for i in kept if split[i] == eval_split]
    test_short = _short(facts, test_all, [tok_r, tok_d])
    graded, other = (test_short, test_all) if design["lengths"] == "short" else (test_all, test_short)
    n_t = n_test or fc["n_test_swaps_max"]
    return {"both": both, "pool": pool, "kept": kept, "train": train, "val": val, "test_all": test_all,
            "test_short": test_short, "test": graded,
            "val_swaps": K.make_swaps(facts, val, seed=fc["seed"], n_max=n_val or fc["n_val_swaps"]),
            "test_swaps": K.make_swaps(facts, graded, seed=fc["seed"] + 100, n_max=n_t),
            "other_swaps": K.make_swaps(facts, other, seed=fc["seed"] + 400, n_max=n_t)}


def _versions() -> dict:
    import importlib.metadata as md

    return {n: md.version(n) for n in PINS}


def _facts() -> list[dict]:
    return json.loads(Path(f"{OUT}/data/{CFG['facts']['file']}").read_text())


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
    ctx['idx'], the unpadded indices) before the model runs, for the hooks to read. New tokens: the longest accepted
    form in the batch plus generation.max_new_tokens_extra, at most generation.max_new_tokens_cap."""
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
    check for an accepted form of the donor fact's answer (expect_donor) or of the recipient fact's own (the no-op)."""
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
            want = [facts[d if expect_donor else r] for r, d in chunk]
            texts = _generate(model, tok, [facts[r]["prompt"] for r, _ in chunk],
                              [a for w in want for a in _forms(w)], ctx)
            hits += [_match(t, w) for t, w in zip(texts, want)]
    finally:
        handle.remove()
    return hits


def _pct(hits: list[bool]) -> dict:
    k, n = sum(hits), len(hits)
    lo, hi = K.wilson(k, n)
    return {"pct": 100.0 * k / n if n else float("nan"), "k": k, "n": n, "ci": [100 * lo, 100 * hi]}


def _cells(hits: list[bool], marks: list[tuple[str, bool]]) -> dict:
    """A read split into the design rule's cells: pooled (every swap) or PopQA's alone, at every length or with both
    subjects short."""
    pick = {"pooled/all": lambda s, sh: True, "pooled/short": lambda s, sh: sh,
            "popqa/all": lambda s, sh: s == "popqa", "popqa/short": lambda s, sh: s == "popqa" and sh}
    return {c: _pct([h for h, (s, sh) in zip(hits, marks) if pick[c](s, sh)]) for c in CELLS}


@app.function(volumes={RV: runs_vol}, cpu=2.0, memory=4096, timeout=TIMEOUT["fetch"])
def fetch() -> dict:
    """Both approved files, each into its own folder, size checked, sha256 taken; then the pooled fact set: CounterFact's
    facts as built before (ids and prompts unchanged), then PopQA's (mend 3). Counts only come back."""
    import csv
    import io
    import urllib.request

    t0 = time.time()
    d = Path(f"{OUT}/data")
    fc = CFG["facts"]

    def get(url: str, path: Path, size: int) -> bytes:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(url, headers={"User-Agent": "research-calibration"})
            with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as w:
                w.write(r.read())
        raw = path.read_bytes()
        if len(raw) != size:
            raise RuntimeError(f"{path.name}: size {len(raw)} is not the approved {size}")
        return raw

    raw_cf = get(CFG["data"]["url"], d / "counterfact.json", CFG["data"]["bytes"])
    records = json.loads(raw_cf)
    cf = K.build_facts(records, min_answers=fc["min_answers"], max_per_answer=fc["max_per_answer"],
                       max_per_relation=fc["max_per_relation"], seed=fc["seed"], lead=fc["lead"])
    old = d / "facts.json"
    cf_unchanged = old.exists() and hashlib.sha256(json.dumps(cf).encode()).hexdigest() == \
        hashlib.sha256(old.read_bytes()).hexdigest()
    pq_cfg = fc["popqa"]
    raw_pq = get(pq_cfg["url"], d / "popqa" / "test.tsv", pq_cfg["bytes"])
    reader = csv.reader(io.StringIO(raw_pq.decode("utf-8")), delimiter="\t")
    header = next(reader)
    missing = {"subj", "prop", "obj", "obj_id", "possible_answers"} - set(header)
    if missing:
        raise RuntimeError(f"PopQA: columns missing from the header: {sorted(missing)}")
    rows, malformed = [], 0
    for row in reader:
        if len(row) != len(header):
            malformed += 1
            continue
        rows.append(dict(zip(header, row)))
    if len(rows) != pq_cfg["rows"]:
        raise RuntimeError(f"PopQA: {len(rows)} rows read ({malformed} malformed), not {pq_cfg['rows']}")
    forms_parsed = 0
    for r in rows:
        try:
            forms_parsed += isinstance(json.loads(r.get("possible_answers") or ""), list)
        except ValueError:
            pass
    pq = K.build_popqa_facts(rows, templates=pq_cfg["templates"], min_answers=fc["min_answers"],
                             max_per_answer=fc["max_per_answer"], max_per_relation=pq_cfg["max_per_relation"],
                             seed=fc["seed"], lead=fc["lead"], min_alias=fc["min_alias"])
    facts = [{**f, "answers": [f["answer"]], "answer_id": f["answer"], "source": "counterfact"} for f in cf]
    for f in pq:
        facts.append({**f, "id": len(facts)})
    (d / fc["file"]).write_text(json.dumps(facts))
    runs_vol.commit()
    per_rel = {}
    for x in facts:
        p = per_rel.setdefault(x["relation"], {"source": x["source"], "facts": 0, "answers": {}})
        p["facts"] += 1
        p["answers"][x["answer_id"]] = p["answers"].get(x["answer_id"], 0) + 1
    kept = {r: {"source": v["source"], "facts": v["facts"], "answers": len(v["answers"]),
                "top_share": round(max(v["answers"].values()) / v["facts"], 4)} for r, v in sorted(per_rel.items())}
    rows_by_prop = {}
    for r in rows:
        rows_by_prop[r.get("prop", "")] = rows_by_prop.get(r.get("prop", ""), 0) + 1
    return {"counterfact": {"sha256": hashlib.sha256(raw_cf).hexdigest(), "bytes": len(raw_cf), "facts": len(cf),
                            "unchanged_since_mend_1": cf_unchanged},
            "popqa": {"sha256": hashlib.sha256(raw_pq).hexdigest(), "bytes": len(raw_pq), "header": header,
                      "rows": len(rows), "malformed": malformed, "forms_parsed": forms_parsed,
                      "rows_by_relation": dict(sorted(rows_by_prop.items())), "facts": len(pq),
                      "templates_without_rows": sorted(set(pq_cfg["templates"]) - set(rows_by_prop))},
            "facts": len(facts), "kept": kept, "file": fc["file"],
            "facts_sha256": hashlib.sha256((d / fc["file"]).read_bytes()).hexdigest(), "seconds": time.time() - t0}


@app.function(volumes={MV: models_vol.read_only(), RV: runs_vol}, cpu=2.0, memory=4096, timeout=TIMEOUT["fetch"])
def count() -> dict:
    """Mend 3's counts, with no model run and no swap: the facts with the answer inside the subject, by relation; the
    subjects' lengths in tokens, by source; per model, the training facts the floor uses; per pair and per design in the
    rule's order, the facts and swaps each stage would use. Counts only."""
    import torch

    t0 = time.time()
    runs_vol.reload()
    fc = CFG["facts"]
    facts = _facts()
    models = _models()
    ids = {m: torch.load(f"{OUT}/{TAG}/keys/{m}.pt", mmap=True)["ids"] for m in models}
    toks = {m: _tokenizer(m) for m in models}
    inside: dict[str, list[int]] = {}
    for f in facts:
        c = inside.setdefault(f["relation"], [0, 0])
        c[0] += int(K.answer_in_subject(f))
        c[1] += 1
    lengths = {}
    for m in models:
        n = _counter(toks[m])
        h: dict[str, dict[str, int]] = {}
        for f in facts:
            k = K.subject_tokens(f, n)
            key = str(k) if k < 6 else "6+"
            h.setdefault(_source(f), {})
            h[_source(f)][key] = h[_source(f)].get(key, 0) + 1
        lengths[m] = {s: dict(sorted(v.items())) for s, v in sorted(h.items())}
    floors = {}
    for m in models:
        train = [i for i in sorted(ids[m]) if K.split_of(facts[i]["subject"], fc["split"]) == "train"]
        kept = _kept(facts, train)
        floors[m] = {"recalled": len(ids[m]), "train_recalled": len(train), "train_kept": len(kept),
                     "train_kept_popqa": sum(_source(facts[i]) == "popqa" for i in kept),
                     "train_kept_short": len(_short(facts, kept, [toks[m]]))}
    designs = {}
    for d in CFG["design"]["rule"]["order"]:
        key = K.design_key(d)
        designs[key] = {}
        for t in CFG["pairs"]:
            sel = _select(facts, ids[t["donor"]], ids[t["recipient"]], toks[t["recipient"]], toks[t["donor"]], d)
            designs[key][f"{t['donor']}->{t['recipient']}"] = {k: len(v) for k, v in sel.items()}
    return {"facts": len(facts), "answer_in_subject_by_relation": dict(sorted(inside.items())),
            "answer_in_subject": sum(v[0] for v in inside.values()), "subject_tokens": lengths, "floors": floors,
            "designs": designs, "seconds": time.time() - t0}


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
    recalled, by_rel, by_src = [], {}, {}
    b = CFG["generation"]["batch"]
    for s in range(0, len(usable), b):
        batch = usable[s:s + b]
        ctx["idx"] = [idx[f["id"]][0] for f in batch]
        texts = _generate(model, tok, [f["prompt"] for f in batch], [a for f in batch for a in _forms(f)], ctx)
        for j, (f, text) in enumerate(zip(batch, texts)):
            ok = _match(text, f)
            for table, key in ((by_rel, f["relation"]), (by_src, _source(f))):
                r = table.setdefault(key, [0, 0])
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
            "recalled": len(recalled), "recall_by_source": by_src, "recall_by_relation": by_rel,
            "participation_ratio": pr, "versions": _versions(), "gpu": torch.cuda.get_device_name(0),
            "seconds": time.time() - t0}


@app.function(gpu=CFG["cost"]["gpu"], cpu=4.0, memory=32768, volumes={MV: models_vol.read_only(), RV: runs_vol},
              timeout=TIMEOUT["floor"])
def floor(model_key: str, tag: str, n_swaps: int) -> dict:
    """Floors on one unchanged model, before any map is fit and with no donor model: on swaps among the model's own
    recalled training-split facts that mend 2 keeps, at every subject length, at each grid layer, the self-swap (its
    own key for the donor subject: the ceiling the post's retention divides by), a key that carries nothing (its own
    keys turned by a random rotation about their mean, scale 1: the chance rate the controls must stay under) and the
    no-op (its own key written back: the hook's validity). Each read is also split into the design rule's cells (by
    source, and by whether both subjects are short). The validation and test splits are not touched."""
    import torch

    t0 = time.time()
    runs_vol.reload()
    fc = CFG["facts"]
    facts = _facts()
    k = torch.load(f"{OUT}/{tag}/keys/{model_key}.pt")
    model, tok = _load(model_key)
    row = {i: n for n, i in enumerate(k["ids"])}
    train_all = [i for i in sorted(row) if K.split_of(facts[i]["subject"], fc["split"]) == "train"]
    train = _kept(facts, train_all)
    swaps = K.make_swaps(facts, train, seed=fc["seed"] + 200, n_max=n_swaps)
    idx = {i: _subject_index(tok, facts[i])[0] for i in {r for r, _ in swaps}}
    donors, recips = [d for _, d in swaps], [r for r, _ in swaps]
    n_tok, m = _counter(tok), fc["max_subject_tokens"]
    short = {i: K.subject_tokens(facts[i], n_tok) <= m for i in set(donors) | set(recips)}
    marks = [(_source(facts[r]), short[r] and short[d]) for r, d in swaps]
    dim = model.config.hidden_size
    eye = {"mu_a": torch.zeros(dim), "mu_b": torch.zeros(dim), "R": torch.eye(dim), "s": 1.0}
    rot = K.random_map(eye, CFG["control_seed"])["R"].to("cuda")
    by_cell = {c: sum(1 for s, sh in marks if (c.startswith("pooled") or s == "popqa") and (c.endswith("all") or sh))
               for c in CELLS}
    layers = []
    for layer in k["grid"]:
        def own(ids):
            return k["keys"][layer][[row[i] for i in ids]].to("cuda", torch.float32)
        mu = own(train).mean(0)
        nothing = {"mu_a": mu, "mu_b": mu, "R": rot, "s": 1.0}
        xd = own(donors)
        hits = {"self_swap": _swap_hits(model, tok, facts, swaps, layer, xd, idx),
                "random": _swap_hits(model, tok, facts, swaps, layer, K.apply_map(nothing, xd), idx),
                "noop": _swap_hits(model, tok, facts, swaps, layer, own(recips), idx, expect_donor=False)}
        layers.append({"layer": layer, "depth": layer / k["n_layers"], **{n: _pct(h) for n, h in hits.items()},
                       "cells": {n: _cells(h, marks) for n, h in hits.items()}})
    return {"model": model_key, "n_layers": k["n_layers"], "recalled": len(row), "train_recalled": len(train_all),
            "train_kept": len(train), "swaps": len(swaps), "swaps_by_cell": by_cell, "layers": layers,
            "versions": _versions(), "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


@app.function(gpu=CFG["cost"]["gpu"], cpu=4.0, memory=32768, volumes={MV: models_vol.read_only(), RV: runs_vol},
              timeout=TIMEOUT["pair"])
def pair(donor: str, recipient: str, tag: str, grid_a: list[int] | None = None, grid_b: list[int] | None = None,
         n_val: int | None = None, n_test: int | None = None, eval_split: str = "test",
         design: dict | None = None) -> dict:
    import torch

    t0 = time.time()
    design = design or CFG["design"]["chosen"]
    if not design:
        raise RuntimeError("no design chosen (mend 3): run counts, floors3 and decide first")
    runs_vol.reload()
    fc = CFG["facts"]
    facts = _facts()
    kd = torch.load(f"{OUT}/{tag}/keys/{donor}.pt")
    kr = torch.load(f"{OUT}/{tag}/keys/{recipient}.pt")
    model, tok = _load(recipient)
    row_d = {i: n for n, i in enumerate(kd["ids"])}
    row_r = {i: n for n, i in enumerate(kr["ids"])}
    sel = _select(facts, row_d, row_r, tok, _tokenizer(donor), design, eval_split, n_val, n_test)
    train, val = sel["train"], sel["val"]
    val_swaps, test_swaps, other_swaps = sel["val_swaps"], sel["test_swaps"], sel["other_swaps"]
    if len(train) < 2 or not val_swaps or not test_swaps:
        raise RuntimeError(f"too few facts: train {len(train)}, val swaps {len(val_swaps)}, test swaps {len(test_swaps)}")
    ga, gb = grid_a or kd["grid"], grid_b or kr["grid"]
    idx_r = {i: _subject_index(tok, facts[i])[0] for i in {r for r, _ in val_swaps + test_swaps + other_swaps}}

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
    best_mk = max(table, key=lambda r: (-math.inf if math.isnan(r["mknn"]) else r["mknn"], -r["la"], -r["lb"]))
    la, lb = best["la"], best["lb"]
    xa, xb = keys(kd, row_d, train, la), keys(kr, row_r, train, lb)
    m = K.fit_map(xa, xb)
    seed = CFG["control_seed"]

    def five(swaps):
        zd = keys(kd, row_d, [d for _, d in swaps], la)
        return {"rotated": run(swaps, lb, K.apply_map(m, zd)),
                "self_swap": run(swaps, lb, keys(kr, row_r, [d for _, d in swaps], lb)),
                "random": run(swaps, lb, K.apply_map(K.random_map(m, seed), zd)),
                "shuffled": run(swaps, lb, K.apply_map(K.shuffled_map(xa, xb, seed), zd)),
                "noop": run(swaps, lb, keys(kr, row_r, [r for r, _ in swaps], lb), expect_donor=False)}

    hits = five(test_swaps)
    res = {n: pct(h) for n, h in hits.items()}
    src = [_source(facts[r]) for r, _ in test_swaps]
    by_source = {s: {n: pct([h for h, x in zip(hits[n], src) if x == s]) for n in hits} for s in sorted(set(src))}
    rel = [facts[r]["relation"] for r, _ in test_swaps]
    by_relation = {x: {n: pct([h for h, y in zip(hits[n], rel) if y == x]) for n in ("rotated", "self_swap")}
                   for x in sorted(set(rel))}
    # ungraded, beside the grade: the layers mutual k-NN picks; a map fit on a seeded half of the training facts; the
    # same five reads under the other length rule
    donors = [d for _, d in test_swaps]
    zd = keys(kd, row_d, donors, la)
    mm = K.fit_map(keys(kd, row_d, train, best_mk["la"]), keys(kr, row_r, train, best_mk["lb"]))
    res["mknn_layers_rotated"] = pct(run(test_swaps, best_mk["lb"],
                                         K.apply_map(mm, keys(kd, row_d, donors, best_mk["la"]))))
    half = torch.tensor(sorted(random.Random(fc["seed"] + 500).sample(range(len(train)), len(train) // 2)),
                        device=xa.device)
    res["half_train_rotated"] = pct(run(test_swaps, lb, K.apply_map(K.fit_map(xa[half], xb[half]), zd)))
    # after the cold read (1 Dec): the same layers, the map fit on the other source's training facts (for PopQA, both
    # sources, so more facts; for both sources, PopQA's alone), read on the same graded swaps; ungraded
    alt_source = "pooled" if design["source"] == "popqa" else "popqa"
    alt_kept = _kept(facts, [i for i in sel["both"] if alt_source == "pooled" or _source(facts[i]) == alt_source])
    alt_train = [i for i in alt_kept if K.split_of(facts[i]["subject"], fc["split"]) == "train"]
    if len(alt_train) > fc["n_train_max"]:
        alt_train = sorted(random.Random(fc["seed"]).sample(alt_train, fc["n_train_max"]))
    m_alt = K.fit_map(keys(kd, row_d, alt_train, la), keys(kr, row_r, alt_train, lb))
    alt_hits = run(test_swaps, lb, K.apply_map(m_alt, zd))
    res["alt_fit_rotated"] = pct(alt_hits)
    alt_only = sum(a and not r for a, r in zip(alt_hits, hits["rotated"]))
    rot_only = sum(r and not a for a, r in zip(alt_hits, hits["rotated"]))
    res_other = {n: pct(h) for n, h in five(other_swaps).items()} if other_swaps else {}
    inputs = {"facts_sha256": hashlib.sha256(Path(f"{OUT}/data/{CFG['facts']['file']}").read_bytes()).hexdigest(),
              "keys_sha256": {k: hashlib.sha256(Path(f"{OUT}/{tag}/keys/{k}.pt").read_bytes()).hexdigest()
                              for k in sorted({donor, recipient})},
              "revs": {donor: kd["rev"], recipient: kr["rev"]}}
    return {"donor": donor, "recipient": recipient, "tag": tag, "design": design, "inputs": inputs,
            "alt_fit": {"source": alt_source, "train": len(alt_train), "scale": m_alt["s"],
                        "orth_error": K.orth_error(m_alt["R"]), "alt_only": alt_only, "rotated_only": rot_only,
                        "mcnemar_p": K.mcnemar_p(alt_only, rot_only)},
            "orth_error": K.orth_error(m["R"]), "test_by_relation": by_relation,
            "both": len(sel["both"]), "pool": len(sel["pool"]), "kept": len(sel["kept"]), "train": len(train),
            "val_facts": len(val), "test_all_facts": len(sel["test_all"]), "test_short_facts": len(sel["test_short"]),
            "test_facts": len(sel["test"]), "val_swaps": len(val_swaps), "test_swaps": len(test_swaps),
            "other_swaps": len(other_swaps), "layers_a": kd["n_layers"], "layers_b": kr["n_layers"], "best": best,
            "best_mknn": best_mk, "depth_best": [la / kd["n_layers"], lb / kr["n_layers"]],
            "depth_mknn": [best_mk["la"] / kd["n_layers"], best_mk["lb"] / kr["n_layers"]],
            "scale": m["s"], "test": res, "test_by_source": by_source, "test_other": res_other, "table": table,
            "versions": _versions(), "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


@app.function(gpu=CFG["cost"]["gpu"], cpu=4.0, memory=32768, volumes={RV: runs_vol}, timeout=TIMEOUT["fetch"])
def fit_time(donor: str, recipient: str, tag: str, n: int, layer_pairs: list[list[int]], repeats: int = 3) -> dict:
    """How long one fit takes at full size (after the cold read of 1 Dec): the real keys of n facts both models recall
    (the first n by id; any split, as only time and accuracy are read), at the given (donor, recipient) layers, each fit
    timed `repeats` times after a warm-up, with how far each R is from semi-orthogonal. No swap, no model run."""
    import torch

    t0 = time.time()
    runs_vol.reload()
    kd = torch.load(f"{OUT}/{tag}/keys/{donor}.pt", mmap=True)
    kr = torch.load(f"{OUT}/{tag}/keys/{recipient}.pt", mmap=True)
    row_d = {i: j for j, i in enumerate(kd["ids"])}
    row_r = {i: j for j, i in enumerate(kr["ids"])}
    common = sorted(set(row_d) & set(row_r))[:n]
    out = []
    for la, lb in layer_pairs:
        xa = kd["keys"][la][[row_d[i] for i in common]].to("cuda", torch.float32)
        xb = kr["keys"][lb][[row_r[i] for i in common]].to("cuda", torch.float32)
        K.fit_map(xa, xb)
        torch.cuda.synchronize()
        times, errs = [], []
        for _ in range(repeats):
            t = time.time()
            m = K.fit_map(xa, xb)
            torch.cuda.synchronize()
            times.append(time.time() - t)
            errs.append(K.orth_error(m["R"]))
        out.append({"la": la, "lb": lb, "shape": list(m["R"].shape), "seconds": times, "orth_error": errs})
    return {"donor": donor, "recipient": recipient, "n": len(common), "fits": out, "versions": _versions(),
            "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


# ------------------------------------------------------------------------------------------------ on the laptop


GPUS = CFG["cost"]["gpu"] if isinstance(CFG["cost"]["gpu"], list) else [CFG["cost"]["gpu"]]


def _rate(gpu: str | None) -> float:
    """Dollars an hour for one call: a GPU named as in anatta.spend's table with 4 cores and 32 GiB, or (None) the
    CPU stages' 2 cores and 4 GiB."""
    from anatta import spend

    c = CFG["cost"]
    if gpu:
        return spend.rate_per_hour(gpu, cores=c["cores"], mem_gib=c["mem_gib"])["total"]
    return 2 * spend.CPU_USD_PER_CORE_HOUR + 4 * spend.MEM_USD_PER_GIB_HOUR


def _worst_rate() -> float:
    return max(_rate(g) for g in GPUS)


def _worst(calls: int, timeout_s: float) -> float:
    """A launch's worst case: every call runs to its timeout, plus the 90 s of start-up _charge adds, at the dearer
    GPU (since the cold read of 1 Dec the start-up is included)."""
    return calls * (timeout_s + 90.0) / 3600.0 * _worst_rate()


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
    """Write a result file; never over an existing one (since 1 Dec: moving or archiving results is a deliberate step
    that waits for Eugene, so a rerun that would overwrite stops here instead)."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / name
    if f.exists():
        raise SystemExit(f"{f} exists: results are never overwritten here; archiving one is a step for Eugene")
    f.write_text(json.dumps(obj, indent=1, default=str))


def _stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def _models() -> list[str]:
    return sorted({p["donor"] for p in CFG["pairs"]} | {p["recipient"] for p in CFG["pairs"]})


@app.local_entrypoint()
def fetch_data():
    """Mend 3's fetch (fetch3.json beside the first fetch's fetch.json)."""
    _check(TIMEOUT["fetch"] / 3600 * _rate(None), "fetch")
    s = fetch.remote()
    usd = _charge(s["seconds"], None, "fetch3")
    _save("fetch3.json", s)
    print(json.dumps({k: v for k, v in s.items() if k != "kept"}, indent=1))
    print("kept, by relation:", {r: f"{v['facts']} facts, {v['answers']} answers, top {v['top_share']}"
                                 for r, v in s["kept"].items()})
    print(f"fetch: ${usd:.3f}; K8 so far ${_spent():.2f}")


@app.local_entrypoint()
def floors3():
    """Mend 3's floors, on each unchanged model alone: recall and keys over the pooled fact set (extract, tag
    facts.tag), then the self-swap, a key that carries nothing and the no-op at each grid layer, split into the design
    rule's cells (floor). Saved as extract3-*.json and floor3-*.json beside the first floors. Never graded."""
    models = _models()
    _check(_worst(len(models), TIMEOUT["extract"]) + _worst(len(models), TIMEOUT["floor"]), "floors3")
    for e in extract.starmap([(m, TAG) for m in models]):
        _charge(e["seconds"], e["gpu"], f"extract3-{e['model']}")
        _save(f"extract3-{e['model']}.json", e)
        src = {s: f"{a}/{n}" for s, (a, n) in sorted(e["recall_by_source"].items())}
        print(f"{e['model']}: recalled {e['recalled']} of {e['usable']} usable ({e['boundary_dropped']} dropped at the "
              f"subject boundary; {e['seconds']:.0f} s); by source {src}")
    for f in floor.starmap([(m, TAG, CFG["floor"]["n_swaps"]) for m in models]):
        _charge(f["seconds"], f["gpu"], f"floor3-{f['model']}")
        _save(f"floor3-{f['model']}.json", f)
        print(f"{f['model']} floor, mend 3 ({f['swaps']} swaps among {f['train_kept']} kept of {f['train_recalled']} "
              f"recalled training facts; by cell {f['swaps_by_cell']}; {f['seconds']:.0f} s)")
        print("  layer depth  self-swap: " + " ".join(f"{c:>12}" for c in CELLS) + "  random  no-op")
        for x in f["layers"]:
            cells = " ".join(f"{x['cells']['self_swap'][c]['pct']:12.1f}" for c in CELLS)
            print(f"  {x['layer']:5d} {x['depth']:.2f}             {cells}  {x['random']['pct']:6.1f} "
                  f"{x['noop']['pct']:6.1f}")
    print(f"K8 so far ${_spent():.2f}")


@app.local_entrypoint()
def counts():
    """Mend 3's counts (CPU; no model run, no swap), saved as counts3.json beside mend 2's counts.json."""
    _check(TIMEOUT["fetch"] / 3600 * _rate(None), "counts")
    c = count.remote()
    _charge(c["seconds"], None, "counts3")
    _save("counts3.json", c)
    print(json.dumps({k: v for k, v in c.items() if k not in ("answer_in_subject_by_relation", "designs")}, indent=1))
    print("answer inside the subject, by relation:",
          {r: f"{a}/{n}" for r, (a, n) in c["answer_in_subject_by_relation"].items() if a})
    for key, pairs in c["designs"].items():
        print(f"  {key}: graded test swaps " + ", ".join(f"{p} {v['test_swaps']}" for p, v in pairs.items()))
    print(f"K8 so far ${_spent():.2f}")


@app.local_entrypoint()
def fit_timing():
    """Time a full-size fit for the widest pair before the graded run (after the cold read of 1 Dec): 14B and 7B both
    ways, at the most training facts any pair uses (config cost.fit_timing_n), three layer pairs each. Saved as
    fit-timing.json."""
    _check(_worst(2, TIMEOUT["fetch"]), "fit_timing")
    n = CFG["cost"]["fit_timing_n"]
    for d, r, lp in (("qwen14b", "qwen7b", [[15, 9], [3, 3], [33, 19]]), ("qwen7b", "qwen14b", [[9, 15], [3, 3], [19, 33]])):
        t = fit_time.remote(d, r, TAG, n, lp)
        _charge(t["seconds"], t["gpu"], f"fit-timing-{d}-{r}")
        _save(f"fit-timing-{d}-{r}.json", t)
        for f in t["fits"]:
            print(f"{d} -> {r} at {f['la']}->{f['lb']} {f['shape']}: {', '.join(f'{x:.2f}' for x in f['seconds'])} s; "
                  f"orth error {max(f['orth_error']):.2e} ({t['gpu']})")
    print(f"K8 so far ${_spent():.2f}")


def _ceilings() -> dict[str, dict[str, float]]:
    """Per design cell and model: the peak self-swap over the grid in floor3-<model>.json (a cell with no swap counts
    as 0)."""
    out: dict[str, dict[str, float]] = {c: {} for c in CELLS}
    for mdl in _models():
        f = json.loads((RESULTS / f"floor3-{mdl}.json").read_text())
        for c in CELLS:
            vals = [x["cells"]["self_swap"][c]["pct"] for x in f["layers"]]
            out[c][mdl] = max([v for v in vals if not math.isnan(v)], default=0.0)
    return out


@app.local_entrypoint()
def decide():
    """Mend 3's rule on the counts and the floors (no Modal call): the first design in config design.rule.order that
    gives every pair at least min_graded_swaps graded test swaps and every recipient a floor ceiling at or above its
    usable ceiling. Saved as decide3.json; the driver writes the result into config design.chosen before registering."""
    rule = CFG["design"]["rule"]
    c = json.loads((RESULTS / "counts3.json").read_text())
    swaps = {k: {p: v["test_swaps"] for p, v in pairs.items()} for k, pairs in c["designs"].items()}
    ceil = _ceilings()
    need = K.usable_ceilings(CFG["pairs"], CFG["bands"], rule["post_retention"])
    out = K.choose_design(rule["order"], swaps, ceil, need, rule["min_graded_swaps"])
    out.update({"swaps": swaps, "ceilings": ceil, "need": need, "min_graded_swaps": rule["min_graded_swaps"]})
    _save("decide3.json", out)
    print(json.dumps(out, indent=1))


@app.local_entrypoint()
def smoke_pair():
    """Read as nothing: the pair stage end to end on Qwen2.5-1.5B mapped to itself (a 2 x 2 grid; 64 validation swaps;
    the final reads on 128 training-split swaps, so that no test swap is seen), from mend 3's keys, under the chosen
    design (or pooled at every length while none is chosen)."""
    _check(_worst(1, TIMEOUT["pair"]), "smoke_pair")
    design = CFG["design"]["chosen"] or {"source": "pooled", "lengths": "all"}
    p = pair.remote("qwen1.5b", "qwen1.5b", TAG, [5, 9], [5, 9], 64, 128, "train", design)
    _charge(p["seconds"], p["gpu"], "smoke-pair3")
    _save(f"smoke-pair3-{_stamp()}.json", p)
    print(json.dumps({k: p[k] for k in ("design", "both", "kept", "train", "val_swaps", "test_swaps", "other_swaps",
                                        "best", "best_mknn", "scale", "test", "test_by_source", "test_other",
                                        "seconds")}, indent=1))
    print(f"K8 so far ${_spent():.2f}")


@app.local_entrypoint()
def main():
    """The graded run: the five pairs from mend 3's keys under the chosen design, then the card."""
    if not CFG["design"]["chosen"]:
        raise SystemExit("no design chosen (config design.chosen): run decide and register first")
    # since the second cold read (1 Dec): only the pairs with no saved result run, so that one failed pair can be run
    # again without measuring again a pair already saved and seen; any such rerun is recorded in the ledger
    todo = [(t["donor"], t["recipient"]) for t in CFG["pairs"]
            if not (RESULTS / f"pair-{t['donor']}-{t['recipient']}.json").exists()]
    if not todo:
        print("every pair has a saved result; nothing runs")
        _card()
        return
    if len(todo) < len(CFG["pairs"]):
        print(f"only the pairs with no saved result run: {todo}")
    _check(_worst(len(todo), TIMEOUT["pair"]), "main")
    t0 = time.time()
    # since the cold read of 1 Dec: each result is saved and charged as it arrives, and a failed or timed-out call is
    # saved as an error and charged at its timeout on the dearer GPU, so that one failure loses neither the others'
    # results nor their cost
    for (d, r), p in zip(todo, pair.starmap([(d, r, TAG) for d, r in todo], return_exceptions=True)):
        if isinstance(p, BaseException):
            # charged at the time from launch to its arrival (outputs arrive in order, so this can only overstate it),
            # at most its timeout, on the dearer GPU
            usd = _charge(min(time.time() - t0, TIMEOUT["pair"]), max(GPUS, key=_rate), f"pair-{d}-{r}-failed")
            _save(f"pair-{d}-{r}-error-{_stamp()}.json", {"donor": d, "recipient": r, "error": repr(p)[:2000]})
            print(f"{d} -> {r}: FAILED ({repr(p)[:300]}); charged ${usd:.2f}")
            continue
        _charge(p["seconds"], p["gpu"], f"pair-{d}-{r}")
        _save(f"pair-{d}-{r}.json", p)
        print(f"{d} -> {r}: done ({p['seconds']:.0f} s)")
    _card()
    print(f"K8 spent ${_spent():.2f}")


@app.local_entrypoint()
def card():
    """Grade the five pairs from the results folder and write results/cards/k8.json (numbers only)."""
    _card()


def _card() -> None:
    grades, rows = {}, {}
    noop_ok = True
    fetch_s = json.loads((RESULTS / "fetch3.json").read_text()) if (RESULTS / "fetch3.json").exists() else {}
    inputs_ok = True
    key_hashes: dict[str, set] = {}
    for t in CFG["pairs"]:
        name = f"{t['donor']}->{t['recipient']}"
        f = RESULTS / f"pair-{t['donor']}-{t['recipient']}.json"
        if not f.exists():
            continue
        p = json.loads(f.read_text())
        r = {k: v["pct"] for k, v in p["test"].items()}
        noop = p["test"]["noop"]["pct"] / 100.0
        noop_ok &= noop >= CFG["noop_min"]
        inputs_ok &= p.get("inputs", {}).get("facts_sha256") == fetch_s.get("facts_sha256")
        for mdl, h in p.get("inputs", {}).get("keys_sha256", {}).items():
            key_hashes.setdefault(mdl, set()).add(h)
        rd = CFG["design"]["reading"]
        alt = p["alt_fit"]
        alt_named = K.fit_size_named(p["test"]["alt_fit_rotated"]["pct"], p["test"]["rotated"]["pct"],
                                     alt["alt_only"], alt["rotated_only"], min_points=rd["alt_fit_min_points"],
                                     alpha=rd["alt_fit_alpha"])
        grades[name] = K.grade_pair(r, t, CFG["bands"])
        rows[name] = {"target": {"rotated": t["rotated"], "self_swap": t["self_swap"]}, "design": p["design"],
                      "test": p["test"], "test_by_source_ungraded": p["test_by_source"],
                      "test_other_ungraded": p["test_other"], "test_by_relation_ungraded": p["test_by_relation"],
                      "alt_fit_ungraded": {**p["alt_fit"], "rotated": p["test"]["alt_fit_rotated"],
                                           "fit_size_named": alt_named},
                      "orth_error": p["orth_error"], "inputs": p["inputs"], "best": p["best"], "best_mknn": p["best_mknn"],
                      "depth_best": p["depth_best"], "depth_mknn": p["depth_mknn"], "scale": p["scale"],
                      "counts": {k: p[k] for k in ("both", "pool", "kept", "train", "val_facts", "test_all_facts",
                                                   "test_short_facts", "test_facts", "val_swaps", "test_swaps",
                                                   "other_swaps")}}
    verdict = K.grade_all(grades, n_pairs=CFG["decision"]["n_pairs"], min_match=CFG["decision"]["min_match"])
    inputs_ok &= all(len(v) == 1 for v in key_hashes.values())
    why = None
    if not noop_ok:
        why = "the no-op check failed"
    if not inputs_ok:
        why = "a pair read a facts file other than the fetched one, or a model's keys file differed between pairs"
    if why:
        verdict = {"outcome": "invalid", "counts": verdict["counts"], "why": why}
    if why and why != "the no-op check failed":
        verdict["reading"] = f"invalid: {why}; the run is read as nothing and fixed"
    else:
        verdict["reading"] = CFG["decision"]["meaning"].get(verdict["outcome"], "incomplete: a pair is missing")
    out = {"check": CFG["check"], "name": CFG["name"], "claim": CFG["claim"], "source": CFG["source"],
           "models": CFG["models"],
           "data": {"counterfact": {"url": CFG["data"]["url"], **fetch_s.get("counterfact", {})},
                    "popqa": {"url": CFG["facts"]["popqa"]["url"],
                              **{k: v for k, v in fetch_s.get("popqa", {}).items() if k != "header"}},
                    "facts": fetch_s.get("facts"), "facts_sha256": fetch_s.get("facts_sha256"),
                    "relations_kept": sorted(fetch_s.get("kept", {}))},
           "design": CFG["design"], "bands": CFG["bands"], "pairs": rows, "grades": grades, "verdict": verdict,
           "spend_usd": round(_spent(), 4),
           "config_sha256": hashlib.sha256((HERE / "config.yaml").read_bytes()).hexdigest(),
           "code_sha256": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("k8.py", "app.py")}}
    card_path = HERE.parent.parent / "results" / "cards" / "k8.json"
    card_path.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"verdict": verdict, "grades": {k: v["grade"] for k, v in grades.items()}}, indent=1))
