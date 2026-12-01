"""K8-more on Modal: does K8's map carry people and works when its fit holds every fact both models recall in K8's
stored keys, not PopQA's alone? README.md has the question, the design and the rules; config.yaml every setting;
k8more.py the pure parts. K8 (calibration/k8_platos_key/) and K8-kinds (calibration/k8_kinds/), graded and frozen,
are read and wrapped, never edited: their pure modules (k8.py, kinds.py) and their config.yaml files go into the image
as they are, and the helpers below marked "copied" are K8's app.py's own, unchanged (tests/test_k8_more.py compares
them with K8's file). Claude (Opus 5.5), 1 Dec 2026.

Two stages (Modal app anatta-calib-k8-more), from K8's stored keys and facts on the anatta-runs volume, mounted
read-only:
  more_count  no GPU, before registration: for each of the five pairs, K8's selection (app._select, copied), K8-kinds'
              sets (kinds.build_sets) and the bigger fit's (k8more.build_more); both out-of-sample checks; the swap
              list's sha256 against K8-kinds' record; what the bigger fit adds, by kind and source, fold by fold; the
              models' widths at K8's layers. No swap is read.
  more_pair   one GPU call per pair, on the recipient, each pair on the GPU type K8 graded it on (config pairs.gpu):
              the same sets (a run stops on an out-of-sample fault, or before any read if the swaps are not
              K8-kinds'); for each fold, at K8's graded layers, the natural fit (k8.fit_map on the other folds'
              facts, as K8-kinds) and the bigger fit (k8.fit_map on those and the added facts), with a random rotation
              in each one's means and scale (k8.random_map); every swap read under each map, the recipient's own key
              for the donor subject (self-swap) and the no-op; the share of each donor key's energy in the span of
              each fit's keys.
Then, on the laptop: each record's agreement with K8-kinds' record swap by swap (a validity check from the Opus cold read
on), the reading and its wording by the rules (k8more.assess) and the card (results/cards/k8-more.json; numbers only).
While the status is not 'read', only the status and why are printed.

Spend: each call returns its seconds (and GPU); the laptop charges (seconds + 90 s of start-up) at anatta.spend's
rate for that GPU (or none) with 4 cores and 32 GiB, adds it to the day file (tool k8-more) and to the run's
spend.json. The pairs go in waves, each only as many as the cap less the spend so far allows at their worst cases (the
timeout plus 90 s on each pair's GPU), so config cost.cap_usd and the day's cap hold whatever happens. Modal's usage
page is the authority.

Usage, from the repo root, with the Modal CLI's venv (anatta is not installed there):
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::count
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::smoke
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::main
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::card
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::rerun --donor D --recipient R
(rerun: once, a pair whose call failed or whose record failed a validity check, after a ledger line.)
Results (outside git): <results_root>/calib/k8-more/.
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
if modal.is_local():
    K8DIR = HERE.parent / "k8_platos_key"
    KINDSDIR = HERE.parent / "k8_kinds"
    for _p in (K8DIR, KINDSDIR):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    K8_CONFIG = K8DIR / "config.yaml"
    KINDS_CONFIG = KINDSDIR / "config.yaml"
else:  # in the container, the image put K8's and K8-kinds' files beside this one
    K8DIR = KINDSDIR = HERE
    K8_CONFIG = HERE / "k8_config.yaml"
    KINDS_CONFIG = HERE / "kinds_config.yaml"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import k8 as K  # noqa: E402  K8's pure parts, frozen
import kinds as KK  # noqa: E402  K8-kinds' pure parts, frozen
import k8more as KM  # noqa: E402


def _load_cfg(path: Path) -> dict:  # copied
    import yaml

    return yaml.safe_load(path.read_text())


CFG = _load_cfg(K8_CONFIG)  # K8's settings: the helpers copied from K8's app.py read them, unchanged
KINDS_CFG = _load_cfg(KINDS_CONFIG)  # K8-kinds' settings: its folds, swap seed and kinds
KC = _load_cfg(HERE / "config.yaml")  # this check's
KINDS = KINDS_CFG["kinds"]  # config kinds: from_kinds_config
CF_KINDS = KC["cf_kinds"]
PINS = {"torch": "2.14.1", "transformers": "5.21.0", "tokenizers": "0.23.3", "safetensors": "0.8.0",
        "numpy": "2.5.4", "PyYAML": "6.0.3", "huggingface_hub": "2.3.0", "accelerate": "1.15.0"}  # copied
MV, RV = "/k1", "/runs"
OUT = f"{RV}/k8"  # K8's folder on the volume: its facts and keys, read only
TAG = CFG["facts"]["tag"]
ENV = {"HF_HOME": f"{MV}/hf", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": "/root"}  # copied

image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(*[f"{n}=={v}" for n, v in PINS.items()]).env(ENV)
if modal.is_local():
    image = (image.add_local_file(str(K8DIR / "k8.py"), "/root/k8.py")
             .add_local_file(str(K8_CONFIG), "/root/k8_config.yaml")
             .add_local_file(str(KINDSDIR / "kinds.py"), "/root/kinds.py")
             .add_local_file(str(KINDS_CONFIG), "/root/kinds_config.yaml")
             .add_local_file(str(HERE / "k8more.py"), "/root/k8more.py")
             .add_local_file(str(HERE / "config.yaml"), "/root/config.yaml"))
app = modal.App("anatta-calib-k8-more", image=image)
models_vol = modal.Volume.from_name("anatta-calib-prh-k1")
runs_vol = modal.Volume.from_name("anatta-runs")
COST = KC["cost"]
VOLUMES = {MV: models_vol.read_only(), RV: runs_vol.read_only()}


# ------------------------------------------------------------------------------------------------ in the container
# The helpers from here to the sets are copied from calibration/k8_platos_key/app.py (commit 7a270ac), unchanged.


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


# (end of the helpers copied from K8's app.py)


def _sets(facts: list[dict], row_d: dict, row_r: dict, tok_r, tok_d) -> tuple[dict, dict, dict]:
    """K8's selection (app._select, copied), K8-kinds' sets (kinds.build_sets, as K8-kinds made them) and the bigger
    fit's (k8more.build_more); stops on any out-of-sample fault (kinds.out_of_sample_faults, k8more.more_faults)."""
    fc, kf = CFG["facts"], KINDS_CFG["facts"]
    sel = _select(facts, row_d, row_r, tok_r, tok_d, CFG["design"]["chosen"])  # K8's own selection
    split = {i: K.split_of(facts[i]["subject"], fc["split"]) for i in sel["kept"]}
    nf = kf["folds"]["n"]
    sets = KK.build_sets(facts, sel["kept"], split, KINDS, n_folds=nf, salt=kf["folds"]["salt"],
                         swap_seed=kf["swap_seed"])
    more = KM.build_more(facts, sel["both"], sets, n_folds=nf)
    faults = KK.out_of_sample_faults(facts, sets) + KM.more_faults(facts, sets, more)
    if faults:
        raise RuntimeError(f"{len(faults)} out-of-sample faults, the first: {faults[:3]}")
    return sel, sets, more


def _shipped() -> dict:
    """The sha256 of each file the image shipped beside this one (added after the Opus cold read, before any read): the
    card checks K8's and K8-kinds' against base and this check's two against the laptop's (k8more.pair_validity)."""
    files = {"k8.py": K8DIR / "k8.py", "kinds.py": KINDSDIR / "kinds.py", "k8_config.yaml": K8_CONFIG,
             "kinds_config.yaml": KINDS_CONFIG, "k8more.py": HERE / "k8more.py", "config.yaml": HERE / "config.yaml"}
    return {n: hashlib.sha256(Path(p).read_bytes()).hexdigest() for n, p in files.items()}


def _inputs(models: list[str], kd: dict) -> dict:
    return {"facts_sha256": hashlib.sha256(Path(f"{OUT}/data/{CFG['facts']['file']}").read_bytes()).hexdigest(),
            "keys_sha256": {k: hashlib.sha256(Path(f"{OUT}/{TAG}/keys/{k}.pt").read_bytes()).hexdigest()
                            for k in sorted(set(models))},
            "revs": {k: v["rev"] for k, v in kd.items()}}


@app.function(cpu=float(COST["cores"]), memory=int(COST["mem_gib"]) * 1024, volumes=VOLUMES,
              timeout=COST["count_timeout_s"])
def more_count() -> dict:
    """No GPU, before registration, no swap read: for each of the five pairs, the sets, both out-of-sample checks, the
    swap list's sha256, what the bigger fit adds (by kind and source, fold by fold), the natural fits' sizes, the swaps
    whose subject is in the natural fit up to case and spacing (K8-kinds' folds go by the exact subject), and the
    models' widths at K8's layers."""
    import torch

    t0 = time.time()
    facts = _facts()
    keys = {m: torch.load(f"{OUT}/{TAG}/keys/{m}.pt", mmap=True) for m in CFG["models"]}
    toks = {m: _tokenizer(m) for m in CFG["models"]}
    out = {}
    for t in KC["pairs"]:
        d, r = t["donor"], t["recipient"]
        row_d = {i: n for n, i in enumerate(keys[d]["ids"])}
        row_r = {i: n for n, i in enumerate(keys[r]["ids"])}
        sel, sets, more = _sets(facts, row_d, row_r, toks[r], toks[d])
        nf = len(more["extra"])
        out[f"{d}->{r}"] = {
            "both": len(sel["both"]), "kept": len(sel["kept"]), "nonval": len(sets["nonval"]),
            "swaps": len(sets["swaps"]), "swaps_sha256": KM.swaps_sha256(sets["swaps"]),
            "swaps_are_kinds": KM.swaps_sha256(sets["swaps"]) == t["swaps_sha256"],
            "case_only_shared": KM.case_only_shared(facts, sets),
            "pool": KM.dose(facts, more["pool"], KINDS, CF_KINDS),
            "nonval_dose": KM.dose(facts, sets["nonval"], KINDS, CF_KINDS),
            "folds": [{"fold": f, "natural": len(sets["fold_train"][f]), "added": len(more["extra"][f]),
                       "dropped": more["dropped"][f], "more": len(more["more_train"][f]),
                       "added_by_kind": KM.dose(facts, more["extra"][f], KINDS, CF_KINDS)["by_kind"],
                       "natural_by_kind": KM.dose(facts, sets["fold_train"][f], KINDS, CF_KINDS)["by_kind"]}
                      for f in range(nf)],
            "widths": {"donor": int(keys[d]["keys"][t["la"]].shape[1]),
                       "recipient": int(keys[r]["keys"][t["lb"]].shape[1])}}
    return {"pairs": out, "inputs": _inputs(list(CFG["models"]), {m: keys[m] for m in keys}), "shipped": _shipped(),
            "versions": _versions(), "gpu": None, "seconds": time.time() - t0}


@app.function(gpu=COST["gpu"], cpu=float(COST["cores"]), memory=int(COST["mem_gib"]) * 1024, volumes=VOLUMES,
              timeout=COST["timeout_s"])
def more_pair(donor: str, recipient: str, la: int, lb: int, n_limit: int | None = None) -> dict:
    """One pair at K8's graded layers (la on the donor, lb on the recipient), on the recipient. n_limit (the smoke
    only) keeps a seeded sample of that many swaps. Returns one row per swap (the two fact ids, the fold, the kind and
    relation, a hit or miss under every read, and the donor key's span share under each fit), each fold's fits (sizes
    by kind and source, what was added and dropped, scales, distances from semi-orthogonal, span ranks), the swap
    list's sha256, the models' widths, counts, the sha256 of the facts and keys files read, versions, the GPU and the
    seconds."""
    import torch

    t0 = time.time()
    facts = _facts()
    kd = torch.load(f"{OUT}/{TAG}/keys/{donor}.pt")
    kr = torch.load(f"{OUT}/{TAG}/keys/{recipient}.pt")
    if la not in kd["grid"] or lb not in kr["grid"]:
        raise RuntimeError(f"layers {la}, {lb} are not in the stored grids")
    model, tok = _load(recipient)
    row_d = {i: n for n, i in enumerate(kd["ids"])}
    row_r = {i: n for n, i in enumerate(kr["ids"])}
    sel, sets, more = _sets(facts, row_d, row_r, tok, _tokenizer(donor))
    kind, swaps = sets["kind"], sets["swaps"]
    sha = KM.swaps_sha256(swaps)
    given = next((t for t in KC["pairs"] if (t["donor"], t["recipient"]) == (donor, recipient)), None)
    if given is not None and not n_limit and sha != given["swaps_sha256"]:
        raise RuntimeError("the swaps are not K8-kinds': stopped before any read")
    if n_limit:
        swaps = sorted(random.Random(0).sample(swaps, min(n_limit, len(swaps))), key=lambda s: (s[2], s[0], s[1]))
    if not swaps:
        raise RuntimeError("no swaps")

    def keys(k, rows, ids, layer):
        return k["keys"][layer][[rows[i] for i in ids]].to("cuda", torch.float32)

    seed = CFG["control_seed"]
    donors = [d for _, d, _ in swaps]
    zd = keys(kd, row_d, donors, la)
    width = kr["keys"][lb].shape[1]
    vec = {x: torch.full((len(swaps), width), float("nan"), device="cuda") for x in KM.MAPPED}
    span = {"natural": [None] * len(swaps), "more": [None] * len(swaps)}
    folds_log = []
    for f in range(len(more["extra"])):
        at = [j for j, s in enumerate(swaps) if s[2] == f]
        fit_ids = {"natural": sets["fold_train"][f], "more": more["more_train"][f]}
        maps, ranks, cross = {}, {}, {}
        for name, ids in fit_ids.items():
            xa, xb = keys(kd, row_d, ids, la), keys(kr, row_r, ids, lb)
            maps[name] = K.fit_map(xa, xb)
            cross[name] = KM.cross_rank(xa, xb)
            if at:
                shares, ranks[name] = KK.span_share(xa, zd[at])
                for j, v in zip(at, shares.tolist()):
                    span[name][j] = v
            del xa, xb
        maps["random"] = K.random_map(maps["natural"], seed)
        maps["random_more"] = K.random_map(maps["more"], seed)
        if at:
            for x in KM.MAPPED:
                vec[x][at] = K.apply_map(maps[x], zd[at])
        folds_log.append({"fold": f, "swaps": len(at), "dropped": more["dropped"][f],
                          "natural": KM.dose(facts, fit_ids["natural"], KINDS, CF_KINDS),
                          "added": KM.dose(facts, more["extra"][f], KINDS, CF_KINDS),
                          "more_n": len(fit_ids["more"]), "span_rank": ranks, "cross_rank": cross,
                          "scale": {x: maps[x]["s"] for x in ("natural", "more")},
                          "orth_error": {x: K.orth_error(maps[x]["R"]) for x in ("natural", "more")}})
        del maps
    if any(bool(torch.isnan(v).any()) for v in vec.values()):
        raise RuntimeError("a swap was left without a mapped key")
    pairs = [(r, d) for r, d, _ in swaps]
    idx_r = {i: _subject_index(tok, facts[i])[0] for i in {r for r, _ in pairs}}
    hits = {x: _swap_hits(model, tok, facts, pairs, lb, vec[x], idx_r) for x in KM.MAPPED}
    hits["self_swap"] = _swap_hits(model, tok, facts, pairs, lb, keys(kr, row_r, donors, lb), idx_r)
    hits["noop"] = _swap_hits(model, tok, facts, pairs, lb, keys(kr, row_r, [r for r, _ in pairs], lb), idx_r,
                              expect_donor=False)
    rows = [{"r": r, "d": d, "fold": f, "kind": kind[d], "relation": facts[d]["relation"],
             "hits": {x: bool(h[j]) for x, h in hits.items()},
             "span": {"natural": span["natural"][j], "more": span["more"][j]}}
            for j, (r, d, f) in enumerate(swaps)]
    return {"donor": donor, "recipient": recipient, "la": la, "lb": lb, "n_limit": n_limit, "shipped": _shipped(),
            "inputs": _inputs([donor, recipient], {donor: kd, recipient: kr}), "swaps_sha256": sha, "faults": [],
            "counts": {"both": len(sel["both"]), "kept": len(sel["kept"]), "nonval": len(sets["nonval"]),
                       "pool": KM.dose(facts, more["pool"], KINDS, CF_KINDS), "swaps": len(swaps),
                       "case_only_shared": KM.case_only_shared(facts, sets)},
            "widths": {"donor": int(kd["keys"][la].shape[1]), "recipient": int(width)},
            "folds": folds_log, "rows": rows, "layers": [kd["n_layers"], kr["n_layers"]],
            "versions": _versions(), "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


# ------------------------------------------------------------------------------------------------ on the laptop


GPUS = sorted({KK.gpu_type(t["gpu"]) for t in KC["pairs"]} | {KK.gpu_type(KC["smoke"]["gpu"])})


def _results() -> Path:
    from anatta import config

    return config.load().results_root / "calib" / "k8-more"


def _rate(gpu: str | None) -> float:
    """Dollars an hour on a GPU type with 4 cores and 32 GiB, or for the cores and memory alone (gpu None)."""
    from anatta import spend

    r = spend.rate_per_hour(KK.gpu_type(gpu or "L40S"), cores=COST["cores"], mem_gib=COST["mem_gib"])
    return r["total"] if gpu else r["cpu_mem"]


def _worst(gpu: str | None, timeout_s: float | None = None) -> float:
    """One call's worst case: its timeout plus 90 s of start-up."""
    return ((timeout_s or COST["timeout_s"]) + 90.0) / 3600.0 * _rate(gpu)


def _gpu_key(device: str | None) -> str | None:
    if device is None:
        return None
    for k in GPUS:
        if k.upper() in device.upper():
            return k
    return max(GPUS, key=_rate)  # a device not in the table is charged as the dearest allowed


def _spent() -> float:
    f = _results() / "spend.json"
    return json.loads(f.read_text())["total_usd"] if f.exists() else 0.0


def _left() -> float:
    """What may still be spent: the check's cap and the day's cap, less the spend so far."""
    from anatta import spend

    return min(COST["cap_usd"] - _spent(), spend.daily_cap() - spend.spent_today())


def _pair_file(t: dict, rerun: bool = False) -> str:
    return f"pair-{t['donor']}-{t['recipient']}{'-rerun' if rerun else ''}.json"


def _call(t: dict, n_limit: int | None = None):
    """A call of more_pair on the GPU type given for it (config pairs.gpu, or smoke.gpu)."""
    return more_pair.with_options(gpu=t["gpu"]).spawn(t["donor"], t["recipient"], t["la"], t["lb"], n_limit)


def _charge(seconds: float, gpu: str | None, label: str) -> float:
    from anatta import spend

    usd = (seconds + 90.0) / 3600.0 * _rate(gpu)
    spend.add_spend(None, tool="k8-more", label=label, usd=usd)
    res = _results()
    res.mkdir(parents=True, exist_ok=True)
    f = res / "spend.json"
    d = json.loads(f.read_text()) if f.exists() else {"total_usd": 0.0, "entries": []}
    d["total_usd"] = round(d["total_usd"] + usd, 6)
    d["entries"].append({"label": label, "seconds": round(seconds, 1), "gpu": gpu, "usd": round(usd, 4),
                         "at": spend.utc_now()})
    f.write_text(json.dumps(d, indent=1))
    return usd


def _save(name: str, obj) -> None:
    """Write a result file, never over an existing one (moving or archiving results waits for Eugene)."""
    res = _results()
    res.mkdir(parents=True, exist_ok=True)
    f = res / name
    if f.exists():
        raise SystemExit(f"{f} exists: results are never overwritten here; archiving one is a step for Eugene")
    f.write_text(json.dumps(obj, indent=1, default=str))


def _stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def _get(t: dict, call, t0: float, label: str) -> dict | None:
    """Wait for one call; charge it (a failure at the time since its wave began, at most the timeout, on its GPU type)
    and save its record or its error. Returns the record, or None on a failure."""
    try:
        p = call.get()
    except Exception as e:  # noqa: BLE001  any failure of the call is recorded, charged and shown
        usd = _charge(min(time.time() - t0, COST["timeout_s"]), KK.gpu_type(t["gpu"]), f"{label}-failed")
        _save(f"pair-{t['donor']}-{t['recipient']}-error-{_stamp()}.json",
              {"donor": t["donor"], "recipient": t["recipient"], "gpu": t["gpu"], "error": repr(e)[:2000]})
        print(f"{t['donor']} -> {t['recipient']}: FAILED ({repr(e)[:300]}); charged ${usd:.2f}")
        return None
    _charge(p["seconds"], _gpu_key(p["gpu"]), label)
    return p


@app.local_entrypoint()
def count():
    """Before registration, no GPU, no swap read: each pair's sets, the dose, the swap lists against K8-kinds'."""
    if _worst(None, COST["count_timeout_s"]) > _left():
        raise SystemExit("stop before the count: a cap would be passed")
    t0 = time.time()
    try:
        p = more_count.remote()
    except Exception as e:  # noqa: BLE001
        usd = _charge(min(time.time() - t0, COST["count_timeout_s"]), None, "count-failed")
        raise SystemExit(f"the count failed ({repr(e)[:300]}); charged ${usd:.2f}")
    _charge(p["seconds"], None, "count")
    _save(f"count-{_stamp()}.json", p)
    print(json.dumps(p, indent=1, default=str))
    print(f"count: K8-more so far ${_spent():.2f}")


@app.local_entrypoint()
def smoke():
    """Read as nothing: the stage end to end on Qwen2.5-1.5B mapped to itself (not one of the five pairs), on a seeded
    sample of swaps, on config smoke.gpu. Prints the structure and the no-op only."""
    s = KC["smoke"]
    if _worst(s["gpu"]) > _left():
        raise SystemExit("stop before the smoke: a cap would be passed")
    p = _get(s, _call(s, s["swaps"]), time.time(), "smoke")
    if p is None:
        raise SystemExit("the smoke failed")
    _save(f"smoke-{_stamp()}.json", p)
    rows = p["rows"]
    print(json.dumps({"counts": p["counts"], "widths": p["widths"], "folds": p["folds"],
                      "reads_per_swap": sorted(rows[0]["hits"]) if rows else [],
                      "span_written": all(r["span"]["natural"] is not None and r["span"]["more"] is not None
                                          for r in rows),
                      "noop": sum(r["hits"]["noop"] for r in rows) / max(1, len(rows)), "inputs": p["inputs"],
                      "gpu": p["gpu"], "seconds": p["seconds"]}, indent=1))
    print(f"smoke: K8-more so far ${_spent():.2f}")


@app.local_entrypoint()
def main():
    """The five pairs, each on its GPU type, in waves under the caps, each saved and charged as it arrives; then the
    card. Only pairs with no saved record and no failed call run: a failed pair goes through rerun, once."""
    res = _results()
    todo = [t for t in KC["pairs"] if not (res / _pair_file(t)).exists()
            and not list(res.glob(f"pair-{t['donor']}-{t['recipient']}-error-*.json"))]
    if len(todo) < len(KC["pairs"]):
        print(f"only the pairs not yet run go: {[(t['donor'], t['recipient']) for t in todo]}")
    while todo:
        left, wave = _left(), []
        for t in todo:  # the longest run of pairs, in order, whose worst cases fit what is left
            if sum(_worst(x["gpu"]) for x in wave) + _worst(t["gpu"]) > left:
                break
            wave.append(t)
        if not wave:
            raise SystemExit(f"stop: K8-more has spent ${_spent():.2f}; the next call's worst case "
                             f"(${_worst(todo[0]['gpu']):.2f}) would pass a cap")
        todo = todo[len(wave):]
        t0 = time.time()
        calls = [(t, _call(t)) for t in wave]
        for t, c in calls:
            p = _get(t, c, t0, f"pair-{t['donor']}-{t['recipient']}")
            if p is not None:
                _save(_pair_file(t), p)
                print(f"{t['donor']} -> {t['recipient']}: done ({p['seconds']:.0f} s, {p['gpu']})")
    _card()
    print(f"K8-more spent ${_spent():.2f}")


@app.local_entrypoint()
def rerun(donor: str, recipient: str):
    """Once, after a ledger line: a pair whose call failed or whose record failed a validity check, on its GPU type.
    Saved beside the first as pair-<d>-<r>-rerun.json, which the reading then uses; the first stays, and the card
    lists why it failed. A second failure stops the check (README, the rules)."""
    t = next(x for x in KC["pairs"] if x["donor"] == donor and x["recipient"] == recipient)
    res = _results()
    first = res / _pair_file(t)
    started = f"pair-{donor}-{recipient}-rerun-started.json"  # after the Opus cold read: a failed rerun counts too
    if (res / _pair_file(t, rerun=True)).exists() or (res / started).exists():
        raise SystemExit("a pair is run again at most once")
    if first.exists():
        p0 = json.loads(first.read_text())
        p0["agreement"] = _agreement(p0)
        if not KM.pair_validity(KC, t, p0, _own()):
            raise SystemExit("this pair's record is valid: only a failed pair is run again")
    if not first.exists() and not list(res.glob(f"pair-{donor}-{recipient}-error-*.json")):
        raise SystemExit("this pair has not been run yet: main runs it")
    if _worst(t["gpu"]) > _left():
        raise SystemExit("stop: the call's worst case would pass a cap")
    _save(started, {"donor": donor, "recipient": recipient, "at": _stamp()})
    p = _get(t, _call(t), time.time(), f"pair-{donor}-{recipient}-rerun")
    if p is not None:
        _save(_pair_file(t, rerun=True), p)
    _card()


@app.local_entrypoint()
def card():
    """The reading from the saved pair files, and results/cards/k8-more.json (numbers only)."""
    _card()


def _own() -> dict:
    """This check's k8more.py and config.yaml on the laptop, which the files the image shipped must equal."""
    return {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("k8more.py", "config.yaml")}


def _agreement(p: dict) -> dict | None:
    """The natural fit's, the self-swap's, the random control's and the no-op's reads swap by swap against K8-kinds'
    record of the same pair (its pair file, beside this check's results), when the swap lists are the same. A validity
    check from the Opus cold read on (config validity.agreement: natural, self-swap and random)."""
    from anatta import config

    f = config.load().results_root / "calib" / "k8-kinds" / f"pair-{p['donor']}-{p['recipient']}.json"
    if not f.exists():
        return None
    theirs = json.loads(f.read_text())["rows"]
    mine = p["rows"]
    if [(a["r"], a["d"], a["fold"]) for a in theirs] != [(b["r"], b["d"], b["fold"]) for b in mine]:
        return {"same_swaps": False}
    return {"same_swaps": True, "n": len(mine),
            **{f"{x}_same": sum(bool(a["hits"][x]) == bool(b["hits"][x]) for a, b in zip(theirs, mine))
               for x in ("natural", "self_swap", "random", "noop")}}


def _card() -> None:
    res = _results()
    own = _own()
    records, first = {}, {}
    for t in KC["pairs"]:
        name = f"{t['donor']}->{t['recipient']}"
        f, fr = res / _pair_file(t), res / _pair_file(t, rerun=True)
        records[name] = json.loads((fr if fr.exists() else f).read_text()) if (fr.exists() or f.exists()) else None
        if fr.exists():  # the first record of a pair run again, and why it failed
            if f.exists():
                p0 = json.loads(f.read_text())
                p0["agreement"] = _agreement(p0)
                first[name] = KM.pair_validity(KC, t, p0, own)
            else:
                first[name] = ["the call failed"]
        if records[name] is not None:
            records[name]["agreement"] = _agreement(records[name])
    verdict = KM.assess(KC, records, own)
    # the question goes in as "description": the card scrub (tests/test_cards_scrub.py) reads "question" as an item field
    out = {"check": KC["check"], "name": KC["name"], "description": KC["question"], "base": KC["base"],
           "cf_kinds": KC["cf_kinds"], "rules": KC["rules"], "decision": KC["decision"], **verdict,
           "run_again": first, "spend_usd": round(_spent(), 4),
           "config_sha256": hashlib.sha256((HERE / "config.yaml").read_bytes()).hexdigest(),
           "code_sha256": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("k8more.py", "app.py")}}
    path = HERE.parent.parent / "results" / "cards" / "k8-more.json"
    path.write_text(json.dumps(out, indent=1, default=str))
    shown = ("status", "why", "missing", "meaning") if verdict["status"] != "read" else (
        "status", "outcomes", "reading", "meaning", "combination", "wording", "reach", "chance", "comparisons")
    print(json.dumps({k: verdict[k] for k in shown} | {"run_again": first}, indent=1, default=str))
