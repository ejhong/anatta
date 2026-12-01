"""K8-kinds on Modal: does K8's map carry people and works when the kinds of fact are weighted alike in its fit, or when
the kind was never in its fit? README.md has the question, the design and the rules; config.yaml every setting;
kinds.py the pure parts. K8 (calibration/k8_platos_key/, graded and frozen) is read and wrapped, never edited: its pure
module k8.py and its config.yaml go into the image as they are, and the helpers below marked "copied" are K8's
app.py's own, unchanged (tests/test_k8_kinds.py compares them with K8's file). Claude (Opus 5.5), 1 Dec 2026.

One stage, one GPU call per pair (Modal app anatta-calib-k8-kinds), on the recipient, from K8's stored keys and facts
on the anatta-runs volume (mounted read-only), each pair on the GPU type K8 graded it on (config pairs.gpu):
  kinds_pair  K8's selection of the pair's facts (app._select, copied); then kinds.build_sets: K8's validation split
              set aside, the rest cut into five folds by subject, swaps within each fold (k8.make_swaps), the held-out
              training sets; kinds.out_of_sample_faults must find none. For each fold, at K8's graded layers: the
              natural fit (k8.fit_map), the balanced fit (kinds.fit_map_weighted, the kinds weighted alike), and the
              controls (k8.random_map of each, k8.shuffled_map) on the other folds' facts; for each kind, the held-out
              fit on the facts of the other kinds that share no subject with it, its random control, and the same fit
              centred on the kind's own facts in the other folds (described). Every swap read under each map, the
              recipient's own key for the donor subject (self-swap) and the no-op; the share of each donor key's energy
              in the span of the natural and held-out fits' keys; and the anchor: K8's graded map, and the self-swap,
              read on K8's graded test swaps.
Then, on the laptop: the reading by the rules (kinds.assess) and the card (results/cards/k8-kinds.json; numbers
only). While the status is not 'read', only the status and why are printed.

Spend: each call returns its seconds and GPU; the laptop charges (seconds + 90 s of start-up) at anatta.spend's rate
for that GPU with 4 cores and 32 GiB, adds it to the day file (tool k8-kinds) and to the run's spend.json. The pairs
go in waves, each only as many as the cap less the spend so far allows at their worst cases (the timeout plus 90 s on
each pair's GPU), so config cost.cap_usd and the day's cap hold whatever happens. Modal's usage page is the authority.

Usage, from the repo root, with the Modal CLI's venv (anatta is not installed there):
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_kinds/app.py::smoke
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_kinds/app.py::main
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_kinds/app.py::card
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_kinds/app.py::rerun --donor D --recipient R
(rerun: once, a pair whose call failed or whose record failed a validity check, after a ledger line.)
Results (outside git): <results_root>/calib/k8-kinds/.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
if modal.is_local():
    K8DIR = HERE.parent / "k8_platos_key"
    if str(K8DIR) not in sys.path:
        sys.path.insert(0, str(K8DIR))
    K8_CONFIG = K8DIR / "config.yaml"
else:  # in the container, the image put K8's files beside this one
    K8DIR = HERE
    K8_CONFIG = HERE / "k8_config.yaml"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import k8 as K  # noqa: E402  K8's pure parts, frozen
import kinds as KK  # noqa: E402


def _load_cfg(path: Path) -> dict:  # copied
    import yaml

    return yaml.safe_load(path.read_text())


CFG = _load_cfg(K8_CONFIG)  # K8's settings: the helpers copied from K8's app.py read them, unchanged
KC = _load_cfg(HERE / "config.yaml")  # this check's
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
             .add_local_file(str(HERE / "kinds.py"), "/root/kinds.py")
             .add_local_file(str(HERE / "config.yaml"), "/root/config.yaml"))
app = modal.App("anatta-calib-k8-kinds", image=image)
models_vol = modal.Volume.from_name("anatta-calib-prh-k1")
runs_vol = modal.Volume.from_name("anatta-runs")
COST = KC["cost"]
MAPPED = KK.MAPPED  # every read through a map (kinds.py)


# ------------------------------------------------------------------------------------------------ in the container
# The helpers from here to kinds_pair are copied from calibration/k8_platos_key/app.py (commit 7a270ac), unchanged.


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


@app.function(gpu=COST["gpu"], cpu=float(COST["cores"]), memory=int(COST["mem_gib"]) * 1024,
              volumes={MV: models_vol.read_only(), RV: runs_vol.read_only()}, timeout=COST["timeout_s"])
def kinds_pair(donor: str, recipient: str, la: int, lb: int, n_limit: int | None = None) -> dict:
    """One pair at K8's graded layers (la on the donor, lb on the recipient), on the recipient. n_limit (the smoke
    only) keeps a seeded sample of that many swaps and the first that many anchor swaps. Returns one row per swap (the
    two fact ids, the fold, the kind and relation, a hit or miss under every read, and the donor key's span shares),
    the anchor's hits and its self-swap's, the fits' sizes by kind, scales and distances from semi-orthogonal, the
    span ranks, counts, the sha256 of the facts and keys files read, versions, the GPU and the seconds."""
    import torch

    t0 = time.time()
    fc, kf = CFG["facts"], KC["facts"]
    facts = _facts()
    kd = torch.load(f"{OUT}/{TAG}/keys/{donor}.pt")
    kr = torch.load(f"{OUT}/{TAG}/keys/{recipient}.pt")
    if la not in kd["grid"] or lb not in kr["grid"]:
        raise RuntimeError(f"layers {la}, {lb} are not in the stored grids")
    model, tok = _load(recipient)
    row_d = {i: n for n, i in enumerate(kd["ids"])}
    row_r = {i: n for n, i in enumerate(kr["ids"])}
    sel = _select(facts, row_d, row_r, tok, _tokenizer(donor), CFG["design"]["chosen"])  # K8's own selection
    split = {i: K.split_of(facts[i]["subject"], fc["split"]) for i in sel["kept"]}
    nf = kf["folds"]["n"]
    sets = KK.build_sets(facts, sel["kept"], split, KC["kinds"], n_folds=nf, salt=kf["folds"]["salt"],
                         swap_seed=kf["swap_seed"])
    faults = KK.out_of_sample_faults(facts, sets)
    if faults:
        raise RuntimeError(f"{len(faults)} out-of-sample faults, the first: {faults[:3]}")
    nonval, kind, swaps = sets["nonval"], sets["kind"], sets["swaps"]  # swaps: (recipient, donor, fold)
    anchor_swaps = sel["test_swaps"]
    if n_limit:
        swaps = sorted(random.Random(0).sample(swaps, min(n_limit, len(swaps))), key=lambda s: (s[2], s[0], s[1]))
        anchor_swaps = anchor_swaps[:n_limit]
    if not swaps or not anchor_swaps:
        raise RuntimeError(f"no swaps: {len(swaps)} swaps, {len(anchor_swaps)} anchor swaps")

    def keys(k, rows, ids, layer):
        return k["keys"][layer][[rows[i] for i in ids]].to("cuda", torch.float32)

    seed = CFG["control_seed"]
    donors = [d for _, d, _ in swaps]
    zd = keys(kd, row_d, donors, la)
    width = kr["keys"][lb].shape[1]
    vec = {x: torch.full((len(swaps), width), float("nan"), device="cuda") for x in MAPPED}
    span = {"natural": [None] * len(swaps), "held_out": [None] * len(swaps)}
    folds_log, held_log = [], []
    for f in range(nf):
        train = sets["fold_train"][f]
        at = [j for j, s in enumerate(swaps) if s[2] == f]
        xa, xb = keys(kd, row_d, train, la), keys(kr, row_r, train, lb)
        maps = {"natural": K.fit_map(xa, xb),
                "balanced": KK.fit_map_weighted(xa, xb, KK.kind_weights([kind[i] for i in train]))}
        maps["random"] = K.random_map(maps["natural"], seed)
        maps["shuffled"] = K.shuffled_map(xa, xb, seed)
        maps["random_balanced"] = K.random_map(maps["balanced"], seed)
        rank = None
        if at:
            for x, m in maps.items():
                vec[x][at] = K.apply_map(m, zd[at])
            shares, rank = KK.span_share(xa, zd[at])
            for j, v in zip(at, shares.tolist()):
                span["natural"][j] = v
        folds_log.append({"fold": f, "train": len(train), "train_by_kind": dict(Counter(kind[i] for i in train)),
                          "swaps": len(at), "span_rank": rank,
                          "scale": {x: maps[x]["s"] for x in ("natural", "balanced")},
                          "orth_error": {x: K.orth_error(maps[x]["R"]) for x in ("natural", "balanced")}})
    for kn in sorted({kind[d] for d in donors}):
        # every fact not of this kind, less any whose subject is a subject of this kind (a subject under two templates
        # with nothing before the slot has one key): kinds.build_sets
        train = sets["held_train"][kn]
        at = [j for j, d in enumerate(donors) if kind[d] == kn]
        xa = keys(kd, row_d, train, la)
        m = K.fit_map(xa, keys(kr, row_r, train, lb))
        vec["held_out"][at] = K.apply_map(m, zd[at])
        vec["random_held"][at] = K.apply_map(K.random_map(m, seed), zd[at])
        shares, rank = KK.span_share(xa, zd[at])
        for j, v in zip(at, shares.tolist()):
            span["held_out"][j] = v
        # described (after the cold read): the held-out fit's rotation and scale, centred on the kind's own facts in
        # the other folds, which tells a held-out failure of the rotation from one of the means; a fold whose kind
        # has no facts elsewhere keeps the held-out fit's own means (counted)
        centre_sizes, uncentred = [], 0
        for f in range(nf):
            atf = [j for j in at if swaps[j][2] == f]
            cen = sets["centre"][(kn, f)]
            centre_sizes.append(len(cen))
            if not atf:
                continue
            mc = m if not cen else {**m, "mu_a": keys(kd, row_d, cen, la).mean(0),
                                    "mu_b": keys(kr, row_r, cen, lb).mean(0)}
            uncentred += 0 if cen else len(atf)
            vec["held_centred"][atf] = K.apply_map(mc, zd[atf])
            vec["random_held_centred"][atf] = K.apply_map(K.random_map(mc, seed), zd[atf])
        held_log.append({"kind": kn, "train": len(train), "train_by_kind": dict(Counter(kind[i] for i in train)),
                         "shared_subjects_left_out": sets["held_shared"][kn], "swaps": len(at), "span_rank": rank,
                         "scale": m["s"], "orth_error": K.orth_error(m["R"]), "centre_sizes": centre_sizes,
                         "swaps_left_uncentred": uncentred})
    if any(bool(torch.isnan(v).any()) for v in vec.values()):
        raise RuntimeError("a swap was left without a mapped key")
    pairs = [(r, d) for r, d, _ in swaps]
    idx_r = {i: _subject_index(tok, facts[i])[0] for i in {r for r, _ in pairs} | {r for r, _ in anchor_swaps}}
    hits = {x: _swap_hits(model, tok, facts, pairs, lb, vec[x], idx_r) for x in MAPPED}
    hits["self_swap"] = _swap_hits(model, tok, facts, pairs, lb, keys(kr, row_r, donors, lb), idx_r)
    hits["noop"] = _swap_hits(model, tok, facts, pairs, lb, keys(kr, row_r, [r for r, _ in pairs], lb), idx_r,
                              expect_donor=False)
    m8 = K.fit_map(keys(kd, row_d, sel["train"], la), keys(kr, row_r, sel["train"], lb))  # K8's graded map
    anchor_d = [d for _, d in anchor_swaps]
    anchor = _swap_hits(model, tok, facts, anchor_swaps, lb, K.apply_map(m8, keys(kd, row_d, anchor_d, la)), idx_r)
    anchor_self = _swap_hits(model, tok, facts, anchor_swaps, lb, keys(kr, row_r, anchor_d, lb), idx_r)
    rows = [{"r": r, "d": d, "fold": f, "kind": kind[d], "relation": facts[d]["relation"],
             "hits": {x: bool(h[j]) for x, h in hits.items()},
             "span": {"natural": span["natural"][j], "held_out": span["held_out"][j]}}
            for j, (r, d, f) in enumerate(swaps)]
    inputs = {"facts_sha256": hashlib.sha256(Path(f"{OUT}/data/{CFG['facts']['file']}").read_bytes()).hexdigest(),
              "keys_sha256": {k: hashlib.sha256(Path(f"{OUT}/{TAG}/keys/{k}.pt").read_bytes()).hexdigest()
                              for k in sorted({donor, recipient})},
              "revs": {donor: kd["rev"], recipient: kr["rev"]}}
    return {"donor": donor, "recipient": recipient, "la": la, "lb": lb, "n_limit": n_limit, "inputs": inputs,
            "counts": {"both": len(sel["both"]), "kept": len(sel["kept"]), "nonval": len(nonval),
                       "val_set_aside": len(sel["kept"]) - len(nonval), "k8_train": len(sel["train"]),
                       "nonval_by_kind": dict(Counter(kind.values())), "swaps": len(swaps),
                       "swaps_by_kind": dict(Counter(kind[d] for d in donors))},
            "anchor": {"k": sum(anchor), "self_k": sum(anchor_self), "n": len(anchor),
                       "orth_error": K.orth_error(m8["R"]), "scale": m8["s"]},
            "folds": folds_log, "held_out": held_log, "rows": rows, "layers": [kd["n_layers"], kr["n_layers"]],
            "versions": _versions(), "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


# ------------------------------------------------------------------------------------------------ on the laptop


GPUS = sorted({KK.gpu_type(t["gpu"]) for t in KC["pairs"]} | {KK.gpu_type(KC["smoke"]["gpu"])})


def _results() -> Path:
    from anatta import config

    return config.load().results_root / "calib" / "k8-kinds"


def _rate(gpu: str) -> float:
    from anatta import spend

    return spend.rate_per_hour(KK.gpu_type(gpu), cores=COST["cores"], mem_gib=COST["mem_gib"])["total"]


def _worst(gpu: str) -> float:
    """One call's worst case on a GPU type: its timeout plus 90 s of start-up."""
    return (COST["timeout_s"] + 90.0) / 3600.0 * _rate(gpu)


def _gpu_key(device: str) -> str:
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
    """A call of kinds_pair on the GPU type given for it (config pairs.gpu, or smoke.gpu)."""
    return kinds_pair.with_options(gpu=t["gpu"]).spawn(t["donor"], t["recipient"], t["la"], t["lb"], n_limit)


def _charge(seconds: float, gpu: str, label: str) -> float:
    from anatta import spend

    usd = (seconds + 90.0) / 3600.0 * _rate(gpu)
    spend.add_spend(None, tool="k8-kinds", label=label, usd=usd)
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
def smoke():
    """Read as nothing: the stage end to end on Qwen2.5-1.5B mapped to itself (not one of the five pairs), on a seeded
    sample of swaps, with the first anchor swaps, on config smoke.gpu. Prints the structure and the no-op only."""
    s = KC["smoke"]
    if _worst(s["gpu"]) > _left():
        raise SystemExit("stop before the smoke: a cap would be passed")
    p = _get(s, _call(s, s["swaps"]), time.time(), "smoke")
    if p is None:
        raise SystemExit("the smoke failed")
    _save(f"smoke-{_stamp()}.json", p)
    rows = p["rows"]
    print(json.dumps({"counts": p["counts"], "anchor_n": p["anchor"]["n"], "folds": p["folds"],
                      "held_out": p["held_out"], "reads_per_swap": sorted(rows[0]["hits"]) if rows else [],
                      "span_written": all(r["span"]["natural"] is not None and r["span"]["held_out"] is not None
                                          for r in rows),
                      "noop": sum(r["hits"]["noop"] for r in rows) / max(1, len(rows)), "inputs": p["inputs"],
                      "gpu": p["gpu"], "seconds": p["seconds"]}, indent=1))
    print(f"smoke: K8-kinds so far ${_spent():.2f}")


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
            raise SystemExit(f"stop: K8-kinds has spent ${_spent():.2f}; the next call's worst case "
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
    print(f"K8-kinds spent ${_spent():.2f}")


@app.local_entrypoint()
def rerun(donor: str, recipient: str):
    """Once, after a ledger line: a pair whose call failed or whose record failed a validity check, on its GPU type.
    Saved beside the first as pair-<d>-<r>-rerun.json, which the reading then uses; the first stays, and the card
    lists why it failed. A second failure stops the check (README, the rules)."""
    t = next(x for x in KC["pairs"] if x["donor"] == donor and x["recipient"] == recipient)
    res = _results()
    first = res / _pair_file(t)
    if (res / _pair_file(t, rerun=True)).exists():
        raise SystemExit("a pair is run again at most once")
    if first.exists() and not KK.pair_validity(KC, t, json.loads(first.read_text())):
        raise SystemExit("this pair's record is valid: only a failed pair is run again")
    if not first.exists() and not list(res.glob(f"pair-{donor}-{recipient}-error-*.json")):
        raise SystemExit("this pair has not been run yet: main runs it")
    if _worst(t["gpu"]) > _left():
        raise SystemExit("stop: the call's worst case would pass a cap")
    p = _get(t, _call(t), time.time(), f"pair-{donor}-{recipient}-rerun")
    if p is not None:
        _save(_pair_file(t, rerun=True), p)
    _card()


@app.local_entrypoint()
def card():
    """The reading from the saved pair files, and results/cards/k8-kinds.json (numbers only)."""
    _card()


def _card() -> None:
    res = _results()
    records, first = {}, {}
    for t in KC["pairs"]:
        name = f"{t['donor']}->{t['recipient']}"
        f, fr = res / _pair_file(t), res / _pair_file(t, rerun=True)
        records[name] = json.loads((fr if fr.exists() else f).read_text()) if (fr.exists() or f.exists()) else None
        if fr.exists():  # the first record of a pair run again, and why it failed
            first[name] = KK.pair_validity(KC, t, json.loads(f.read_text())) if f.exists() else ["the call failed"]
    verdict = KK.assess(KC, records)
    # the question goes in as "description": the card scrub (tests/test_cards_scrub.py) reads "question" as an item field
    out = {"check": KC["check"], "name": KC["name"], "description": KC["question"], "base": KC["base"],
           "kinds": KC["kinds"], "rules": KC["rules"], "decision": KC["decision"], **verdict,
           "run_again": first, "spend_usd": round(_spent(), 4),
           "config_sha256": hashlib.sha256((HERE / "config.yaml").read_bytes()).hexdigest(),
           "code_sha256": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("kinds.py", "app.py")}}
    path = HERE.parent.parent / "results" / "cards" / "k8-kinds.json"
    path.write_text(json.dumps(out, indent=1, default=str))
    shown = ("status", "why", "missing", "meaning") if verdict["status"] != "read" else (
        "status", "outcomes", "line", "meaning", "chance", "comparisons", "span")
    print(json.dumps({k: verdict[k] for k in shown} | {"run_again": first}, indent=1, default=str))
