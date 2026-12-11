"""K8-both on Modal: does a shared map carry people and works under a fuller swap, or with a map found with no paired
facts? README.md has the question, the design and the rules; config.yaml every setting; k8both.py the pure parts. K8
(calibration/k8_platos_key/), K8-kinds (calibration/k8_kinds/) and K8-more (calibration/k8_more/), graded and frozen,
are read and wrapped, never edited: their pure modules and config.yaml files go into the image as they are, and the
helpers below marked "copied" are their app.py's own, unchanged (tests/test_k8_both.py compares them). Identifiable Key
(vendor/, MIT, Yujia Zheng) is copied unchanged and runs only here, on Modal. Claude (Opus 5.5), 10 Dec 2026.

Stages (Modal app anatta-calib-k8-both); this check writes only under /runs/k8-both/ on the anatta-runs volume, and K8's
facts and keys under /runs/k8/ are read, never written:
  k_selftest  CPU: iKey's own example on made-up data (vendor/examples/identifiability.py), the positive control of the
              vendored code: with structure its map is trusted, without it is not.
  k_keys      GPU, one model: every layer's state at the subject's last token for every fact K8 stored a key for, in
              K8's batches; each fact's subject span; the states against K8's stored keys at K8's grid layers.
  k_floor     GPU, one unchanged model, no map: on CounterFact swaps among its recalled facts (no read here swaps a
              CounterFact fact), the masked band self-swap at each band candidate and stride, then at the band and stride
              the rule chooses the no-op and a key that carries nothing; described: the band unmasked, the single swap's
              self-swap; and the decoding loop against K8's generation.
  k_names     GPU, one model: the model writes its own names with iKey's request and sampling (vendor names.write_names),
              every subject of K8's facts left out; kept and ordered as iKey keeps them. Never committed.
  k_ikey      GPU, one pair: each model reads its own names; iKey's map at K8's graded layers and at every written band
              layer pair (iKey's search at one, iKey's sharpening outward from it); maps saved on the volume.
  k_pair      GPU, one pair, on the recipient, on the GPU type K8 graded it on: K8-kinds' swaps read under the single swap
              (K8's stored keys, K8's _swap_hits) and the fuller swap (the every-layer keys, _decode with Imprint's mask),
              through the bigger paired fit, the held-out paired fit and iKey's map, each with its random control, with
              the self-swap and the no-op; under the single swap also K8-kinds' natural fit (the anchor).
Then, on the laptop: each record's agreement with K8-kinds' and K8-more's records swap by swap, the reading by the rules
(k8both.assess) and the card (results/cards/k8-both.json; numbers only). While the status is not 'read', only the
status and why are printed.

Spend: each call returns its seconds and GPU; the laptop charges (seconds + 90 s of start-up) at anatta.spend's rate for
that GPU with 4 cores and 32 GiB (or the cores and memory alone), adds it to the day file (tool k8-both) and to the run's
spend.json. Every launch goes in waves, each only as many calls as the cap less the spend so far allows at their worst
cases (timeout plus 90 s on each call's GPU), so config cost.cap_usd and the day's cap hold whatever happens. Modal's
usage page is the authority.

Usage, from the repo root, with the Modal CLI's venv (anatta is not installed there), in config order's order:
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::selftest
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::keys --models qwen1.5b
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::smoke_floor
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::smoke_names
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::smoke_ikey
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::smoke_pair
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::keys --models qwen7b,qwen14b
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::floors
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::choose
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::names
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::ikey
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::main
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::card
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_both/app.py::rerun --donor D --recipient R
(rerun: once, a pair whose call failed or whose record failed a validity check, after a ledger line.)
Results (outside git): <results_root>/calib/k8-both/.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
if modal.is_local():
    K8DIR = HERE.parent / "k8_platos_key"
    KINDSDIR = HERE.parent / "k8_kinds"
    MOREDIR = HERE.parent / "k8_more"
    for _p in (K8DIR, KINDSDIR, MOREDIR):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    K8_CONFIG = K8DIR / "config.yaml"
    KINDS_CONFIG = KINDSDIR / "config.yaml"
    MORE_CONFIG = MOREDIR / "config.yaml"
else:  # in the container, the image put K8's, K8-kinds' and K8-more's files beside this one
    K8DIR = KINDSDIR = MOREDIR = HERE
    K8_CONFIG = HERE / "k8_config.yaml"
    KINDS_CONFIG = HERE / "kinds_config.yaml"
    MORE_CONFIG = HERE / "more_config.yaml"
VENDOR = HERE / "vendor"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import k8 as K  # noqa: E402  K8's pure parts, frozen
import kinds as KK  # noqa: E402  K8-kinds' pure parts, frozen
import k8more as KM  # noqa: E402  K8-more's pure parts, frozen
import k8both as KB  # noqa: E402


def _load_cfg(path: Path) -> dict:  # copied
    import yaml

    return yaml.safe_load(path.read_text())


CFG = _load_cfg(K8_CONFIG)  # K8's settings: the helpers copied from K8's app.py read them, unchanged
KINDS_CFG = _load_cfg(KINDS_CONFIG)  # K8-kinds' settings: its folds, swap seed and kinds
MORE_CFG = _load_cfg(MORE_CONFIG)  # K8-more's: its CounterFact kinds
KC = _load_cfg(HERE / "config.yaml")  # this check's
KINDS = KINDS_CFG["kinds"]  # config kinds: from_kinds_config
CF_KINDS = MORE_CFG["cf_kinds"]  # config cf_kinds: from_more_config
PINS = {"torch": "2.14.1", "transformers": "5.21.0", "tokenizers": "0.23.3", "safetensors": "0.8.0",
        "numpy": "2.5.4", "PyYAML": "6.0.3", "huggingface_hub": "2.3.0", "accelerate": "1.15.0"}  # copied
IKEY_PINS = {"scipy": "1.16.3"}  # iKey's one further need (its pyproject: scipy >= 1.9, < 1.17)
MV, RV = "/k1", "/runs"
OUT = f"{RV}/k8"  # K8's folder on the volume: its facts and keys, read only
MINE = f"{RV}/k8-both"  # this check's folder: the only place it writes
TAG = CFG["facts"]["tag"]
ENV = {"HF_HOME": f"{MV}/hf", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": "/root"}  # copied
SHIP = {"k8.py": K8DIR / "k8.py", "kinds.py": KINDSDIR / "kinds.py", "k8more.py": MOREDIR / "k8more.py",
        "k8_config.yaml": K8_CONFIG, "kinds_config.yaml": KINDS_CONFIG, "more_config.yaml": MORE_CONFIG,
        "k8both.py": HERE / "k8both.py", "config.yaml": HERE / "config.yaml",
        **{f"vendor/{n}": VENDOR / n for n in KC["vendor"]["sha256"]}}

image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install(*[f"{n}=={v}" for n, v in {**PINS, **IKEY_PINS}.items()]).env(ENV))
if modal.is_local():
    for _name, _path in SHIP.items():
        image = image.add_local_file(str(_path), f"/root/{_name}")
app = modal.App("anatta-calib-k8-both", image=image)
models_vol = modal.Volume.from_name("anatta-calib-prh-k1")
runs_vol = modal.Volume.from_name("anatta-runs")
COST = KC["cost"]
TIMEOUT = COST["timeout_s"]
MEM = int(COST["mem_gib"]) * 1024
READ_ONLY = {MV: models_vol.read_only(), RV: runs_vol.read_only()}
WRITABLE = {MV: models_vol.read_only(), RV: runs_vol}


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


# (end of the helpers copied from K8's app.py; the next one is K8-more's app.py's own, unchanged)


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


# (end of the copied helpers)


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _shipped() -> dict:
    """The sha256 of each file the image shipped beside this one (k8both.shipped_expected says what each must be)."""
    return {n: _sha(p) for n, p in SHIP.items()}


def _all_versions() -> dict:
    import importlib.metadata as md

    return {n: md.version(n) for n in {**PINS, **IKEY_PINS}}


def _mine(rel: str) -> Path:
    """A path under this check's folder on the volume; nothing is ever written anywhere else (K8's /runs/k8/ is read
    only)."""
    r = Path(rel)
    # by the path's text: a mounted volume's folder can resolve to another real path
    if r.is_absolute() or not r.parts or ".." in r.parts:
        raise RuntimeError(f"{rel}: outside {MINE}")
    return Path(MINE) / r


def _ikey_path() -> None:
    """Put the vendored Identifiable Key on the path (it is imported in the container only)."""
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))


def _n_layers(model_key: str) -> int:
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(_snapshot(model_key)).num_hidden_layers


def _plain_greedy(model) -> None:
    """Stop if the model's generation settings would make model.generate (K8's _generate) do more than greedy decoding
    with its end tokens, which the loop here (_decode_texts) does not copy: any logits processor or forced token."""
    gc = model.generation_config
    penalties = ("repetition_penalty", "encoder_repetition_penalty")
    others = ("no_repeat_ngram_size", "encoder_no_repeat_ngram_size", "bad_words_ids", "suppress_tokens",
              "begin_suppress_tokens", "forced_bos_token_id", "forced_eos_token_id", "forced_decoder_ids",
              "min_length", "min_new_tokens", "sequence_bias", "renormalize_logits",
              "exponential_decay_length_penalty", "watermarking_config")
    bad = [k for k in penalties if getattr(gc, k, None) not in (None, 1, 1.0)]
    bad += [k for k in others if getattr(gc, k, None) not in (None, 0, False, [], {})]
    if bad:
        raise RuntimeError(f"generation settings beyond greedy decoding: {bad}")


def _positions(pad):
    """Rotary positions as K8's generation gives them (the attention mask's running count less one; 1 on padding),
    computed before any token is hidden, so hiding a token never moves another's position (Imprint's mask)."""
    pos = pad.long().cumsum(-1) - 1
    pos.masked_fill_(pad == 0, 1)
    return pos


def _spans(tok, facts: list[dict], ids) -> dict[int, tuple[int, int]]:
    """Each fact's subject span in its prompt, (first, last) token, from the tokenizer's character offsets
    (k8both.subject_span); the last must be K8's subject token (_subject_index), else the run stops."""
    out = {}
    for i in sorted(set(ids)):
        f = facts[i]
        enc = tok(f["prompt"], return_offsets_mapping=True)
        sp = KB.subject_span(enc["offset_mapping"], *KB.subject_chars(f))
        k8i = _subject_index(tok, f)
        if sp is None or k8i is None or sp[1] != k8i[0]:
            raise RuntimeError(f"fact {i}: the subject span by offsets {sp} is not K8's last token {k8i}")
        out[i] = sp
    return out


def _decode_texts(model, tok, prompts: list[str], new: int, spans: list[tuple[int, int]], writes: dict,
                  hidden: bool, replace_id: int | None = None):
    """One batch, greedy, left-padded, with a loop of this check's own in place of model.generate, so that tokens can be
    hidden (Imprint's mask) without moving any position: the earlier subject tokens of each row (k8both.hide_range on
    its unpadded span) are zeroed in the attention mask for the prompt's pass and every decoding step, and the rotary
    positions are computed first (_positions). writes {layer: [rows, d]}: written over the output of each block at the
    subject's last token during the prompt's pass (the hooks registered by the caller read ctx). The batch's new tokens
    as K8's (_generate's rule, passed in); a row that has given an end token is padded from then on, and the loop stops
    when every row has, as generate does. replace_id (the floor's mask check only): those same tokens' ids replaced by
    this one, hidden or not. Returns the decoded texts, special tokens skipped."""
    import torch

    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    ids, pad = enc["input_ids"].clone(), enc["attention_mask"]
    t = ids.shape[1]
    lens = pad.sum(1).tolist()
    att = pad.clone()
    for j, (n, (first, last)) in enumerate(zip(lens, spans)):
        lo, hi = KB.hide_range(first, last)
        if hi > lo and hidden:
            att[j, t - n + lo:t - n + hi] = 0
        if hi > lo and replace_id is not None:
            ids[j, t - n + lo:t - n + hi] = replace_id
    pos = _positions(pad)
    eos = model.generation_config.eos_token_id
    eos = torch.tensor(eos if isinstance(eos, (list, tuple)) else [eos], device="cuda")
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1].argmax(-1)
        done = torch.isin(nxt, eos)
        steps = [nxt]
        cache, last = out.past_key_values, pos[:, -1]
        for _ in range(new - 1):
            if bool(done.all()):
                break
            att = torch.cat([att, att.new_ones((len(prompts), 1))], 1)
            last = last + 1
            out = model(input_ids=nxt[:, None], attention_mask=att, position_ids=last[:, None],
                        past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            nxt = torch.where(done, torch.full_like(nxt, tok.pad_token_id), out.logits[:, -1].argmax(-1))
            done = done | torch.isin(nxt, eos)
            steps.append(nxt)
    return tok.batch_decode(torch.stack(steps, 1), skip_special_tokens=True)


def _decode(model, tok, facts: list[dict], swaps: list[tuple[int, int]], writes: dict, spans: dict, hidden: bool,
            expect_donor: bool = True, replace_id: int | None = None, texts: bool = False) -> list:
    """For each (recipient fact, donor fact) swap, in K8's batches: writes[layer][row] over the output of each block
    `layer` at the recipient subject's last token during the prompt's pass, the earlier subject tokens hidden or not,
    greedy decoding (_decode_texts), and K8's match against the donor fact's answer (expect_donor) or the recipient's
    own (the no-op). With nothing hidden and one layer written this is K8's _swap_hits (checked on every floor).
    replace_id and texts (the floor's mask check only): the earlier subject tokens' ids replaced, and the continuations
    returned in place of the hits."""
    import torch

    ctx = {}

    def hook_for(layer):
        def hook(mod, args, out):
            h = _out_tensor(out)
            if h.shape[1] == 1:
                return None
            h = h.clone()
            h[ctx["rows"], ctx["pos"]] = ctx["vec"][layer].to(h.dtype)
            return _replace(out, h)
        return hook

    handles = [model.model.layers[layer - 1].register_forward_hook(hook_for(layer)) for layer in writes]
    g, hits = CFG["generation"], []
    b = g["batch"]
    try:
        for s in range(0, len(swaps), b):
            chunk = swaps[s:s + b]
            want = [facts[d if expect_donor else r] for r, d in chunk]
            prompts = [facts[r]["prompt"] for r, _ in chunk]
            lens = [len(x) for x in tok(prompts)["input_ids"]]
            t = max(lens)
            ctx["rows"] = torch.arange(len(chunk), device="cuda")
            ctx["pos"] = torch.tensor([t - n + spans[r][1] for n, (r, _) in zip(lens, chunk)], device="cuda")
            ctx["vec"] = {layer: v[s:s + b] for layer, v in writes.items()}
            longest = max(len(tok(" " + a)["input_ids"]) for w in want for a in _forms(w))
            new = min(g["max_new_tokens_cap"], longest + g["max_new_tokens_extra"])
            got = _decode_texts(model, tok, prompts, new, [spans[r] for r, _ in chunk], writes, hidden, replace_id)
            hits += got if texts else [_match(x, w) for x, w in zip(got, want)]
    finally:
        for h in handles:
            h.remove()
    return hits


def _pct(hits: list[bool]) -> dict:
    return KB._pct(sum(hits), len(hits))


@app.function(cpu=float(COST["cores"]), memory=8192, timeout=TIMEOUT["selftest"])
def k_selftest() -> dict:
    """iKey's own example on made-up data, unchanged (vendor/examples/identifiability.py): two made-up models, a world
    with structure and a shapeless one; its map with no pairs should be trusted in the first and not in the second."""
    import os
    import subprocess

    t0 = time.time()
    env = {**os.environ, "PYTHONPATH": f"{VENDOR}:/root"}
    r = subprocess.run([sys.executable, str(VENDOR / "examples" / "identifiability.py")], capture_output=True,
                       text=True, env=env, cwd=str(VENDOR), timeout=TIMEOUT["selftest"] - 60)
    lines = r.stdout.splitlines()

    def row(start):
        return next((x for x in lines if x.startswith(start)), "")

    s, f = row("a world with structure"), row("a shapeless world")
    return {"returncode": r.returncode, "stdout": lines, "stderr_tail": r.stderr.splitlines()[-5:],
            "structured_trusted": "(trusted)" in s, "shapeless_trusted": "(trusted)" in f,
            "shipped": _shipped(), "versions": _all_versions(), "gpu": None, "seconds": time.time() - t0}


@app.function(gpu=KC["keys"]["gpu"], cpu=float(COST["cores"]), memory=MEM, volumes=WRITABLE, timeout=TIMEOUT["keys"])
def k_keys(model_key: str) -> dict:
    """Every layer's state at the subject's last token, for every fact the model recalls in K8's stored keys: K8's
    extraction's batches (every usable fact sorted by (prompt tokens, id), 64 at a time, left-padded), the prompt's pass
    only, hooks on every block; each fact's subject span; each state against K8's stored key at K8's grid layers.
    Saved to /runs/k8-both/keys_all/<model>.pt."""
    import torch

    t0 = time.time()
    facts = _facts()
    k8k = torch.load(f"{OUT}/{TAG}/keys/{model_key}.pt")
    model, tok = _load(model_key)
    n_layers = model.config.num_hidden_layers
    idx = {f["id"]: _subject_index(tok, f) for f in facts}
    usable = sorted((f for f in facts if idx[f["id"]] is not None), key=lambda f: (idx[f["id"]][1], f["id"]))
    want = set(k8k["ids"])
    ctx, store, got = {}, {}, {}

    def capture(layer):
        def hook(mod, args, out):
            h = _out_tensor(out)
            if h.shape[1] > 1:
                store[layer] = h[ctx["rows"], ctx["pos"]].detach().to("cpu", torch.bfloat16)
        return hook

    handles = [model.model.layers[layer - 1].register_forward_hook(capture(layer)) for layer in range(1, n_layers + 1)]
    b = CFG["generation"]["batch"]
    try:
        for s in range(0, len(usable), b):
            batch = usable[s:s + b]
            enc = tok([f["prompt"] for f in batch], return_tensors="pt", padding=True).to("cuda")
            t = enc["input_ids"].shape[1]
            lens = enc["attention_mask"].sum(1).tolist()
            ctx["pos"] = torch.tensor([t - n + idx[f["id"]][0] for n, f in zip(lens, batch)], device="cuda")
            ctx["rows"] = torch.arange(len(batch), device="cuda")
            with torch.no_grad():
                model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                            position_ids=_positions(enc["attention_mask"]), use_cache=False)
            for j, f in enumerate(batch):
                if f["id"] in want:
                    got[f["id"]] = torch.stack([store[layer][j] for layer in range(1, n_layers + 1)])
    finally:
        for h in handles:
            h.remove()
    ids = [i for i in k8k["ids"] if i in got]
    if len(ids) != len(want):
        raise RuntimeError(f"{len(want) - len(ids)} of K8's stored facts were not found among the usable facts")
    keys = {layer: torch.stack([got[i][layer - 1] for i in ids]) for layer in range(1, n_layers + 1)}
    del got
    spans = _spans(tok, facts, ids)
    row8 = {i: n for n, i in enumerate(k8k["ids"])}
    line = KC["keys"]["cosine"]
    cos, share, below, under_floor = {}, {}, 0, 0
    for layer in k8k["grid"]:
        a = keys[layer].float()
        c = k8k["keys"][layer][[row8[i] for i in ids]].float()
        v = (a * c).sum(1) / (a.norm(dim=1) * c.norm(dim=1)).clamp_min(1e-30)
        cos[layer] = float(v.min())
        share[layer] = float((v < line["line"]).float().mean())
        below += int((v < line["line"]).sum())
        under_floor += int((v < line["floor"]).sum())
    path = _mine(f"keys_all/{model_key}.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model_key, "rev": k8k["rev"], "n_layers": n_layers, "ids": ids,
                "first": [spans[i][0] for i in ids], "last": [spans[i][1] for i in ids], "keys": keys}, path)
    runs_vol.commit()
    return {"model": model_key, "n_layers": n_layers, "hidden": model.config.hidden_size, "facts": len(facts),
            "usable": len(usable), "ids": len(ids), "min_cosine": cos, "below_line": below,
            "under_line_share": share, "under_floor": under_floor, "shipped": _shipped(),
            "subject_tokens": dict(sorted(Counter(min(spans[i][1] - spans[i][0] + 1, 6) for i in ids).items())),
            "sha256": _sha(path), "bytes": path.stat().st_size, "k8_keys_sha256": _sha(f"{OUT}/{TAG}/keys/{model_key}.pt"),
            "versions": _versions(), "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


def _floor_swaps(facts: list[dict], ka: dict, n_swaps: int) -> list[tuple[int, int]]:
    """The floor's swaps: the model's recalled CounterFact facts in K8's stored keys, every split, less those with an
    answer inside the subject (mend 2), by k8.make_swaps (seed config floor.seed)."""
    ids = _kept(facts, [i for i in ka["ids"] if _source(facts[i]) == "counterfact"])
    return K.make_swaps(facts, ids, seed=KC["floor"]["seed"], n_max=n_swaps)


@app.function(gpu=KC["floor"]["gpu"], cpu=float(COST["cores"]), memory=MEM, volumes=READ_ONLY,
              timeout=TIMEOUT["floor"])
def k_floor(model_key: str, n_swaps: int) -> dict:
    """The floor of one unchanged model, before any map is fit and with no donor model (config floor): every read on
    CounterFact swaps among its own recalled facts, with its own every-layer keys. The masked band self-swap at each band
    candidate (stride 1); at the best band, strides 2 and 4; the rule (k8both.choose_fuller); at the chosen band and
    stride, the no-op (its own keys written back, nothing hidden: the write's check) and a key that carries nothing
    (its keys turned by a random rotation about their mean at each layer, hidden), and, described, the no-op hidden,
    the same facts with nothing written, and the band unmasked; the single swap's self-swap at each layer the model
    receives at; the decoding loop against K8's generation (equivalence)."""
    import torch

    t0 = time.time()
    fl = KC["floor"]
    facts = _facts()
    ka = torch.load(_mine(f"keys_all/{model_key}.pt"))
    model, tok = _load(model_key)
    _plain_greedy(model)
    n_layers = ka["n_layers"]
    row = {i: n for n, i in enumerate(ka["ids"])}
    spans = {i: (ka["first"][n], ka["last"][n]) for i, n in row.items()}
    swaps = _floor_swaps(facts, ka, n_swaps)
    donors, recips = [d for _, d in swaps], [r for r, _ in swaps]

    def own(ids, layer):
        return ka["keys"][layer][[row[i] for i in ids]].to("cuda", torch.float32)

    def band_read(layers, hidden=True, keys_of=None, expect_donor=True):
        writes = {layer: (keys_of(layer) if keys_of else own(donors, layer)) for layer in layers}
        return _decode(model, tok, facts, swaps, writes, spans, hidden, expect_donor)

    table = []
    for band in KC["fuller"]["bands"]:
        layers = KB.band_layers(n_layers, band)
        table.append({"band": band, "stride": 1, "layers": layers, **_pct(band_read(layers))})
    best = max([r for r in table], key=lambda r: (r["pct"], -KC["fuller"]["bands"].index(r["band"])))
    for s in KC["fuller"]["strides"]:
        if s == 1:
            continue
        layers = KB.stride_layers(KB.band_layers(n_layers, best["band"]), s)
        table.append({"band": best["band"], "stride": s, "layers": layers, **_pct(band_read(layers))})
    chosen = KB.choose_fuller(table, KC["fuller"]["bands"], KC["fuller"]["stride_tolerance"])
    layers = KB.stride_layers(KB.band_layers(n_layers, chosen["band"]), chosen["stride"])
    dim = ka["keys"][1].shape[1]
    eye = {"mu_a": torch.zeros(dim), "mu_b": torch.zeros(dim), "R": torch.eye(dim), "s": 1.0}
    rot = K.random_map(eye, CFG["control_seed"])["R"].to("cuda")
    floor_ids = sorted(set(donors) | set(recips))

    def nothing(layer):
        mu = own(floor_ids, layer).mean(0)
        return K.apply_map({"mu_a": mu, "mu_b": mu, "R": rot, "s": 1.0}, own(donors, layer))

    # the no-op checks the write, as K8's does: its own keys written back over the band, nothing hidden, judged swap by
    # swap against the same facts with nothing written or hidden, in these batches (amended after the cold read);
    # described beside it, the same keys with the earlier subject tokens hidden (what the mask alone costs)
    noop = band_read(layers, hidden=False, keys_of=lambda lyr: own(recips, lyr), expect_donor=False)
    plain = _decode(model, tok, facts, swaps, {}, spans, hidden=False, expect_donor=False)
    at_chosen = {"noop": _pct(noop), "nothing_written": _pct(plain),
                 "noop_agree": sum(a == b for a, b in zip(noop, plain)) / len(swaps),
                 "noop_hidden": _pct(band_read(layers, keys_of=lambda lyr: own(recips, lyr), expect_donor=False)),
                 "random": _pct(band_read(layers, keys_of=nothing)),
                 "unmasked": _pct(band_read(layers, hidden=False))}
    # the mask check (amended after the cold read): a hidden token must change nothing. The masked band self-swap read
    # twice, the second time with the hidden tokens' ids replaced; and, its positive control, described, the same
    # replacement with nothing hidden and nothing written, which should change many continuations
    mc = fl["mask_check"]
    rid = tok(mc["token"], add_special_tokens=False)["input_ids"]
    if len(rid) != 1:
        raise RuntimeError(f"the mask check's token is {len(rid)} tokens, not one")
    sub = swaps[:mc["n"]]
    some = [j for j, (r, _) in enumerate(sub) if KB.hide_range(*spans[r])[1] > KB.hide_range(*spans[r])[0]]
    w = {layer: own([d for _, d in sub], layer) for layer in layers}

    def same(x, y):
        return sum(x[j] == y[j] for j in some) / len(some) if some else float("nan")

    masked = [_decode(model, tok, facts, sub, w, spans, True, replace_id=r, texts=True) for r in (None, rid[0])]
    seen = [_decode(model, tok, facts, sub, {}, spans, False, expect_donor=False, replace_id=r, texts=True)
            for r in (None, rid[0])]
    mask_check = {"n": len(sub), "hiding": len(some), "token_id": rid[0], "identical": same(*masked),
                  "identical_unmasked_nothing_written": same(*seen)}
    faults = KB.floor_faults(at_chosen["noop_agree"], at_chosen["random"]["pct"], mask_check["identical"],
                             agree_min=fl["noop_agree_min"], random_max=fl["random_max"],
                             identical_min=mc["identical_min"])
    receives = sorted({t["lb"] for t in KC["pairs"] if t["recipient"] == model_key})
    idx = {r: spans[r][1] for r in recips}
    single = {lb: _pct(_swap_hits(model, tok, facts, swaps, lb, own(donors, lb), idx)) for lb in receives}
    # equivalence: the loop with nothing hidden and one layer written, against K8's own reads, swap by swap
    eq = swaps[:fl["equivalence"]["n"]]
    lb0 = receives[0] if receives else 9
    v = own([d for _, d in eq], lb0)
    mine = _decode(model, tok, facts, eq, {lb0: v}, spans, hidden=False)
    k8s = _swap_hits(model, tok, facts, eq, lb0, v, idx)
    same_hits = sum(a == b for a, b in zip(mine, k8s))
    # described: with nothing written, the loop's continuations against K8's generation's, token for token
    same_text, b = 0, CFG["generation"]["batch"]
    for s in range(0, len(eq), b):
        chunk = eq[s:s + b]
        prompts = [facts[r]["prompt"] for r, _ in chunk]
        answers = [a for r, _ in chunk for a in _forms(facts[r])]
        longest = max(len(tok(" " + a)["input_ids"]) for a in answers)
        new = min(CFG["generation"]["max_new_tokens_cap"], longest + CFG["generation"]["max_new_tokens_extra"])
        ctx = {"idx": [spans[r][1] for r, _ in chunk]}
        theirs = _generate(model, tok, prompts, answers, ctx)
        ours = _decode_texts(model, tok, prompts, new, [spans[r] for r, _ in chunk], {}, False)
        same_text += sum(x == y for x, y in zip(theirs, ours))
    return {"model": model_key, "n_layers": n_layers, "swaps": len(swaps), "table": table, "chosen": chosen,
            "layers": layers, "at_chosen": at_chosen, "mask_check": mask_check, "faults": faults, "single": single,
            "equivalence": {"n": len(eq), "layer": lb0, "same_hits": same_hits, "agree": same_hits / max(1, len(eq)),
                            "hits_loop": sum(mine), "hits_k8": sum(k8s), "same_text": same_text},
            "generation_config": {k: v for k, v in model.generation_config.to_dict().items() if not k.startswith("_")},
            "keys_all_sha256": _sha(_mine(f"keys_all/{model_key}.pt")), "versions": _versions(),
            "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


@app.function(gpu=KC["names"]["gpu"], cpu=float(COST["cores"]), memory=MEM, volumes=WRITABLE,
              timeout=TIMEOUT["names"])
def k_names(model_key: str, n_write: int, n_keep: int, tag: str) -> dict:
    """The model writes its own names (vendor names.write_names: iKey's request, start token and sampling), every
    subject of K8's facts passed as iKey's exclusion; then kept as k8both.keep_names keeps them (the norm rule, iKey's
    order, the first n_keep). Saved to /runs/k8-both/<tag>/names/<model>.txt, never printed: counts and sha256 only."""
    import torch

    _ikey_path()
    from identifiable_key import names as N

    t0 = time.time()
    facts = _facts()
    subjects = sorted({f["subject"] for f in facts})
    model, tok = _load(model_key)
    written = N.write_names(tok, model, n=n_write, exclude=subjects, seed=KC["names"]["seed"], log=lambda *_: None)
    kept, dropped = KB.keep_names(written, subjects, n_keep, KC["names"]["seed"])
    path = _mine(f"{tag}/names/{model_key}.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    runs_vol.commit()
    return {"model": model_key, "tag": tag, "asked": n_write, "written": len(written), "dropped_by_norm": dropped,
            "kept": len(kept), "sha256": _sha(path), "versions": _all_versions(),
            "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


def _name_states(model_key: str, names: list[str], layers: list[int]) -> dict:
    """Each name read by the model as K8 loads it: K8's lead, a phrase by iKey's rule (k8both.phrase_of on K8's PopQA
    templates' openings), the name; no start token. The state at the name's last token after each block in `layers`,
    float16, on the GPU, in the names' order. The model is loaded, cut above the highest layer needed (as iKey's
    read_names cuts it), and freed."""
    import torch

    model, tok = _load(model_key)
    top = max(layers)
    model.model.layers = model.model.layers[:top]
    phrase_list = KB.phrases(CFG["facts"]["popqa"]["templates"])
    lead = CFG["facts"]["lead"]
    ids = [tok(lead + KB.phrase_of(n, phrase_list) + n)["input_ids"] for n in names]
    order = sorted(range(len(ids)), key=lambda i: (len(ids[i]), i))
    width = model.config.hidden_size
    out = {layer: torch.empty((len(names), width), dtype=torch.float16, device="cuda") for layer in layers}
    ctx = {}

    def capture(layer):
        def hook(mod, args, o):
            out[layer][ctx["rows"]] = _out_tensor(o)[:, -1].to(torch.float16)
        return hook

    handles = [model.model.layers[layer - 1].register_forward_hook(capture(layer)) for layer in layers]
    b = KC["names"]["read_batch"]
    try:
        for s in range(0, len(order), b):
            rows = order[s:s + b]
            batch = [ids[i] for i in rows]
            n = max(map(len, batch))
            inp = torch.tensor([[tok.pad_token_id] * (n - len(x)) + x for x in batch], device="cuda")
            pad = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in batch], device="cuda")
            ctx["rows"] = torch.tensor(rows, device="cuda")
            with torch.no_grad():
                model.model(input_ids=inp, attention_mask=pad, position_ids=_positions(pad), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    del model
    torch.cuda.empty_cache()
    for layer, x in out.items():
        if not bool(torch.isfinite(x.float().sum(1)).all()):
            raise RuntimeError(f"{model_key}: a name state at layer {layer} is not finite in float16")
    return out


def _clouds(a, b, n_fit: int):
    """iKey's own preparation in align.align, its lines copied: each model's states loaded (float16 on the GPU), its
    outliers (3 times the typical norm) dropped, 10,000 (A) and 20,000 (B) held-out states, the centres and the scale."""
    from identifiable_key import refine as rf
    from identifiable_key.align import _load as ik_load

    fit_a, fit_b = ik_load(a, 0, n_fit), ik_load(b, 0, n_fit)
    (ma, ta), (mb, tb) = rf.typical_norm(fit_a), rf.typical_norm(fit_b)

    def held(x, m, t, n):
        h = ik_load(x, n_fit, n_fit + n).float()
        return h[(h - m).norm(dim=1) < 3 * t]

    xa, xb = fit_a[rf.centred_norms(fit_a, ma) < 3 * ta], fit_b[rf.centred_norms(fit_b, mb) < 3 * tb]
    del fit_a, fit_b
    full = rf.Clouds(xa, xb, held(a, ma, ta, 10_000), held(b, mb, tb, 20_000))
    ca, cb = rf.mean(full.xa), rf.mean(full.xb)

    def rms(x, c):
        return float((rf.centred_norms(x, c) ** 2).mean().sqrt())

    return full, ca, cb, rms(full.xb, cb) / rms(full.xa, ca)


def _ikey_fit(a, b, n_fit: int, start: dict | None) -> dict:
    """iKey's map from states a (donor) to b (recipient), numpy float16 arrays in iKey's order. start None: iKey's own
    search (align.align). Else iKey's own sharpening started from start's rotation (config ikey.band): the centres and
    scale of this layer pair's clouds, refine.refine with FINE, max_rounds 10, patience 2; the start kept if no round
    beats it. Returns the map (R float16, as iKey saves it), its score, route, held-out rate and seconds, with iKey's
    own progress lines (config ikey.log: numbers and error messages only) and the count of rounds refine stopped on an
    error."""
    import contextlib
    import io

    import numpy as np
    import torch

    _ikey_path()
    from identifiable_key import align as search  # the package's own entry point: a function (its __init__ rebinds
    from identifiable_key import refine as rf     # the name `align` from the module align.py to the function)

    t0 = time.time()

    def logged(lines):
        return {"log": lines[-200:], "stopped": sum(" stopped: " in x or " failed: " in x for x in lines)}

    if start is None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):  # align's verbose log prints its lines; refine's go through it
            m = search(a, b, n_fit=n_fit, seeds=tuple(KC["ikey"]["seeds"]), verbose=True)
        return {"R": m.R.astype(np.float16), "centre_a": m.centre_a.astype(np.float32),
                "centre_b": m.centre_b.astype(np.float32), "scale": float(m.scale), "score": float(m.score),
                "route": f"search ({m.info.get('route')})", "found_rate": float(m.info.get("found_rate", float("nan"))),
                "kept": list(m.info.get("kept", [])), **logged(buf.getvalue().splitlines()),
                "seconds": time.time() - t0}
    full, ca, cb, scale = _clouds(a, b, n_fit)
    r0 = torch.as_tensor(np.asarray(start["R"], dtype=np.float32), device=rf.DEVICE)
    st = rf.State(r0, ca, cb, scale, rf.top_axes(full.xa, ca, min(256, full.da)))
    first = (round(rf.found_rate(full, r0, ca, cb), 4), st)
    lines = []
    got = rf.refine(full, st, rf.FINE, max_rounds=10, patience=2, log=lambda *x: lines.append(" ".join(map(str, x))))
    best = got if got[1] is not None and got[0] > first[0] else first
    s = best[1]
    score = round(rf.confidence(full, s.R, s.centre_a, s.centre_b), 4)

    def cpu(x):
        return x.detach().cpu().numpy()

    return {"R": cpu(s.R).astype(np.float16), "centre_a": cpu(s.centre_a).astype(np.float32),
            "centre_b": cpu(s.centre_b).astype(np.float32), "scale": float(s.scale), "score": float(score),
            "route": "sharpened" if best is got else "start kept", "found_rate": float(best[0]),
            "kept": [full.na, full.nb], **logged(lines), "seconds": time.time() - t0}


@app.function(gpu=KC["ikey"]["gpu"], cpu=float(COST["cores"]), memory=MEM, volumes=WRITABLE, timeout=TIMEOUT["ikey"])
def k_ikey(donor: str, recipient: str, la: int, lb: int, band_lb: list[int], tag: str, n_fit: int) -> dict:
    """iKey's maps for one pair (config ikey): each model reads its own names (_name_states) at the layers needed; at
    K8's graded layers (la, lb), iKey's search; at the written band's layer pairs (band_lb on the recipient, each with
    the donor layer at the same proportional depth), iKey's search at the one nearest lb, then iKey's sharpening outward
    from it, then iKey's search again at up to max_fallbacks layer pairs still under the trust line. Saved to
    /runs/k8-both/<tag>/ikey/<donor>-<recipient>.pt; returns each map's score, route, held-out rate and seconds."""
    import torch

    t0 = time.time()
    runs_vol.reload()
    names = {m: _mine(f"{tag}/names/{m}.txt").read_text(encoding="utf-8").splitlines() for m in {donor, recipient}}
    n_a, n_b = _n_layers(donor), _n_layers(recipient)
    band = [(KB.donor_layer(lyr, n_a, n_b), lyr) for lyr in band_lb]
    pairs = [(la, lb)] + [p for p in band if p != (la, lb)]
    xd = _name_states(donor, names[donor], sorted({a for a, _ in pairs}))
    xr = _name_states(recipient, names[recipient], sorted({b for _, b in pairs}))
    n = min(n_fit, min(len(names[donor]), len(names[recipient])) - 20_000)

    def host(x):
        return x.cpu().numpy()

    maps, log = {}, []

    def fit(p, start=None):
        maps[p] = _ikey_fit(host(xd[p[0]]), host(xr[p[1]]), n, start)
        log.append({"la": p[0], "lb": p[1], **{k: v for k, v in maps[p].items() if k not in ("R", "centre_a",
                                                                                              "centre_b")}})

    fit((la, lb))
    if band:
        k = min(range(len(band)), key=lambda i: (abs(band[i][1] - lb), band[i][1]))
        if band[k] not in maps:
            fit(band[k])
        for j in range(k - 1, -1, -1):
            if band[j] not in maps:
                fit(band[j], maps[band[j + 1]])
        for j in range(k + 1, len(band)):
            if band[j] not in maps:
                fit(band[j], maps[band[j - 1]])
        low = sorted((maps[p]["score"], p) for p in band
                     if maps[p]["route"] in ("sharpened", "start kept") and maps[p]["score"] < KC["ikey"]["trust"])
        for _, p in low[:KC["ikey"]["max_fallbacks"]]:
            warm = maps[p]
            fit(p)
            log[-1]["fallback_from"] = warm["score"]
            if warm["score"] >= maps[p]["score"]:
                maps[p] = warm
    path = _mine(f"{tag}/ikey/{donor}-{recipient}.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"donor": donor, "recipient": recipient, "n_fit": n, "maps": maps,
                "names_sha256": {m: _sha(_mine(f"{tag}/names/{m}.txt")) for m in names}}, path)
    runs_vol.commit()
    return {"donor": donor, "recipient": recipient, "la": la, "lb": lb, "band": band, "tag": tag, "n_fit": n,
            "scores": {f"{a}->{b}": {k: v for k, v in m.items() if k not in ("R", "centre_a", "centre_b")}
                       for (a, b), m in maps.items()},
            "log": log, "sha256": _sha(path), "names_sha256": {m: _sha(_mine(f"{tag}/names/{m}.txt")) for m in names},
            "versions": _all_versions(), "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


def _fuller_for(recipient: str, n_layers: int, tag: str) -> dict:
    """The fuller swap read into a recipient: the smokes' band (config smoke.fuller), or the floors' choice (config
    fuller.chosen, k8both.expected_fuller)."""
    if tag == "smoke":
        f = KC["smoke"]["fuller"]
        return {"read": True, "band": list(f["band"]), "stride": f["stride"],
                "layers": KB.stride_layers(KB.band_layers(n_layers, f["band"]), f["stride"])}
    return KB.expected_fuller(KC, recipient, n_layers)


@app.function(gpu="L40S", cpu=float(COST["cores"]), memory=MEM, volumes=READ_ONLY, timeout=TIMEOUT["pair"])
def k_pair(donor: str, recipient: str, la: int, lb: int, n_limit: int | None = None, tag: str = "main") -> dict:
    """One pair, on the recipient (config maps, swaps, reads). K8-kinds' swaps (a run stops before any read if they are
    not K8-kinds', or on an out-of-sample fault). Single swap, at K8's graded layers from K8's stored keys, read by K8's
    _swap_hits: K8-kinds' natural fit, the bigger fit (per fold), the held-out fit (per kind), iKey's map, each map's
    random control, the self-swap and the no-op. Fuller swap, when the floors' rule reads it into the recipient: at each
    written band layer (and the donor layer at the same depth), from the every-layer keys, the same three maps fit
    there and their controls and the self-swap, all written over the band at once with the earlier subject tokens
    hidden (_decode), and the no-op, written over the band with nothing hidden (the write's check). n_limit (the smoke
    only) keeps a seeded sample of that many swaps."""
    import torch

    t0 = time.time()
    seed = CFG["control_seed"]
    facts = _facts()
    kd = torch.load(f"{OUT}/{TAG}/keys/{donor}.pt")
    kr = torch.load(f"{OUT}/{TAG}/keys/{recipient}.pt")
    if la not in kd["grid"] or lb not in kr["grid"]:
        raise RuntimeError(f"layers {la}, {lb} are not in the stored grids")
    ad = torch.load(_mine(f"keys_all/{donor}.pt"))
    ar = ad if recipient == donor else torch.load(_mine(f"keys_all/{recipient}.pt"))
    ik = torch.load(_mine(f"{tag}/ikey/{donor}-{recipient}.pt"), weights_only=False)
    model, tok = _load(recipient)
    _plain_greedy(model)
    row_d = {i: n for n, i in enumerate(kd["ids"])}
    row_r = {i: n for n, i in enumerate(kr["ids"])}
    arow_d = {i: n for n, i in enumerate(ad["ids"])}
    arow_r = {i: n for n, i in enumerate(ar["ids"])}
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
    nf = len(more["extra"])
    donors, recips = [d for _, d, _ in swaps], [r for r, _, _ in swaps]
    pairs = [(r, d) for r, d, _ in swaps]
    kinds_read = sorted({kind[d] for d in donors})

    def keys(k, rows, ids, layer):
        return k["keys"][layer][[rows[i] for i in ids]].to("cuda", torch.float32)

    def ikey_map(a, b):
        m = ik["maps"][(a, b)]
        return {"mu_a": torch.as_tensor(m["centre_a"], device="cuda").float(),
                "mu_b": torch.as_tensor(m["centre_b"], device="cuda").float(),
                "R": torch.as_tensor(m["R"], device="cuda").float(), "s": float(m["scale"])}

    def mapped(kd_, rd, kr_, rr, a, b, width, natural):
        """The mapped donor keys at donor layer a and recipient layer b: per fold the bigger fit (and K8-kinds'
        natural fit when asked), per kind the held-out fit, iKey's map, each with its random control."""
        zd = keys(kd_, rd, donors, a)
        names = ("more", "random_more", "held_out", "random_held", "ikey", "random_ikey") + (
            ("natural",) if natural else ())
        vec = {x: torch.full((len(swaps), width), float("nan"), device="cuda") for x in names}
        log = {"scale": {}, "orth_error": {}}
        for f in range(nf):
            at = [j for j, s in enumerate(swaps) if s[2] == f]
            if not at:
                continue
            fits = {"more": more["more_train"][f]} | ({"natural": sets["fold_train"][f]} if natural else {})
            for x, ids in fits.items():
                m = K.fit_map(keys(kd_, rd, ids, a), keys(kr_, rr, ids, b))
                vec[x][at] = K.apply_map(m, zd[at])
                if x == "more":
                    vec["random_more"][at] = K.apply_map(K.random_map(m, seed), zd[at])
                log["scale"][f"{x}/{f}"], log["orth_error"][f"{x}/{f}"] = m["s"], K.orth_error(m["R"])
        for kn in kinds_read:
            at = [j for j, d in enumerate(donors) if kind[d] == kn]
            train = sets["held_train"][kn]
            m = K.fit_map(keys(kd_, rd, train, a), keys(kr_, rr, train, b))
            vec["held_out"][at] = K.apply_map(m, zd[at])
            vec["random_held"][at] = K.apply_map(K.random_map(m, seed), zd[at])
            log["scale"][f"held_out/{kn}"], log["orth_error"][f"held_out/{kn}"] = m["s"], K.orth_error(m["R"])
        mi = ikey_map(a, b)
        vec["ikey"] = K.apply_map(mi, zd)
        vec["random_ikey"] = K.apply_map(K.random_map(mi, seed), zd)
        log["ikey"] = {k: v for k, v in ik["maps"][(a, b)].items() if k not in ("R", "centre_a", "centre_b")}
        if any(bool(torch.isnan(v).any()) for v in vec.values()):
            raise RuntimeError(f"a swap was left without a mapped key at {a}->{b}")
        return vec, log

    hits = {}
    # the single swap: K8's stored keys at K8's graded layers, K8's own reads
    idx_r = {i: _subject_index(tok, facts[i])[0] for i in set(recips)}
    vec, single_log = mapped(kd, row_d, kr, row_r, la, lb, kr["keys"][lb].shape[1], natural=True)
    for x, v in vec.items():
        hits[KB.hit_key("single", x)] = _swap_hits(model, tok, facts, pairs, lb, v, idx_r)
    hits[KB.hit_key("single", "self_swap")] = _swap_hits(model, tok, facts, pairs, lb, keys(kr, row_r, donors, lb),
                                                         idx_r)
    hits[KB.hit_key("single", "noop")] = _swap_hits(model, tok, facts, pairs, lb, keys(kr, row_r, recips, lb), idx_r,
                                                    expect_donor=False)
    del vec
    # the fuller swap: the every-layer keys over the chosen band, the earlier subject tokens hidden
    fz = _fuller_for(recipient, ar["n_layers"], tag)
    band_log = []
    if fz["read"]:
        fz["donor_layers"] = [KB.donor_layer(lyr, ad["n_layers"], ar["n_layers"]) for lyr in fz["layers"]]
        spans = {i: (ar["first"][arow_r[i]], ar["last"][arow_r[i]]) for i in set(recips)}
        if any(spans[i][1] != idx_r[i] for i in spans):
            raise RuntimeError("the every-layer keys' subject tokens are not K8's")
        fz["straddle"] = sum(KB.straddles(facts[i]["prompt"], tok(facts[i]["prompt"], return_offsets_mapping=True)[
            "offset_mapping"], spans[i][0], KB.subject_chars(facts[i])[0]) for i in spans if spans[i][1] > spans[i][0])
        fz["recipients"] = len(spans)
        writes = {}
        for a, b in zip(fz["donor_layers"], fz["layers"]):
            vec, log = mapped(ad, arow_d, ar, arow_r, a, b, ar["keys"][b].shape[1], natural=False)
            vec["self_swap"] = keys(ar, arow_r, donors, b)
            vec["noop"] = keys(ar, arow_r, recips, b)
            for x, v in vec.items():
                writes.setdefault(x, {})[b] = v.to(torch.bfloat16)
            band_log.append({"la": a, "lb": b, **log})
            del vec
        for x, w in writes.items():  # the no-op checks the write, as on the floor: nothing hidden
            hits[KB.hit_key("fuller", x)] = _decode(model, tok, facts, pairs, w, spans, hidden=(x != "noop"),
                                                    expect_donor=(x != "noop"))
        del writes
    rows = [{"r": r, "d": d, "fold": f, "kind": kind[d], "relation": facts[d]["relation"],
             "hits": {k: bool(h[j]) for k, h in hits.items()}} for j, (r, d, f) in enumerate(swaps)]
    inputs = {"facts_sha256": _sha(f"{OUT}/data/{CFG['facts']['file']}"),
              "keys_sha256": {m: _sha(f"{OUT}/{TAG}/keys/{m}.pt") for m in sorted({donor, recipient})},
              "keys_all_sha256": {m: _sha(_mine(f"keys_all/{m}.pt")) for m in sorted({donor, recipient})},
              "ikey_sha256": _sha(_mine(f"{tag}/ikey/{donor}-{recipient}.pt")),
              "revs": {donor: kd["rev"], recipient: kr["rev"]}}
    return {"donor": donor, "recipient": recipient, "la": la, "lb": lb, "n_limit": n_limit, "tag": tag,
            "shipped": _shipped(), "inputs": inputs, "swaps_sha256": sha, "faults": [],
            "counts": {"both": len(sel["both"]), "kept": len(sel["kept"]), "nonval": len(sets["nonval"]),
                       "swaps": len(swaps), "pool": KM.dose(facts, more["pool"], KINDS, CF_KINDS)},
            "fuller": fz, "maps": {"single": single_log, "band": band_log},
            "ikey": {"n_fit": ik["n_fit"], "names_sha256": ik["names_sha256"]},
            "rows": rows, "layers": [kd["n_layers"], kr["n_layers"]], "versions": _all_versions(),
            "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


# ------------------------------------------------------------------------------------------------ on the laptop


def _results() -> Path:
    from anatta import config

    return config.load().results_root / "calib" / "k8-both"


def _rate(gpu: str | None) -> float:
    """Dollars an hour on a GPU type with 4 cores and 32 GiB, or for the cores and memory alone (gpu None)."""
    from anatta import spend

    r = spend.rate_per_hour(KK.gpu_type(gpu or "L40S"), cores=COST["cores"], mem_gib=COST["mem_gib"])
    return r["total"] if gpu else r["cpu_mem"]


def _worst(gpu: str | None, timeout_s: float) -> float:
    """One call's worst case: its timeout plus 90 s of start-up."""
    return (timeout_s + 90.0) / 3600.0 * _rate(gpu)


def _gpu_key(device: str | None, given: str | None) -> str | None:
    """The rate table's name for the device a call reports; a device not of the type given is charged as an H100."""
    if device is None:
        return None
    for k in ("L40S", "H100"):
        if k in str(device).upper():
            return k
    return "H100" if given else None


def _spent() -> float:
    f = _results() / "spend.json"
    return json.loads(f.read_text())["total_usd"] if f.exists() else 0.0


def _left() -> float:
    """What may still be spent: the check's cap and the day's cap, less the spend so far."""
    from anatta import spend

    return min(COST["cap_usd"] - _spent(), spend.daily_cap() - spend.spent_today())


def _charge(seconds: float, gpu: str | None, label: str) -> float:
    from anatta import spend

    usd = (seconds + 90.0) / 3600.0 * _rate(gpu)
    spend.add_spend(None, tool="k8-both", label=label, usd=usd)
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


def _waves(jobs: list[dict]) -> dict:
    """Run jobs ({label, gpu, timeout, spawn: a function that starts the call, file: where its record goes}) in waves,
    each the longest run of jobs, in order, whose worst cases fit what is left; each record saved and charged as it
    arrives; a failure charged at the time since its wave began (at most its timeout) on its GPU, its error saved.
    Returns {label: record or None}."""
    out = {}
    while jobs:
        left, wave = _left(), []
        for j in jobs:
            if sum(_worst(x["gpu"], x["timeout"]) for x in wave) + _worst(j["gpu"], j["timeout"]) > left:
                break
            wave.append(j)
        if not wave:
            raise SystemExit(f"stop: K8-both has spent ${_spent():.2f}; the next call's worst case "
                             f"(${_worst(jobs[0]['gpu'], jobs[0]['timeout']):.2f}) would pass a cap")
        jobs = jobs[len(wave):]
        t0 = time.time()
        calls = [(j, j["spawn"]()) for j in wave]
        for j, c in calls:
            try:
                p = c.get()
            except Exception as e:  # noqa: BLE001  any failure of the call is recorded, charged and shown
                usd = _charge(min(time.time() - t0, j["timeout"]), KK.gpu_type(j["gpu"]) if j["gpu"] else None,
                              f"{j['label']}-failed")
                _save(f"{j['label']}-error-{_stamp()}.json", {"label": j["label"], "error": repr(e)[:2000]})
                print(f"{j['label']}: FAILED ({repr(e)[:300]}); charged ${usd:.2f}")
                out[j["label"]] = None
                continue
            _charge(p["seconds"], _gpu_key(p.get("gpu"), j["gpu"]), j["label"])
            _save(j["file"], p)
            out[j["label"]] = p
            print(f"{j['label']}: done ({p['seconds']:.0f} s, {p.get('gpu')})")
    print(f"K8-both so far ${_spent():.2f}")
    return out


def _models() -> list[str]:
    return sorted({p["donor"] for p in KC["pairs"]} | {p["recipient"] for p in KC["pairs"]})


def _record(name: str) -> dict | None:
    f = _results() / name
    return json.loads(f.read_text()) if f.exists() else None


def _need(names: list[str], what: str) -> list[dict]:
    recs = [_record(n) for n in names]
    if any(r is None for r in recs):
        raise SystemExit(f"stop before {what}: missing {[n for n, r in zip(names, recs) if r is None]}")
    return recs


def _keys_faults() -> dict[str, list[str]]:
    """Each model's keys record against the keys line (k8both.keys_faults; amended after the cold read)."""
    return {m: KB.keys_faults(_record(f"keys-{m}.json"), N_LAYERS[m], KC["keys"]["cosine"]) for m in _models()}


def _keys_ok(what: str) -> None:
    bad = {m: w for m, w in _keys_faults().items() if w}
    if bad:
        raise SystemExit(f"stop before {what}: keys records outside their line or missing: {bad}")


def _choice(r: dict) -> dict:
    """The rule on one floor record, from its own reads (k8both.choose_fuller and floor_faults)."""
    fl = KC["floor"]
    c = KB.choose_fuller(r["table"], KC["fuller"]["bands"], KC["fuller"]["stride_tolerance"])
    faults = KB.floor_faults(r["at_chosen"]["noop_agree"], r["at_chosen"]["random"]["pct"],
                             r["mask_check"]["identical"], agree_min=fl["noop_agree_min"],
                             random_max=fl["random_max"], identical_min=fl["mask_check"]["identical_min"])
    return {"band": c["band"], "stride": c["stride"], "faults": faults}


def _chosen_ok(what: str) -> None:
    """Before names, iKey and the pairs (amended after the cold read): the keys records pass their line; config
    fuller.chosen is written and equals what the rule gives on the floor records, whose keys files are the keys stage's;
    the check pauses on stride 1 and on any floor fault."""
    _keys_ok(what)
    ch = KC["fuller"].get("chosen") or {}
    if any(m not in ch for m in {t["recipient"] for t in KC["pairs"]}):
        raise SystemExit(f"stop before {what}: config fuller.chosen is not written (choose, then commit)")
    for r in _need([f"floor-{m}.json" for m in _models()], what):
        m = r["model"]
        if m in ch and {k: ch[m].get(k) for k in ("band", "stride", "faults")} != _choice(r):
            raise SystemExit(f"stop before {what}: config fuller.chosen for {m} is not what the rule gives on its floor")
        if r.get("keys_all_sha256") != (_record(f"keys-{m}.json") or {}).get("sha256"):
            raise SystemExit(f"stop before {what}: {m}'s floor read keys other than the keys stage's")
    if COST["pause_on_stride_1"] and any(v.get("stride") == 1 and not v.get("faults") for v in ch.values()):
        raise SystemExit(f"stop before {what}: the floors chose stride 1; the check pauses for Eugene's word "
                         "(config cost.pause_on_stride_1)")
    if COST["pause_on_floor_fault"] and any(v.get("faults") for v in ch.values()):
        raise SystemExit(f"stop before {what}: a floor missed a line; the check pauses for Eugene's word "
                         "(config cost.pause_on_floor_fault)")


def _band_lb(recipient: str, n_layers: int, tag: str) -> list[int]:
    f = KB.expected_fuller(KC, recipient, n_layers) if tag == "main" else {
        "read": True, "layers": KB.stride_layers(KB.band_layers(n_layers, KC["smoke"]["fuller"]["band"]),
                                                 KC["smoke"]["fuller"]["stride"])}
    return f["layers"] if f["read"] else []


N_LAYERS = {"qwen1.5b": 28, "qwen7b": 28, "qwen14b": 48}  # K8's stored keys record the same (checked by the keys stage)


@app.local_entrypoint()
def selftest():
    """iKey's own example in the image (CPU): the positive control of the vendored code."""
    p = _waves([{"label": f"selftest-{_stamp()}", "gpu": None, "timeout": TIMEOUT["selftest"],
                 "spawn": lambda: k_selftest.spawn(), "file": f"selftest-{_stamp()}.json"}])
    r = next(iter(p.values()))
    if r:
        print("\n".join(r["stdout"]))
        print(json.dumps({k: r[k] for k in ("returncode", "structured_trusted", "shapeless_trusted")}))


@app.local_entrypoint()
def keys(models: str = "qwen1.5b,qwen7b,qwen14b"):
    """Every layer's keys for the models named (an extraction: no read)."""
    todo = [m for m in models.split(",") if m and _record(f"keys-{m}.json") is None]
    p = _waves([{"label": f"keys-{m}", "gpu": KC["keys"]["gpu"], "timeout": TIMEOUT["keys"],
                 "spawn": (lambda m=m: k_keys.spawn(m)), "file": f"keys-{m}.json"} for m in todo])
    stop = []
    for m, r in p.items():
        if r is None:
            stop.append(f"{m}: the call failed")
            continue
        why = KB.keys_faults(r, N_LAYERS[r["model"]], KC["keys"]["cosine"])
        print(f"{m}: {r['ids']} facts, {r['n_layers']} layers; least cosine with K8's keys by grid layer "
              f"{ {k: round(v, 5) for k, v in r['min_cosine'].items()} }, {r['below_line']} states under the line, "
              f"{r.get('under_floor')} under the floor: {why or 'ok'}; subject tokens {r['subject_tokens']}")
        stop += [f"{m}: {w}" for w in why]
    if stop:
        raise SystemExit("stop: " + "; ".join(stop))


@app.local_entrypoint()
def smoke_floor():
    """Read as nothing: the floor stage on qwen1.5b on config smoke.floor_swaps swaps. Prints the structure, the
    equivalence, the rule's choice with the floor's own lines (the unchanged model alone, no map) and the time."""
    _need(["keys-qwen1.5b.json"], "smoke_floor")
    s = KC["smoke"]
    p = _waves([{"label": "smoke-floor", "gpu": KC["floor"]["gpu"], "timeout": TIMEOUT["floor"],
                 "spawn": lambda: k_floor.spawn(s["model"], s["floor_swaps"]), "file": f"smoke-floor-{_stamp()}.json"}])
    r = p["smoke-floor"]
    if r is None:
        raise SystemExit("stop: the floor smoke failed")
    print(json.dumps({"swaps": r["swaps"], "rows": len(r["table"]), "layers_by_row": [x["layers"] for x in r["table"]],
                      "equivalence": r["equivalence"], "chosen": r["chosen"],
                      "at_chosen": {k: (f"{v['k']}/{v['n']}" if isinstance(v, dict) else round(v, 4))
                                    for k, v in r["at_chosen"].items()},
                      "mask_check": r["mask_check"], "faults": r["faults"], "seconds": r["seconds"]}, indent=1))
    if r["equivalence"]["agree"] < KC["floor"]["equivalence"]["min_agree"]:
        raise SystemExit("stop: the decoding loop does not agree with K8's reads")


@app.local_entrypoint()
def floors():
    """The floors on the three unchanged models (config floor); the rule's choice is shown, and written by choose."""
    _keys_ok("floors")
    todo = [m for m in _models() if _record(f"floor-{m}.json") is None]
    p = _waves([{"label": f"floor-{m}", "gpu": KC["floor"]["gpu"], "timeout": TIMEOUT["floor"],
                 "spawn": (lambda m=m: k_floor.spawn(m, KC["floor"]["n_swaps"])), "file": f"floor-{m}.json"}
                for m in todo])
    for m, r in p.items():
        if r:
            print(f"{r['model']} ({r['swaps']} swaps): masked self-swap by band and stride: "
                  + "; ".join(f"{x['band']} s{x['stride']} {x['pct']:.1f}%" for x in r["table"]))
            print(f"  rule: {r['chosen']}; at it: no-op {r['at_chosen']['noop']['pct']:.1f}% (agrees with nothing "
                  f"written, {r['at_chosen']['nothing_written']['pct']:.1f}%, on {r['at_chosen']['noop_agree']:.3f} of "
                  f"the swaps; hidden {r['at_chosen']['noop_hidden']['pct']:.1f}%), random "
                  f"{r['at_chosen']['random']['pct']:.1f}%, unmasked {r['at_chosen']['unmasked']['pct']:.1f}%; "
                  f"mask check {r['mask_check']}; faults {r['faults']}; single self-swap "
                  f"{({k: round(v['pct'], 1) for k, v in r['single'].items()})}; "
                  f"equivalence {r['equivalence']['agree']:.3f} (text {r['equivalence']['same_text']}/"
                  f"{r['equivalence']['n']})")


@app.local_entrypoint()
def choose():
    """The rule on the three floors (no Modal call): checks each floor's choice against k8both.choose_fuller and
    floor_faults and the equivalence line, saves chosen-<stamp>.json and prints the block for config fuller.chosen."""
    fl = KC["floor"]
    out, stop = {}, []
    _keys_ok("choose")
    for r in _need([f"floor-{m}.json" for m in _models()], "choose"):
        c = _choice(r)
        if c["band"] != r["chosen"]["band"] or c["stride"] != r["chosen"]["stride"] or c["faults"] != r["faults"]:
            stop.append(f"{r['model']}: the laptop's rule {c} differs from the floor's {r['chosen'], r['faults']}")
        if r["equivalence"]["agree"] < fl["equivalence"]["min_agree"]:
            stop.append(f"{r['model']}: the decoding loop agrees with K8's reads on {r['equivalence']['agree']:.3f}")
        out[r["model"]] = c
    _save(f"chosen-{_stamp()}.json", {"chosen": out, "stop": stop})
    if stop:
        raise SystemExit("stop: " + "; ".join(stop))
    print("config fuller.chosen:")
    for m, v in out.items():
        print(f"    {m}: {{band: {v['band']}, stride: {v['stride']}, faults: {v['faults']}}}")
    if any(v["stride"] == 1 and not v["faults"] for v in out.values()) and COST["pause_on_stride_1"]:
        print("stride 1 chosen: the check pauses here for Eugene's word (config cost.pause_on_stride_1)")
    if any(v["faults"] for v in out.values()) and COST["pause_on_floor_fault"]:
        print("a floor missed a line: the check pauses here for Eugene's word (config cost.pause_on_floor_fault)")


@app.local_entrypoint()
def smoke_names():
    """Read as nothing: qwen1.5b writes config smoke.names names (tag smoke). Counts only."""
    s = KC["smoke"]
    p = _waves([{"label": "smoke-names", "gpu": KC["names"]["gpu"], "timeout": TIMEOUT["names"],
                 "spawn": lambda: k_names.spawn(s["model"], s["n_write"], s["names"], "smoke"),
                 "file": f"smoke-names-{_stamp()}.json"}])
    r = p["smoke-names"]
    if r is None:
        raise SystemExit("stop: the names smoke failed")
    print(json.dumps({k: r[k] for k in ("written", "dropped_by_norm", "kept", "seconds")}))


@app.local_entrypoint()
def smoke_ikey():
    """Read as nothing: iKey's maps for qwen1.5b into itself (the smokes' names and band), at layer 9 and the band."""
    s, sp = KC["smoke"], KC["smoke"]["pair"]
    band = _band_lb(sp["recipient"], N_LAYERS[sp["recipient"]], "smoke")
    p = _waves([{"label": "smoke-ikey", "gpu": KC["ikey"]["gpu"], "timeout": TIMEOUT["ikey"],
                 "spawn": lambda: k_ikey.spawn(sp["donor"], sp["recipient"], sp["la"], sp["lb"], band, "smoke",
                                               s["n_fit"]),
                 "file": f"smoke-ikey-{_stamp()}.json"}])
    r = p["smoke-ikey"]
    if r is None:
        raise SystemExit("stop: the iKey smoke failed")
    print(json.dumps({"band": r["band"], "n_fit": r["n_fit"], "scores": r["scores"], "seconds": r["seconds"]},
                     indent=1))


@app.local_entrypoint()
def smoke_pair():
    """Read as nothing: the pair stage end to end on qwen1.5b into itself (not one of the five pairs), on a seeded
    sample of swaps, the smokes' band and maps. Prints the structure and the no-ops only."""
    sp = KC["smoke"]["pair"]
    p = _waves([{"label": "smoke-pair", "gpu": sp["gpu"], "timeout": TIMEOUT["pair"],
                 "spawn": lambda: k_pair.with_options(gpu=sp["gpu"]).spawn(sp["donor"], sp["recipient"], sp["la"],
                                                                           sp["lb"], sp["swaps"], "smoke"),
                 "file": f"smoke-pair-{_stamp()}.json"}])
    r = p["smoke-pair"]
    if r is None:
        raise SystemExit("stop: the pair smoke failed")
    if r:
        rows = r["rows"]
        print(json.dumps({"counts": r["counts"], "fuller": r["fuller"], "reads": sorted(rows[0]["hits"]) if rows else [],
                          "noop": {s: sum(x["hits"][KB.hit_key(s, "noop")] for x in rows) / max(1, len(rows))
                                   for s in KB.SWAPS if rows and KB.hit_key(s, "noop") in rows[0]["hits"]},
                          "band_maps": [{"la": b["la"], "lb": b["lb"], "ikey_score": b["ikey"]["score"]}
                                        for b in r["maps"]["band"]],
                          "inputs": r["inputs"], "gpu": r["gpu"], "seconds": r["seconds"]}, indent=1))


@app.local_entrypoint()
def names():
    """Each of the three models writes its names (config names); counts and sha256 only."""
    _chosen_ok("names")
    nc = KC["names"]
    todo = [m for m in _models() if _record(f"names-{m}.json") is None]
    p = _waves([{"label": f"names-{m}", "gpu": nc["gpu"], "timeout": TIMEOUT["names"],
                 "spawn": (lambda m=m: k_names.spawn(m, nc["n_write"], nc["n_keep"], "main")),
                 "file": f"names-{m}.json"} for m in todo])
    for m, r in p.items():
        if r:
            print(f"{r['model']}: {r['written']} written, {r['dropped_by_norm']} dropped by the norm rule, "
                  f"{r['kept']} kept ({r['seconds']:.0f} s)")


def _ikey_pairs() -> list[dict]:
    """The five pairs in config ikey.order (the first runs alone)."""
    by = {(t["donor"], t["recipient"]): t for t in KC["pairs"]}
    order = [by[tuple(x)] for x in KC["ikey"]["order"]]
    if sorted(map(id, order)) != sorted(map(id, KC["pairs"])):
        raise SystemExit("config ikey.order does not name the five pairs once each")
    return order


def _ikey_name(t: dict) -> str:
    return f"ikey-{t['donor']}-{t['recipient']}"


def _ikey_job(t: dict, timeout: float, retry: bool = False) -> dict:
    n = _ikey_name(t)
    band = _band_lb(t["recipient"], N_LAYERS[t["recipient"]], "main")
    return {"label": n + ("-retry" if retry else ""), "gpu": KC["ikey"]["gpu"], "timeout": timeout, "file": n + ".json",
            "spawn": (lambda: k_ikey.with_options(timeout=int(timeout)).spawn(
                t["donor"], t["recipient"], t["la"], t["lb"], band, "main", KC["ikey"]["n_fit"]))}


def _show_ikey(p: dict) -> None:
    for name, r in p.items():
        if r:
            print(f"{name}: " + "; ".join(f"{k} {v['score']:.3f} ({v['route']}, {v['seconds']:.0f} s, "
                                          f"{v.get('stopped')} stopped)" for k, v in r["scores"].items()))


@app.local_entrypoint()
def ikey(retry: str = ""):
    """iKey's maps for the five pairs (config ikey, as amended after the cold read): the first pair in ikey.order alone;
    then, unless the cost projected from its time would pass the cap (a pause for Eugene), the rest in waves. A pair
    whose call failed is not launched again here: `ikey --retry <donor>-<recipient>` runs it once more, alone, after a
    ledger line, with the longer timeout if the first ended at its timeout; a second failure stops the check."""
    _chosen_ok("ikey")
    _need([f"names-{m}.json" for m in _models()], "ikey")
    res, pairs = _results(), _ikey_pairs()

    def failed(t):
        return sorted(res.glob(f"{_ikey_name(t)}-error-*.json")) + sorted(res.glob(f"{_ikey_name(t)}-retry-error-*.json"))

    if retry:
        t = next((x for x in pairs if f"{x['donor']}-{x['recipient']}" == retry), None)
        if t is None:
            raise SystemExit(f"no pair {retry}")
        started = res / f"{_ikey_name(t)}-retry-started.json"
        if _record(f"{_ikey_name(t)}.json") is not None or not failed(t):
            raise SystemExit("only a pair whose call failed is run again")
        if started.exists():
            raise SystemExit("an iKey pair is run again at most once: a second failure stops the check (config "
                             "ikey.run_again)")
        timed_out = any("timeout" in json.loads(f.read_text())["error"].lower() for f in failed(t))
        timeout = TIMEOUT["ikey_retry"] if timed_out else TIMEOUT["ikey"]
        _save(started.name, {"pair": retry, "timeout": timeout, "at": _stamp()})
        _show_ikey(_waves([_ikey_job(t, timeout, retry=True)]))
        return
    stopped = [_ikey_name(t) for t in pairs if _record(f"{_ikey_name(t)}.json") is None and failed(t)]
    if stopped:
        raise SystemExit(f"stop: {stopped} failed; after a ledger line, `ikey --retry <donor>-<recipient>` runs a pair "
                         "once more (config ikey.run_again)")
    first = pairs[0]
    if _record(f"{_ikey_name(first)}.json") is None:
        p = _waves([_ikey_job(first, TIMEOUT["ikey"])])
        _show_ikey(p)
        if p[_ikey_name(first)] is None:
            raise SystemExit("stop: the first iKey pair failed (config ikey.run_again)")
    r0 = _record(f"{_ikey_name(first)}.json")
    todo = [t for t in pairs[1:] if _record(f"{_ikey_name(t)}.json") is None]

    def size(t):
        return 1 + len(_band_lb(t["recipient"], N_LAYERS[t["recipient"]], "main"))

    per = (r0["seconds"] + 90.0) / 3600.0 * _rate(KC["ikey"]["gpu"]) / size(first)
    projected = _spent() + sum(per * size(t) for t in todo) + COST["pairs_usd_top"]
    print(f"iKey: the first pair took {r0['seconds']:.0f} s; projected total with the rest and the pairs "
          f"${projected:.2f} (cap ${COST['cap_usd']:.2f})")
    if todo and projected > COST["cap_usd"]:
        raise SystemExit("stop: the projection passes the cap; the check pauses for Eugene's word (config "
                         "ikey.run_again)")
    _show_ikey(_waves([_ikey_job(t, TIMEOUT["ikey"]) for t in todo]))


def _pair_file(t: dict, rerun: bool = False) -> str:
    return f"pair-{t['donor']}-{t['recipient']}{'-rerun' if rerun else ''}.json"


def _pair_job(t: dict, rerun: bool = False) -> dict:
    return {"label": f"pair-{t['donor']}-{t['recipient']}{'-rerun' if rerun else ''}", "gpu": t["gpu"],
            "timeout": TIMEOUT["pair"], "file": _pair_file(t, rerun),
            "spawn": lambda: k_pair.with_options(gpu=t["gpu"]).spawn(t["donor"], t["recipient"], t["la"], t["lb"],
                                                                     None, "main")}


@app.local_entrypoint()
def main():
    """The five pairs, each on its GPU type, in waves under the caps, each saved and charged as it arrives; then the
    card. Only pairs with no saved record and no failed call run: a failed pair goes through rerun, once."""
    _chosen_ok("main")
    _need([f"ikey-{t['donor']}-{t['recipient']}.json" for t in KC["pairs"]], "main")
    res = _results()
    todo = [t for t in KC["pairs"] if not (res / _pair_file(t)).exists()
            and not list(res.glob(f"pair-{t['donor']}-{t['recipient']}-error-*.json"))]
    if len(todo) < len(KC["pairs"]):
        print(f"only the pairs not yet run go: {[(t['donor'], t['recipient']) for t in todo]}")
    _waves([_pair_job(t) for t in todo])
    _card()


@app.local_entrypoint()
def rerun(donor: str, recipient: str):
    """Once, after a ledger line: a pair whose call failed or whose record failed a validity check, on its GPU type.
    Saved beside the first as pair-<d>-<r>-rerun.json, which the reading then uses; the first stays, and the card lists
    why it failed. A second failure stops the check (config validity.run_again)."""
    t = next(x for x in KC["pairs"] if x["donor"] == donor and x["recipient"] == recipient)
    res = _results()
    first = res / _pair_file(t)
    started = f"pair-{donor}-{recipient}-rerun-started.json"
    if (res / _pair_file(t, rerun=True)).exists() or (res / started).exists():
        raise SystemExit("a pair is run again at most once")
    if first.exists():
        p0 = json.loads(first.read_text())
        p0["agreement"] = _agreement(p0)
        if not KB.pair_validity(KC, t, p0, _own(), _stages()):
            raise SystemExit("this pair's record is valid: only a failed pair is run again")
    elif not list(res.glob(f"pair-{donor}-{recipient}-error-*.json")):
        raise SystemExit("this pair has not been run yet: main runs it")
    _save(started, {"donor": donor, "recipient": recipient, "at": _stamp()})
    _waves([_pair_job(t, rerun=True)])
    _card()


@app.local_entrypoint()
def card():
    """The reading from the saved pair files, and results/cards/k8-both.json (numbers only)."""
    _card()


def _own() -> dict:
    """This check's k8both.py and config.yaml on the laptop, which the files the image shipped must equal."""
    return {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("k8both.py", "config.yaml")}


def _stages() -> dict:
    """The sha256 the keys, names and iKey stages recorded for their files, and whether each keys record passes its
    line (k8both.pair_validity checks each pair's inputs against these; names and keys_ok added after the cold read)."""
    k = {m: (_record(f"keys-{m}.json") or {}).get("sha256") for m in _models()}
    n = {m: (_record(f"names-{m}.json") or {}).get("sha256") for m in _models()}
    i = {f"{t['donor']}->{t['recipient']}": (_record(f"ikey-{t['donor']}-{t['recipient']}.json") or {}).get("sha256")
         for t in KC["pairs"]}
    return {"keys": k, "names": n, "ikey": i, "keys_ok": {m: not w for m, w in _keys_faults().items()}}


def _agreement(p: dict) -> dict:
    """The single swap's reads that are K8-kinds' or K8-more's own against their records of the same pair, swap by
    swap (k8both.agreement), from their pair files beside this check's results."""
    root = _results().parent
    theirs = {}
    for src in ("k8-kinds", "k8-more"):
        f = root / src / f"pair-{p['donor']}-{p['recipient']}.json"
        theirs[src] = json.loads(f.read_text())["rows"] if f.exists() else None
    return KB.agreement(p.get("rows") or [], theirs["k8-kinds"], theirs["k8-more"])


RAN_NOTE = ("Every stage of this check (keys, floors, names, iKey's maps, the five pairs) ran on app.py with sha256 "
            "82aeae1356d77065b6fe47194d344a5575c3ff11bcd7f199056e198770ee1d3e (commit 4fa0654), with k8both.py and "
            "config.yaml as code_sha256 and config_sha256 give. The app.py that code_sha256 names is this card writer "
            "as changed after the read: it writes validity's 'inputs' as 'inputs_note', which the card scrub test asks "
            "for, and it adds this note. Neither change touches a read or the reading. The first card, written by the "
            "app.py that ran, stays beside the results as card-20261211T023040Z.json.")


def _card() -> None:
    res = _results()
    own, stages = _own(), _stages()
    records, first = {}, {}
    for t in KC["pairs"]:
        name = f"{t['donor']}->{t['recipient']}"
        f, fr = res / _pair_file(t), res / _pair_file(t, rerun=True)
        records[name] = json.loads((fr if fr.exists() else f).read_text()) if (fr.exists() or f.exists()) else None
        if fr.exists():  # the first record of a pair run again, and why it failed
            if f.exists():
                p0 = json.loads(f.read_text())
                p0["agreement"] = _agreement(p0)
                first[name] = KB.pair_validity(KC, t, p0, own, stages)
            else:
                first[name] = ["the call failed"]
        if records[name] is not None:
            records[name]["agreement"] = _agreement(records[name])
    verdict = KB.assess(KC, records, own, stages)
    stage = {"keys": {m: {k: (_record(f"keys-{m}.json") or {}).get(k)
                          for k in ("ids", "min_cosine", "below_line", "under_line_share", "under_floor", "sha256")}
                      for m in _models()},
             "floors": {m: {k: (_record(f"floor-{m}.json") or {}).get(k)
                            for k in ("swaps", "table", "chosen", "at_chosen", "mask_check", "faults", "single",
                                      "equivalence")}
                        for m in _models()},
             "names": {m: {k: (_record(f"names-{m}.json") or {}).get(k) for k in ("written", "dropped_by_norm", "kept",
                                                                                   "sha256")} for m in _models()},
             "ikey": {f"{t['donor']}->{t['recipient']}": {  # iKey's own log lines stay in the stage record
                 lp: {k: v for k, v in s.items() if k != "log"}
                 for lp, s in ((_record(f"ikey-{t['donor']}-{t['recipient']}.json") or {}).get("scores") or {}).items()}
                 for t in KC["pairs"]}}
    # the question goes in as "description", and the design as "method": the card scrub (tests/test_cards_scrub.py)
    # reads "question" as an item field, and long prose only under its note keys. After the read (11 Dec, about 02:34
    # UTC) the scrub also caught validity's "inputs", the config's own prose about what each pair's inputs are checked
    # against (an item-field name, no item): it goes in as "inputs_note". Nothing else in the card changed then; the
    # first card stays beside the results (card-20261211T023040Z.json). After the grade's cold check, the same morning,
    # the card also says which app.py ran the stages (RAN_NOTE).
    method = {k: KC[k] for k in ("maps", "described_maps", "swaps", "fuller", "floor", "keys", "names", "ikey", "reads",
                                 "validity")}
    method["validity"] = {("inputs_note" if k == "inputs" else k): v for k, v in method["validity"].items()}
    out = {"check": KC["check"], "name": KC["name"], "description": KC["question"], "base": KC["base"],
           "vendor": {k: KC["vendor"][k] for k in ("source", "commit", "licence")},
           "method": method,
           "rules": KC["rules"], "decision": KC["decision"], "stages": stage, **verdict, "run_again": first,
           "spend_usd": round(_spent(), 4),
           "config_sha256": hashlib.sha256((HERE / "config.yaml").read_bytes()).hexdigest(),
           "code_sha256": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("k8both.py", "app.py")},
           "provenance_note": RAN_NOTE}
    path = HERE.parent.parent / "results" / "cards" / "k8-both.json"
    path.write_text(json.dumps(out, indent=1, default=str))
    _save(f"card-{_stamp()}.json", out)  # a stamped copy beside the results, never overwritten (added after the cold read)
    shown = ("status", "why", "missing", "meaning") if verdict["status"] != "read" else (
        "status", "primary", "reading", "meaning", "chance", "comparisons")
    print(json.dumps({k: verdict[k] for k in shown} | {"run_again": first}, indent=1, default=str))
