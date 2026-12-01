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
  pair     L40S, one donor -> recipient pair, on the recipient: the facts both models recall, split by subject; for each
           (donor layer, recipient layer) in the grid, the map fit on train keys and scored on validation swaps, with
           mutual k-NN beside it; at the best pair of layers, the test swaps under the rotated donor key, the recipient's
           own key for the donor subject (self-swap), a random rotation, a rotation fit on shuffled pairs, and a no-op
           (the recipient's own key written back: the validity check); and the rotation at the layers mutual k-NN picks.
Then, on the laptop, the grade (k8.grade_pair, k8.grade_all) and the card (results/cards/k8.json; numbers only).

Spend: each call returns its own seconds; the laptop charges (seconds + 90 s of start-up) at anatta.spend's rate for an
L40S with 4 cores and 32 GiB (or the CPU rate), adds it to the day file (tool k8) and to the run's spend.json, and checks
before each launch that the run's spend so far plus the launch's worst case (its timeout) stays under config cost.cap_usd
and the day's cap. Modal's usage page is the authority.

Usage, from the repo root, with the Modal CLI's venv (anatta is not installed there):
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::fetch_data
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_platos_key/app.py::smoke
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
    facts = K.build_facts(records, min_answers=fc["min_answers"], max_per_relation=fc["max_per_relation"],
                          seed=fc["seed"])
    (d / "facts.json").write_text(json.dumps(facts))
    runs_vol.commit()
    templates = K.choose_templates(records)
    rels = sorted({r["requested_rewrite"]["relation_id"] for r in records})
    per_rel = {}
    for x in facts:
        p = per_rel.setdefault(x["relation"], {"facts": 0, "answers": set()})
        p["facts"] += 1
        p["answers"].add(x["answer"])
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "records": len(records),
            "relations": len(rels), "templates": templates,
            "dropped_subject_first_only": [r for r in rels if r not in templates],
            "kept": {r: {"facts": v["facts"], "answers": len(v["answers"])} for r, v in sorted(per_rel.items())},
            "facts": len(facts), "facts_sha256": hashlib.sha256((d / "facts.json").read_bytes()).hexdigest(),
            "seconds": time.time() - t0}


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
              timeout=TIMEOUT["pair"])
def pair(donor: str, recipient: str, tag: str, grid_a: list[int] | None = None, grid_b: list[int] | None = None,
         n_val: int | None = None, n_test: int | None = None) -> dict:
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
    both = sorted(set(row_d) & set(row_r))
    split = {i: K.split_of(facts[i]["subject"], fc["split"]) for i in both}
    train = [i for i in both if split[i] == "train"]
    if len(train) > fc["n_train_max"]:
        train = sorted(random.Random(fc["seed"]).sample(train, fc["n_train_max"]))
    val = [i for i in both if split[i] == "val"]
    test = [i for i in both if split[i] == "test"]
    val_swaps = K.make_swaps(facts, val, seed=fc["seed"], n_max=n_val or fc["n_val_swaps"])
    test_swaps = K.make_swaps(facts, test, seed=fc["seed"] + 100, n_max=n_test or fc["n_test_swaps_max"])
    ga, gb = grid_a or kd["grid"], grid_b or kr["grid"]
    idx_r = {i: _subject_index(tok, facts[i])[0] for i in {r for r, _ in val_swaps + test_swaps}}

    def keys(k, rows, ids, layer):
        return k["keys"][layer][[rows[i] for i in ids]].to("cuda", torch.float32)

    ctx = {}

    def run(swaps, layer_b, vecs, expect_donor=True):
        """The share of swaps after which the recipient gives the donor's answer (or, for the no-op, its own)."""
        def hook(mod, args, out):
            h = _out_tensor(out)
            if h.shape[1] == 1:
                return None
            h = h.clone()
            h[ctx["rows"], ctx["pos"]] = ctx["vec"].to(h.dtype)
            return _replace(out, h)

        handle = model.model.layers[layer_b - 1].register_forward_hook(hook)
        hits = []
        b = CFG["generation"]["batch"]
        try:
            for s in range(0, len(swaps), b):
                chunk = swaps[s:s + b]
                ctx["idx"] = [idx_r[r] for r, _ in chunk]
                ctx["vec"] = vecs[s:s + b]
                want = [facts[d if expect_donor else r]["answer"] for r, d in chunk]
                texts = _generate(model, tok, [facts[r]["prompt"] for r, _ in chunk], want, ctx)
                hits += [K.answer_matches(t, a) for t, a in zip(texts, want)]
        finally:
            handle.remove()
        return hits

    def pct(hits):
        k, n = sum(hits), len(hits)
        lo, hi = K.wilson(k, n)
        return {"pct": 100.0 * k / n if n else float("nan"), "k": k, "n": n, "ci": [100 * lo, 100 * hi]}

    val_donors = [d for _, d in val_swaps]
    table, fits = [], {}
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
    mm = K.fit_map(keys(kd, row_d, train, best_mk["la"]), keys(kr, row_r, train, best_mk["lb"]))
    res["mknn_layers_rotated"] = pct(run(test_swaps, best_mk["lb"],
                                         K.apply_map(mm, keys(kd, row_d, donors, best_mk["la"]))))
    return {"donor": donor, "recipient": recipient, "tag": tag, "both": len(both), "train": len(train),
            "val_facts": len(val), "test_facts": len(test), "val_swaps": len(val_swaps), "test_swaps": len(test_swaps),
            "layers_a": kd["n_layers"], "layers_b": kr["n_layers"], "best": best, "best_mknn": best_mk,
            "depth_best": [la / kd["n_layers"], lb / kr["n_layers"]],
            "depth_mknn": [best_mk["la"] / kd["n_layers"], best_mk["lb"] / kr["n_layers"]],
            "scale": m["s"], "test": res, "table": table, "versions": _versions(),
            "gpu": torch.cuda.get_device_name(0), "seconds": time.time() - t0}


# ------------------------------------------------------------------------------------------------ on the laptop


def _rate(gpu: bool) -> float:
    from anatta import spend

    c = CFG["cost"]
    if gpu:
        return spend.rate_per_hour(c["gpu"], cores=c["cores"], mem_gib=c["mem_gib"])["total"]
    return 2 * spend.CPU_USD_PER_CORE_HOUR + 4 * spend.MEM_USD_PER_GIB_HOUR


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


def _charge(seconds: float, gpu: bool, label: str) -> float:
    from anatta import spend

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
    _check(TIMEOUT["fetch"] / 3600 * _rate(False), "fetch")
    s = fetch.remote()
    usd = _charge(s["seconds"], False, "fetch")
    _save("fetch.json", s)
    print(json.dumps({k: v for k, v in s.items() if k != "templates"}, indent=1))
    print(f"fetch: ${usd:.3f}; K8 so far ${_spent():.2f}")


@app.local_entrypoint()
def smoke():
    """Read as nothing: the pipeline on Qwen2.5-1.5B alone (600 facts; a map from the model to itself; a small grid)."""
    _check((TIMEOUT["extract"] + TIMEOUT["pair"]) / 3600 * _rate(True), "smoke")
    e = extract.remote("qwen1.5b", "smoke", 600)
    _charge(e["seconds"], True, "smoke-extract")
    p = pair.remote("qwen1.5b", "qwen1.5b", "smoke", [5, 9], [5, 9], 64, 128)
    _charge(p["seconds"], True, "smoke-pair")
    _save("smoke.json", {"extract": e, "pair": p})
    print(json.dumps({"recalled": e["recalled"], "usable": e["usable"], "facts": e["facts"],
                      "boundary_dropped": e["boundary_dropped"], "pr": e["participation_ratio"],
                      "best": p["best"], "scale": p["scale"], "test": p["test"], "table": p["table"],
                      "seconds": [e["seconds"], p["seconds"]]}, indent=1))
    print(f"K8 so far ${_spent():.2f}")


@app.local_entrypoint()
def main():
    """The graded run: the three models' keys, then the five pairs, then the card."""
    models = sorted({p["donor"] for p in CFG["pairs"]} | {p["recipient"] for p in CFG["pairs"]})
    _check((len(models) * TIMEOUT["extract"] + len(CFG["pairs"]) * TIMEOUT["pair"]) / 3600 * _rate(True), "main")
    for e in extract.starmap([(m, "full") for m in models]):
        _charge(e["seconds"], True, f"extract-{e['model']}")
        _save(f"extract-{e['model']}.json", e)
        print(f"{e['model']}: recalled {e['recalled']} of {e['usable']} usable facts ({e['seconds']:.0f} s)")
    for p in pair.starmap([(p["donor"], p["recipient"], "full") for p in CFG["pairs"]]):
        _charge(p["seconds"], True, f"pair-{p['donor']}-{p['recipient']}")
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
                      "best": p["best"], "best_mknn": p["best_mknn"], "depth_best": p["depth_best"],
                      "depth_mknn": p["depth_mknn"], "scale": p["scale"], "counts": {k: p[k] for k in (
                          "both", "train", "val_facts", "test_facts", "val_swaps", "test_swaps")}}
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
