"""anatta-k8-llama-dl: download meta-llama/Llama-3.1-8B (base) into the anatta-hf-cache volume for step 0b of the
shared-geometry line (ideas entry 128: the one cross-family pair with a published Plato's Key number, Llama-3.1-8B into
Qwen2.5-7B). Approved by Eugene on 1 Dec 2026 (16.06 GB to Modal); the repo is gated and Eugene's account has access.
The token comes from the Modal secret "huggingface" and is never printed. CPU only. Touches only app
anatta-k8-llama-dl and volume anatta-hf-cache. Claude (Opus 5.5) wrote this file, 1 Dec 2026.

  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run lab/explore/downloads/modal_k8_llama_dl.py::plan    # access, sha, size
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run lab/explore/downloads/modal_k8_llama_dl.py::fetch   # download, commit
  PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run lab/explore/downloads/modal_k8_llama_dl.py::verify  # files, bytes, config
"""

import time

import modal

CACHE = "/cache"
HUB = f"{CACHE}/hf/hub"
REPO = "meta-llama/Llama-3.1-8B"
LIMIT_GB = 17.0  # the approved size is 16.06 GB; stop if the plan finds more
ALLOW = ["*.safetensors", "*.safetensors.index.json", "config.json", "generation_config.json", "tokenizer*",
         "special_tokens_map.json"]
IGNORE = ["original/*", "consolidated*"]

image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("transformers==5.21.0", "tokenizers==0.23.3", "huggingface_hub==2.3.0", "hf_xet==1.7.0",
                         "safetensors==0.8.0")
         .env({"HF_HOME": f"{CACHE}/hf", "HF_HUB_DISABLE_TELEMETRY": "1"}))
app = modal.App("anatta-k8-llama-dl", image=image)
vol = modal.Volume.from_name("anatta-hf-cache")
secret = modal.Secret.from_name("huggingface")


def _wanted(name):
    from fnmatch import fnmatch
    return any(fnmatch(name, p) for p in ALLOW) and not any(fnmatch(name, p) for p in IGNORE)


@app.function(timeout=600, secrets=[secret])
def plan_remote():
    from huggingface_hub import HfApi
    t0 = time.time()
    api = HfApi()
    try:
        sha = {b.name: b.target_commit for b in api.list_repo_refs(REPO).branches}["main"]
        info = api.model_info(REPO, revision=sha, files_metadata=True)
    except Exception as e:  # the class name only: never a message that could echo a header
        return {"ok": False, "error": type(e).__name__, "seconds": time.time() - t0}
    files = sorted((s.rfilename, s.size or 0) for s in info.siblings if _wanted(s.rfilename))
    return {"ok": True, "sha": sha, "gated": getattr(info, "gated", None), "files": files,
            "bytes": sum(b for _, b in files), "seconds": time.time() - t0}


@app.function(timeout=3 * 3600, volumes={CACHE: vol}, cpu=4.0, memory=8192, secrets=[secret])
def fetch_remote(sha: str):
    import os
    from huggingface_hub import snapshot_download
    t0 = time.time()
    p = snapshot_download(REPO, revision=sha, cache_dir=HUB, allow_patterns=ALLOW, ignore_patterns=IGNORE,
                          max_workers=8)
    got = os.path.basename(p)
    vol.commit()
    return {"snapshot": got, "ok": got == sha, "seconds": time.time() - t0}


@app.function(timeout=900, volumes={CACHE: vol}, cpu=2.0, memory=4096, secrets=[secret])
def verify_remote(sha: str):
    import os
    from huggingface_hub import HfApi
    from transformers import AutoConfig
    t0 = time.time()
    vol.reload()
    d = f"{HUB}/models--{REPO.replace('/', '--')}/snapshots/{sha}"
    expected = {s.rfilename: s.size for s in HfApi().model_info(REPO, revision=sha, files_metadata=True).siblings
                if _wanted(s.rfilename)}
    missing, badsize, nbytes = [], [], 0
    for f, sz in expected.items():
        fp = os.path.join(d, f)
        if not os.path.exists(fp):
            missing.append(f)
            continue
        n = os.path.getsize(fp)
        nbytes += n
        if sz is not None and n != sz:
            badsize.append(f)
    try:
        c = AutoConfig.from_pretrained(d)
        cfg = f"{type(c).__name__} layers={c.num_hidden_layers} hidden={c.hidden_size}"
    except Exception as e:
        cfg = f"FAIL {type(e).__name__}"
    return {"dir_ok": os.path.isdir(d), "files": len(expected), "missing": missing, "badsize": badsize,
            "bytes": nbytes, "config": cfg, "seconds": time.time() - t0}


def _charge(seconds: float, cores: float, mem_gib: float, label: str) -> float:
    from anatta import spend
    usd = (seconds + 60.0) / 3600.0 * (cores * spend.CPU_USD_PER_CORE_HOUR + mem_gib * spend.MEM_USD_PER_GIB_HOUR)
    spend.add_spend(None, tool="k8", label=label, usd=usd)
    return usd


@app.local_entrypoint()
def plan():
    r = plan_remote.remote()
    _charge(r["seconds"], 0.125, 0.125, "llama-dl-plan")
    if not r["ok"]:
        print(f"NO ACCESS or lookup failed: {r['error']}")
        return
    for f, b in r["files"]:
        print(f"  {f:45s} {b:>14,d}")
    print(f"{REPO} main {r['sha']} gated={r['gated']}: {len(r['files'])} files, {r['bytes'] / 1e9:.2f} GB "
          f"(limit {LIMIT_GB})")


@app.local_entrypoint()
def fetch():
    r = plan_remote.remote()
    if not r["ok"]:
        raise SystemExit(f"stop: no access or lookup failed ({r['error']})")
    if r["bytes"] / 1e9 > LIMIT_GB:
        raise SystemExit(f"stop: {r['bytes'] / 1e9:.2f} GB is more than the approved size")
    f = fetch_remote.remote(r["sha"])
    usd = _charge(f["seconds"], 4.0, 8.0, "llama-dl-fetch")
    print(f"snapshot {f['snapshot']} ok={f['ok']} in {f['seconds']:.0f} s (${usd:.3f})")
    verify()


@app.local_entrypoint()
def verify():
    r = plan_remote.remote()
    if not r["ok"]:
        raise SystemExit(f"stop: no access or lookup failed ({r['error']})")
    v = verify_remote.remote(r["sha"])
    _charge(v["seconds"], 2.0, 4.0, "llama-dl-verify")
    print(f"verify {REPO} {r['sha']}: {v}")
