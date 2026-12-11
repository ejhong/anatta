"""k8both.py on small made-up cases, and the check's ties to K8, K8-kinds, K8-more and the vendored Identifiable Key: the
helpers app.py copies are K8's and K8-more's own; the files it builds on and the vendored files have the sha256 the
config records; the pairs, swaps and anchors are K8-kinds' and K8-more's; the vendored code is never imported on the
laptop; Imprint's bands, the stride, the donor layer, the subject span and the hidden tokens; the floor's rule; the
names' phrases and the names kept; the reads, the reading, each record's validity and the verdict's paths. Claude (Opus
5.5) wrote this file, 10 Dec 2026."""

import ast
import copy
import hashlib
import json
import zlib
from pathlib import Path

import k8both as KB
import k8more as KM
import kinds as KK
import pytest
import yaml

CHECK = Path(__file__).resolve().parent.parent
K8DIR = CHECK.parent / "k8_platos_key"
KINDSDIR = CHECK.parent / "k8_kinds"
MOREDIR = CHECK.parent / "k8_more"
REPO = CHECK.parent.parent
KC = yaml.safe_load((CHECK / "config.yaml").read_text())
K8C = yaml.safe_load((K8DIR / "config.yaml").read_text())
KINDS_C = yaml.safe_load((KINDSDIR / "config.yaml").read_text())
MORE_C = yaml.safe_load((MOREDIR / "config.yaml").read_text())

COPIED = ["_load_cfg", "_snapshot", "_load", "_tokenizer", "_counter", "_forms", "_source", "_match", "_kept", "_short",
          "_select", "_versions", "_facts", "_subject_index", "_out_tensor", "_replace", "_generate", "_swap_hits"]
COPIED_VALUES = ["PINS", "ENV", "MV", "RV"]
COPIED_FROM_MORE = ["_sets"]
GPU_NAME = {"L40S": "NVIDIA L40S", "H100": "NVIDIA H100 80GB HBM3"}
MODELS = ("qwen1.5b", "qwen7b", "qwen14b")
N_LAYERS = {"qwen1.5b": 28, "qwen7b": 28, "qwen14b": 48}


def _defs(path: Path) -> tuple[dict, dict]:
    tree = ast.parse(path.read_text())
    funcs = {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    values = {}
    for n in tree.body:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    values[t.id] = ast.dump(n.value)
                elif isinstance(t, ast.Tuple):
                    for i, e in enumerate(t.elts):
                        if isinstance(e, ast.Name) and isinstance(n.value, ast.Tuple):
                            values[e.id] = ast.dump(n.value.elts[i])
    return funcs, values


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ ties to what is frozen


def test_copied_helpers_are_k8s_and_k8_mores_own():
    mine_f, mine_v = _defs(CHECK / "app.py")
    k8_f, k8_v = _defs(K8DIR / "app.py")
    more_f, _ = _defs(MOREDIR / "app.py")
    for name in COPIED:
        assert mine_f[name] == k8_f[name], f"{name} differs from K8's app.py"
    for name in COPIED_VALUES:
        assert mine_v[name] == k8_v[name], f"{name} differs from K8's app.py"
    for name in COPIED_FROM_MORE:
        assert mine_f[name] == more_f[name], f"{name} differs from K8-more's app.py"


def test_base_files_are_as_recorded():
    b = KC["base"]
    assert _sha(REPO / b["k8_config"]) == b["k8_config_sha256"]
    for n, h in b["k8_code_sha256"].items():
        assert _sha(K8DIR / n) == h, n
    assert _sha(REPO / b["kinds_config"]) == b["kinds_config_sha256"]
    for n, h in b["kinds_code_sha256"].items():
        assert _sha(KINDSDIR / n) == h, n
    assert _sha(REPO / b["more_config"]) == b["more_config_sha256"]
    for n, h in b["more_code_sha256"].items():
        assert _sha(MOREDIR / n) == h, n
    assert _sha(REPO / "results" / "cards" / "k8-kinds.json") == b["kinds_card_sha256"]
    assert _sha(REPO / "results" / "cards" / "k8-more.json") == b["more_card_sha256"]
    assert b["facts_sha256"] == KINDS_C["base"]["facts_sha256"] == MORE_C["base"]["facts_sha256"]
    assert b["keys_sha256"] == KINDS_C["base"]["keys_sha256"] == MORE_C["base"]["keys_sha256"]


def test_vendored_files_are_as_recorded_and_licensed():
    v = KC["vendor"]
    for n, h in v["sha256"].items():
        assert _sha(CHECK / "vendor" / n) == h, n
    lic = (CHECK / "vendor" / "LICENSE").read_text()
    assert "MIT License" in lic and "Yujia Zheng" in lic
    notice = (CHECK / "vendor" / "NOTICE.md").read_text()
    assert v["commit"] in notice and "MIT" in notice


def test_vendored_code_is_never_imported_on_the_laptop():
    """iKey runs only on Modal: no module-level import of it in app.py or k8both.py, and none in these tests."""
    for f in ("app.py", "k8both.py", "tests/test_k8_both.py", "tests/conftest.py"):
        tree = ast.parse((CHECK / f).read_text())
        for n in tree.body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in n.names] + [getattr(n, "module", None) or ""]
                assert not any("identifiable_key" in x for x in names), f
    import sys

    assert "identifiable_key" not in sys.modules


def test_pairs_swaps_and_anchors_are_k8_kinds_and_k8_mores():
    mine = [(p["donor"], p["recipient"], p["la"], p["lb"], p["gpu"]) for p in KC["pairs"]]
    assert mine == [(p["donor"], p["recipient"], p["la"], p["lb"], p["gpu"]) for p in KINDS_C["pairs"]]
    assert mine == [(p["donor"], p["recipient"], p["la"], p["lb"], p["gpu"]) for p in MORE_C["pairs"]]
    kc_card = json.loads((REPO / "results" / "cards" / "k8-kinds.json").read_text())
    more_card = json.loads((REPO / "results" / "cards" / "k8-more.json").read_text())
    assert kc_card["status"] == more_card["status"] == "read"
    for p in KC["pairs"]:
        name = f"{p['donor']}->{p['recipient']}"
        gk, gm = kc_card["pairs"][name]["groups"], more_card["pairs"][name]["groups"]
        n = gk["places"]["n"] + gk["primary"]["n"]
        assert p["swaps"] == n == kc_card["pairs"][name]["swaps"] == more_card["pairs"][name]["swaps"]
        for read in ("natural", "held_out", "self_swap"):
            assert p["anchors"][read] == gk["places"]["reads"][read]["k"] + gk["primary"]["reads"][read]["k"], read
        assert p["anchors"]["more"] == gm["places"]["reads"]["more"]["k"] + gm["primary"]["reads"]["more"]["k"]
        more_t = next(t for t in MORE_C["pairs"] if (t["donor"], t["recipient"]) == (p["donor"], p["recipient"]))
        assert p["swaps_sha256"] == more_t["swaps_sha256"]
    assert KC["kinds"] == "from_kinds_config" and KC["cf_kinds"] == "from_more_config"


def test_swap_lists_and_anchors_match_the_records_where_present():
    from anatta import config

    root = config.load().results_root / "calib"
    files = {(p["donor"], p["recipient"]): {s: root / s / f"pair-{p['donor']}-{p['recipient']}.json"
                                            for s in ("k8-kinds", "k8-more")} for p in KC["pairs"]}
    if not all(f.exists() for v in files.values() for f in v.values()):
        pytest.skip("K8-kinds' and K8-more's pair files are not on this machine")
    for p in KC["pairs"]:
        rk = json.loads(files[(p["donor"], p["recipient"])]["k8-kinds"].read_text())["rows"]
        rm = json.loads(files[(p["donor"], p["recipient"])]["k8-more"].read_text())["rows"]
        for rows in (rk, rm):
            assert KM.swaps_sha256([(r["r"], r["d"], r["fold"]) for r in rows]) == p["swaps_sha256"]
            assert len(rows) == p["swaps"]
        for read in ("natural", "held_out", "self_swap"):
            assert sum(r["hits"][read] for r in rk) == p["anchors"][read]
        assert sum(r["hits"]["more"] for r in rm) == p["anchors"]["more"]
        # the agreement on a record that is theirs: every read the same on every swap
        mine = [{"r": a["r"], "d": a["d"], "fold": a["fold"],
                 "hits": {KB.hit_key("single", x): (rk[j] if src == "kinds" else rm[j])["hits"][y]
                          for x, (src, y) in KB.AGREE.items()}} for j, a in enumerate(rk)]
        ag = KB.agreement(mine, rk, rm)
        assert ag["same_swaps"] == {"kinds": True, "more": True}
        assert all(ag[f"{x}_same"] == len(rk) for x in KB.AGREE)


def test_config_lists_match_the_module():
    assert KC["reads"] == {s: list(KB.READS[s]) for s in KB.SWAPS}
    assert set(KC["decision"]["meaning"]) == {"unpaired_and_left_out", "unpaired", "left_out", "in_fit", "none",
                                             "unsettled", "invalid", "incomplete"}
    assert KC["rules"]["retention"] == KINDS_C["rules"]["retention"]
    assert KC["rules"]["min_pairs"] == KINDS_C["rules"]["min_pairs"]
    assert KC["rules"]["chance_max"] == KINDS_C["rules"]["chance_max"]
    assert KC["cost"]["cap_usd"] <= 20.0


def test_chosen_is_the_rules_on_the_floor_records():
    """fuller.chosen was written after the floors (11 Dec), before any name or map: each recipient model's band and
    stride from the config's candidates, no fault; where the floor records are on this machine, exactly what the rule
    gives on them (app._chosen_ok checks the same before every later stage)."""
    from anatta import config

    ch = KC["fuller"]["chosen"]
    assert set(ch) == set(MODELS)
    for v in ch.values():
        assert v["band"] in KC["fuller"]["bands"] and v["stride"] in KC["fuller"]["strides"] and v["faults"] == []
    root = config.load().results_root / "calib" / "k8-both"
    files = {m: root / f"floor-{m}.json" for m in MODELS}
    if not all(f.exists() for f in files.values()):
        pytest.skip("the floor records are not on this machine")
    fl = KC["floor"]
    for m, f in files.items():
        r = json.loads(f.read_text())
        c = KB.choose_fuller(r["table"], KC["fuller"]["bands"], KC["fuller"]["stride_tolerance"])
        faults = KB.floor_faults(r["at_chosen"]["noop_agree"], r["at_chosen"]["random"]["pct"],
                                 r["mask_check"]["identical"], agree_min=fl["noop_agree_min"],
                                 random_max=fl["random_max"], identical_min=fl["mask_check"]["identical_min"])
        assert {"band": c["band"], "stride": c["stride"], "faults": faults} == ch[m], m


def test_amended_settings():
    """The settings the amendment after the cold read (11 Dec) added or changed."""
    order = [tuple(x) for x in KC["ikey"]["order"]]
    assert sorted(order) == sorted((t["donor"], t["recipient"]) for t in KC["pairs"]) and len(set(order)) == 5
    assert order[0] == ("qwen14b", "qwen7b")  # the pair likeliest to fail goes first
    assert KC["validity"]["agreement_min"] == 0.99
    assert KC["floor"]["noop_agree_min"] == 0.97 and "noop_min" not in KC["floor"]
    assert KC["floor"]["mask_check"] == {"n": 256, "token": " the", "identical_min": 0.99}
    assert KC["keys"]["cosine"] == {"line": 0.999, "max_share_under": 0.01, "floor": 0.995}
    assert KC["cost"]["pause_on_floor_fault"] and KC["cost"]["pause_on_stride_1"]
    assert KC["cost"]["timeout_s"]["ikey_retry"] > KC["cost"]["timeout_s"]["ikey"]
    assert "controls" in KC["decision"] and KB.KNOWN == ("single", "more") and KB.CONTROL_MAPS == ("more", "ikey")
    # K8-more graded its own read of the bigger fit on the primary group split, and its places at match: the reason
    # 'none' admits a split there and the reason places are the positive control
    more_card = json.loads((REPO / "results" / "cards" / "k8-more.json").read_text())
    assert more_card["outcomes"]["primary"]["more"] == "split"
    assert more_card["outcomes"]["places"]["more"] == "carries at match"


# ------------------------------------------------------------------------------------------------------------ layers


def test_band_layers_are_imprints_bands():
    want = {28: [(1, 24), (2, 25), (4, 24), (5, 24), (6, 24)], 48: [(1, 41), (3, 43), (6, 41), (8, 41), (10, 41)]}
    for n, ends in want.items():
        for band, (lo, hi) in zip(KC["fuller"]["bands"], ends):
            got = KB.band_layers(n, band)
            assert got == list(range(lo, hi + 1)), (n, band)
            # Imprint's own rule on blocks counted from 0, then + 1
            assert got == [b + 1 for b in range(round((n - 1) * band[0]), round((n - 1) * band[1]) + 1)]
    with pytest.raises(ValueError):
        KB.band_layers(28, [0.9, 0.1])


def test_stride_layers_keep_the_band_ends():
    band = list(range(1, 25))
    assert KB.stride_layers(band, 1) == band
    assert KB.stride_layers(band, 2) == list(range(1, 24, 2)) + [24]
    assert KB.stride_layers(band, 4) == [1, 5, 9, 13, 17, 21, 24]
    assert KB.stride_layers(list(range(6, 25)), 4) == [6, 10, 14, 18, 22, 24]
    assert KB.stride_layers(list(range(5, 25)), 4) == [5, 9, 13, 17, 21, 24]  # 21 + 4 = 25 is past the end: 24 kept
    assert KB.stride_layers([7], 4) == [7]
    for bad in (0, -1):
        with pytest.raises(ValueError):
            KB.stride_layers(band, bad)


def test_donor_layer_at_the_same_depth():
    assert [KB.donor_layer(lb, 28, 28) for lb in range(1, 29)] == list(range(1, 29))
    assert KB.donor_layer(1, 48, 28) == 1 and KB.donor_layer(28, 48, 28) == 48
    assert KB.donor_layer(1, 28, 48) == 1 and KB.donor_layer(48, 28, 48) == 28
    assert KB.donor_layer(9, 48, 28) == round(8 * 47 / 27) + 1 == 15
    seq = [KB.donor_layer(lb, 28, 48) for lb in range(1, 49)]
    assert seq == sorted(seq)  # never goes back


def test_subject_span_and_hidden_tokens():
    prompt = "\nThe father of John Smith is"
    offsets = [(0, 1), (1, 4), (4, 11), (11, 14), (14, 19), (19, 25), (25, 28)]
    fact = {"prompt": prompt, "prefix": "\nThe father of John Smith", "subject": "John Smith"}
    s0, s1 = KB.subject_chars(fact)
    assert prompt[s0:s1] == "John Smith"
    assert KB.subject_span(offsets, s0, s1) == (4, 5)
    assert KB.hide_range(4, 5) == (4, 5)  # one earlier token hidden
    assert KB.hide_range(5, 5) == (5, 5)  # a one-token subject hides nothing
    assert KB.hide_range(0, 3) == (1, 3)  # never the first token
    assert KB.subject_span([(0, 1), (1, 3), (3, 3)], 5, 9) is None
    # a special token's empty offsets never count
    assert KB.subject_span([(0, 0), (0, 4), (4, 9)], 0, 4) == (1, 1)


# ------------------------------------------------------------------------------------------------------------ floor


def _table(stride1, s2, s4, best=None):
    bands = KC["fuller"]["bands"]
    rows = [{"band": b, "stride": 1, "pct": p} for b, p in zip(bands, stride1)]
    b = best if best is not None else bands[max(range(5), key=lambda i: (stride1[i], -i))]
    return rows + [{"band": b, "stride": 2, "pct": s2}, {"band": b, "stride": 4, "pct": s4}]


def test_choose_fuller_rule():
    bands, tol = KC["fuller"]["bands"], KC["fuller"]["stride_tolerance"]
    c = KB.choose_fuller(_table([60, 70, 65, 70, 50], 69, 68), bands, tol)
    assert c["band"] == bands[1] and c["stride"] == 4  # a tie goes to the earlier band; 68 is within 3 of 70
    c = KB.choose_fuller(_table([60, 70, 65, 70, 50], 68, 66.5), bands, tol)
    assert c["stride"] == 2  # 66.5 is more than 3 under 70, 68 is not
    c = KB.choose_fuller(_table([60, 70, 65, 70, 50], 66.9, 66.5), bands, tol)
    assert c["stride"] == 1
    c = KB.choose_fuller(_table([60, 70, 65, 70, 50], 67.0, 67.0), bands, tol)
    assert c["stride"] == 4  # exactly 3 points under is in
    c = KB.choose_fuller(_table([float("nan"), 10, 20, 30, 40], 39, 30, best=bands[4]), bands, tol)
    assert c["band"] == bands[4] and c["stride"] == 2  # a band with no number is never the best
    with pytest.raises(ValueError):
        KB.choose_fuller(_table([60, 70, 65, 70, 50], 69, 68)[1:], bands, tol)


def test_floor_faults():
    f = KC["floor"]
    assert f["random_max"] == KC["rules"]["chance_max"]  # the floor's chance line is the rules' own
    lines = dict(agree_min=f["noop_agree_min"], random_max=f["random_max"],
                 identical_min=f["mask_check"]["identical_min"])
    assert KB.floor_faults(0.98, 2.0, 1.0, **lines) == []
    assert KB.floor_faults(0.97, 5.0, 0.99, **lines) == []
    assert len(KB.floor_faults(0.96, 2.0, 1.0, **lines)) == 1
    assert len(KB.floor_faults(0.99, 5.1, 1.0, **lines)) == 1
    assert len(KB.floor_faults(0.99, 2.0, 0.98, **lines)) == 1
    assert len(KB.floor_faults(float("nan"), float("nan"), float("nan"), **lines)) == 3
    assert len(KB.floor_faults(None, 2.0, None, **lines)) == 2


def test_keys_faults():
    line = KC["keys"]["cosine"]
    ok = {"n_layers": 28, "below_line": 3, "under_line_share": {"9": 0.004, "11": 0.0}, "under_floor": 0}
    assert KB.keys_faults(ok, 28, line) == []
    assert len(KB.keys_faults(ok, 48, line)) == 1
    assert len(KB.keys_faults(dict(ok, under_line_share={"9": 0.011}), 28, line)) == 1
    assert len(KB.keys_faults(dict(ok, under_floor=1), 28, line)) == 1
    assert len(KB.keys_faults(dict(ok, under_line_share={}), 28, line)) == 1  # a missing number is a fault
    # a record from before the amendment (qwen1.5b's) has only the count under the line
    old = {"n_layers": 28, "below_line": 0, "min_cosine": {"9": 0.9993}}
    assert KB.keys_faults(old, 28, line) == []
    assert len(KB.keys_faults(dict(old, below_line=1), 28, line)) == 1
    assert KB.keys_faults(None, 28, line) == ["no record"]


def test_straddles():
    prompt = "\nQ: Who wrote (Moby Dick)?"
    s0 = prompt.index("Moby")
    offsets = [(0, 1), (1, 3), (3, 9), (9, 13), (13, 19), (19, 24), (24, 26)]  # " (Moby" holds the bracket
    assert KB.straddles(prompt, offsets, 4, s0)
    offsets = [(0, 1), (1, 3), (3, 9), (9, 13), (13, 15), (15, 19), (19, 24), (24, 26)]  # " (" then "Moby"
    assert not KB.straddles(prompt, offsets, 5, s0)
    plain = "\nQ: Who wrote Moby Dick?"
    offsets = [(0, 1), (1, 3), (3, 7), (7, 13), (13, 18), (18, 23)]  # " Moby": only a space before the subject
    assert not KB.straddles(plain, offsets, 4, plain.index("Moby"))


def test_expected_fuller():
    kc = copy.deepcopy(KC)
    kc["fuller"]["chosen"] = None  # as before the floors
    with pytest.raises(KeyError):
        KB.expected_fuller(kc, "qwen7b", 28)
    kc["fuller"]["chosen"] = {"qwen7b": {"band": [0.2, 0.85], "stride": 4, "faults": []},
                              "qwen14b": {"band": [0.0, 0.85], "stride": 2, "faults": ["no-op 0.9 under 0.95"]}}
    assert KB.expected_fuller(kc, "qwen7b", 28) == {"read": True, "band": [0.2, 0.85], "stride": 4,
                                                    "layers": [6, 10, 14, 18, 22, 24]}
    assert KB.expected_fuller(kc, "qwen14b", 48) == {"read": False}


# ------------------------------------------------------------------------------------------------------------ names


def test_phrases_and_phrase_of():
    ph = KB.phrases(K8C["facts"]["popqa"]["templates"])
    assert len(ph) == 10 and "" in ph and ph == sorted(ph) and all(p == "" or p.endswith(" ") for p in ph)
    for name in ("Paris", "Anna Karenina", "Johann Sebastian Bach"):
        assert KB.phrase_of(name, ph) == ph[zlib.crc32(name.encode()) % 10]


def test_keep_names():
    import numpy as np

    written = [f"Name {i}" for i in range(50)] + ["The Beatles", "Café Noir", "Paris"]
    subjects = ["beatles", "Cafe noir", "Lyon"]
    kept, dropped = KB.keep_names(written, subjects, 40, 0)
    assert dropped == 2 and len(kept) == 40 and len(set(kept)) == 40
    assert "The Beatles" not in kept and "Café Noir" not in kept
    left = [x for x in written if x not in ("The Beatles", "Café Noir")]
    assert kept == [left[i] for i in np.random.default_rng(22).permutation(len(left))[:40]]
    assert KB.keep_names(written, subjects, 40, 1)[0] != kept  # another seed, another order
    all_kept, _ = KB.keep_names(written, subjects, 10_000, 0)
    assert sorted(all_kept) == sorted(left)


# ------------------------------------------------------------------------------------------------------------ reads


def _row(j, kind, relation, hits):
    return {"r": 2 * j, "d": 2 * j + 1, "fold": j % 5, "kind": kind, "relation": relation, "hits": hits}


DEFAULT = {  # works hits of 100 (self-swap 80) by swap and read, as the made-up records give them by default
    "single": {"natural": 25, "more": 28, "held_out": 6, "ikey": 20, "random_more": 0, "random_held": 0,
               "random_ikey": 0},
    "fuller": {"more": 30, "held_out": 8, "ikey": 22, "random_more": 0, "random_held": 0, "random_ikey": 0}}


def _record(t, kc, *, works=None, places=60, self_k=80, noop=True, fuller_read=True, shift=None, gpu=None, la=None,
            faults=None, n_limit=None, fuller_layers=None):
    """A made-up pair record: 100 place swaps (`places` carried by every map under both swaps, 80 self-swap hits) and
    100 works swaps (DEFAULT's hits, or `works`' in their place; 80 self-swap hits). shift: {'single/<read>': n} adds
    n place hits to a read (to move an anchor)."""
    w = copy.deepcopy(DEFAULT)
    for s, v in (works or {}).items():
        w[s].update(v)
    shift = shift or {}
    rows = []
    for i in range(100):
        h = {}
        for s in KB.SWAPS:
            if s == "fuller" and not fuller_read:
                continue
            for x in KB.READS[s]:
                k = KB.hit_key(s, x)
                if x == "noop":
                    h[k] = noop
                elif x == "self_swap":
                    h[k] = i < self_k + shift.get(k, 0)
                elif x.startswith("random"):
                    h[k] = False
                else:
                    h[k] = i < places + shift.get(k, 0)
        rows.append(_row(i, "places", "pq:capital", h))
    for i in range(100):
        h = {}
        for s in KB.SWAPS:
            if s == "fuller" and not fuller_read:
                continue
            for x in KB.READS[s]:
                k = KB.hit_key(s, x)
                h[k] = noop if x == "noop" else (i < self_k if x == "self_swap" else i < w[s][x])
        rows.append(_row(100 + i, "works", "pq:author", h))
    n_r = N_LAYERS[t["recipient"]]
    fz = KB.expected_fuller(kc, t["recipient"], n_r) if fuller_read else {"read": False}
    if fuller_layers is not None:
        fz = dict(fz, layers=fuller_layers)
    b = kc["base"]
    shipped = KB.shipped_expected(kc, None) | {"k8both.py": "a" * 64, "config.yaml": "b" * 64}
    return {"donor": t["donor"], "recipient": t["recipient"], "la": la or t["la"], "lb": t["lb"], "n_limit": n_limit,
            "rows": rows, "swaps_sha256": KM.swaps_sha256([(r["r"], r["d"], r["fold"]) for r in rows]),
            "layers": [N_LAYERS[t["donor"]], n_r], "fuller": fz, "faults": faults or [],
            "gpu": gpu or GPU_NAME[KK.gpu_type(t["gpu"])], "shipped": shipped,
            "agreement": {"same_swaps": {"kinds": True, "more": True}, "n": len(rows),
                          **{f"{x}_same": len(rows) for x in KB.AGREE}},
            "inputs": {"facts_sha256": b["facts_sha256"], "keys_sha256": b["keys_sha256"],
                       "keys_all_sha256": {m: f"keys-{m}" for m in MODELS},
                       "ikey_sha256": f"ikey-{t['donor']}-{t['recipient']}"},
            "ikey": {"n_fit": 80000, "names_sha256": {m: f"names-{m}" for m in {t["donor"], t["recipient"]}}}}


def _kc(**kw):
    """The config with a fuller swap chosen for every recipient, and each pair's record from K8-kinds and K8-more made
    to fit the made-up records with these settings (200 swaps; the anchors their single-swap hits)."""
    kc = copy.deepcopy(KC)
    kc["fuller"]["chosen"] = {m: {"band": [0.2, 0.85], "stride": 4, "faults": []} for m in MODELS}
    proto = _record(kc["pairs"][0], kc, **{k: v for k, v in kw.items() if k in ("works", "places", "self_k")})
    for t in kc["pairs"]:
        t.update(swaps=200, swaps_sha256=proto["swaps_sha256"],
                 anchors={x: sum(r["hits"][KB.hit_key("single", x)] for r in proto["rows"]) for x in KB.ANCHORS})
    return kc


def _records(kc, **kw):
    return {f"{t['donor']}->{t['recipient']}": _record(t, kc, **kw) for t in kc["pairs"]}


STAGES = {"keys": {m: f"keys-{m}" for m in MODELS}, "names": {m: f"names-{m}" for m in MODELS},
          "ikey": {f"{t['donor']}->{t['recipient']}": f"ikey-{t['donor']}-{t['recipient']}" for t in KC["pairs"]},
          "keys_ok": {m: True for m in MODELS}}


def test_read_pair_by_swap():
    kc = _kc()
    rows = _record(kc["pairs"][0], kc, works={"fuller": {"ikey": 41, "random_ikey": 3}})["rows"]
    g = KB.read_pair(rows, "fuller", min_self=30, n_boot=200, seed=8)
    assert g["primary"]["n"] == 100 and g["primary"]["retention"]["ikey"] == pytest.approx(41 / 80)
    assert g["primary"]["control"]["ikey"] == pytest.approx(3.0) and g["primary"]["readable"]
    assert "natural" not in g["primary"]["retention"] and g["places"]["retention"]["more"] == pytest.approx(60 / 80)
    s = KB.read_pair(rows, "single", min_self=30, n_boot=200, seed=8)
    assert s["primary"]["retention"]["natural"] == pytest.approx(25 / 80)
    assert s["primary"]["retention"]["ikey"] == pytest.approx(20 / 80) and s["people"]["n"] == 0
    unread = _record(kc["pairs"][0], kc, fuller_read=False)["rows"]
    u = KB.read_pair(unread, "fuller", min_self=30, n_boot=50, seed=8)
    assert not u["primary"]["readable"] and not u["primary"]["read"] and u["primary"]["reads"] == {}


NO = "does not carry"
PLACES = {s: {m: "carries at match" for m in KB.MAPS} for s in KB.SWAPS}  # every positive control holds


def _cells(single=None, fuller=None, base=NO):
    out = {s: {m: base for m in KB.MAPS} for s in KB.SWAPS}
    out["single"].update(single or {})
    out["fuller"].update(fuller or {})
    return out


@pytest.mark.parametrize("prim, want", [
    (_cells(), "none"),
    # as amended after the cold read: the single swap's bigger fit is K8-more's own read, graded split
    (_cells(single={"more": "split"}), "none"),
    (_cells(single={"more": "not read"}), "unsettled"),
    (_cells(fuller={"more": "split"}), "unsettled"),
    (_cells(single={"ikey": "carries at near"}, fuller={"more": "split"}), "unpaired"),
    (_cells(fuller={"more": "carries at match", "held_out": "carries at near", "ikey": "split"}), "left_out"),
    (_cells(single={"ikey": "carries at match"}, fuller={"more": "carries at match", "held_out": "carries at near",
                                                         "ikey": "split"}), "unpaired_and_left_out"),
    # the held-out fit carrying where the bigger fit does not is K8-kinds' warning, not left_out
    (_cells(single={"held_out": "carries at near"}), "unsettled"),
    (_cells(single={"more": "carries at near"}), "in_fit"),
    # as amended: a held-out fit carrying anywhere, with the bigger fit carrying under the other swap only, is
    # not in_fit's meaning (no fit without the kind carries)
    (_cells(single={"more": "carries at near"}, fuller={"held_out": "carries at near"}), "unsettled"),
    (_cells(fuller={m: "not read" for m in KB.MAPS}), "unsettled"),
    (_cells(single={"ikey": "chance limited"}), "unsettled"),
])
def test_line_reading(prim, want):
    assert KB.line_reading(prim, PLACES) == want


@pytest.mark.parametrize("swap, m", [(s, m) for s in KB.SWAPS for m in KB.CONTROL_MAPS])
def test_none_needs_every_positive_control(swap, m):
    """As amended after the cold read: 'none' only if the bigger fit and the iKey map each carry places under both
    swaps; a failed control leaves the reading unsettled. The held-out fit has no control of its own."""
    for got in ("does not carry", "split", "not read", "chance limited"):
        places = copy.deepcopy(PLACES)
        places[swap][m] = got
        assert KB.line_reading(_cells(single={"more": "split"}), places) == "unsettled"
        assert not KB.positive_controls(places)[KB.hit_key(swap, m)]
    places = copy.deepcopy(PLACES)
    places[swap]["held_out"] = "does not carry"
    assert KB.line_reading(_cells(), places) == "none"
    places[swap][m] = "carries at near"
    assert KB.line_reading(_cells(), places) == "none"
    # a positive reading needs no control
    places[swap][m] = "does not carry"
    assert KB.line_reading(_cells(single={"ikey": "carries at near"}), places) == "unpaired"


def test_assess_none():
    kc = _kc()
    v = KB.assess(kc, _records(kc), stages=STAGES)
    assert v["status"] == "read" and not v["why"] and not v["missing"]
    assert v["primary"] == {s: {m: "does not carry" for m in KB.MAPS} for s in KB.SWAPS}
    assert v["reading"] == "none" and v["meaning"] == kc["decision"]["meaning"]["none"]
    assert v["outcomes"]["single"]["places"]["more"] == "carries at match"
    assert v["outcomes"]["fuller"]["places"]["ikey"] == "carries at match"
    assert v["controls"] == {KB.hit_key(s, m): True for s in KB.SWAPS for m in KB.CONTROL_MAPS}
    assert not v["comparisons"]["swap_helps_ikey"]["holds"] and v["comparisons"]["swap_helps_ikey"]["pairs"] == 5


@pytest.mark.parametrize("read", ["single/ikey", "fuller/ikey", "fuller/more"])
def test_assess_failed_positive_control_is_unsettled(read):
    """As amended after the cold read: a map that does not carry places under a swap (here 20 of 80, 0.25) leaves a
    negative unsettled, and the card names the control."""
    kc = _kc()
    v = KB.assess(kc, _records(kc, shift={read: -40}), stages=STAGES)
    assert v["status"] == "read" and v["primary"] == {s: {m: "does not carry" for m in KB.MAPS} for s in KB.SWAPS}
    assert v["reading"] == "unsettled" and not v["controls"][read]
    assert sum(not x for x in v["controls"].values()) == 1


def test_assess_unpaired_and_comparisons():
    works = {"fuller": {"ikey": 40}}  # 40 / 80 = 0.50 under the fuller swap, 20 / 80 under the single swap
    kc = _kc(works=works)
    v = KB.assess(kc, _records(kc, works=works), stages=STAGES)
    assert v["primary"]["fuller"]["ikey"] == "carries at match" and v["reading"] == "unpaired"
    assert v["meaning"] == kc["decision"]["meaning"]["unpaired"]
    assert v["comparisons"]["swap_helps_ikey"]["holds"]  # 20 extra hits of 80 a pair, in every pair
    assert v["comparisons"]["ikey_vs_more_fuller"]["holds"]  # 40 against 30
    assert not v["comparisons"]["swap_helps_more"]["holds"]  # 30 against 28
    near = {"fuller": {"ikey": 33}}  # 0.41
    kc = _kc(works=near)
    assert KB.assess(kc, _records(kc, works=near), stages=STAGES)["primary"]["fuller"]["ikey"] == "carries at near"


def test_assess_left_out_needs_the_bigger_fit_too():
    works = {"fuller": {"more": 40, "held_out": 33}}
    kc = _kc(works=works)
    v = KB.assess(kc, _records(kc, works=works), stages=STAGES)
    assert v["reading"] == "left_out"
    works = {"fuller": {"more": 28, "held_out": 33}}  # the held-out fit alone carries: a warning, not a yes
    kc = _kc(works=works)
    assert KB.assess(kc, _records(kc, works=works), stages=STAGES)["reading"] == "unsettled"
    works = {"fuller": {"more": 40, "held_out": 10}}
    kc = _kc(works=works)
    assert KB.assess(kc, _records(kc, works=works), stages=STAGES)["reading"] == "in_fit"


def test_assess_chance_per_map_and_swap():
    works = {"fuller": {"ikey": 40, "random_ikey": 6}}  # the iKey map's own control at 6% of the works swaps
    kc = _kc(works=works)
    v = KB.assess(kc, _records(kc, works=works), stages=STAGES)
    assert v["outcomes"]["fuller"]["primary"]["ikey"] == "chance limited" and v["reading"] == "unsettled"
    assert v["outcomes"]["fuller"]["primary"]["more"] == "does not carry"
    assert v["chance"]["fuller"]["primary"]["pooled"]["random_ikey"] == pytest.approx(6.0)
    works = {"fuller": {"ikey": 40, "random_ikey": 5}}  # 5% is in
    kc = _kc(works=works)
    assert KB.assess(kc, _records(kc, works=works), stages=STAGES)["reading"] == "unpaired"


def test_assess_fuller_not_read_in_one_model():
    kc = _kc()
    kc["fuller"]["chosen"]["qwen1.5b"] = {"band": [0.2, 0.85], "stride": 4, "faults": ["no-op 0.9 under 0.95"]}
    recs = {}
    for t in kc["pairs"]:
        recs[f"{t['donor']}->{t['recipient']}"] = _record(t, kc, fuller_read=t["recipient"] != "qwen1.5b",
                                                         works={"fuller": {"ikey": 40}})
    v = KB.assess(kc, recs, stages=STAGES)
    assert v["status"] == "read"
    # three pairs read the fuller swap (two into qwen1.5b do not): fewer than 4 readable, so 'not read'
    assert v["primary"]["fuller"]["ikey"] == "not read" and v["reading"] == "unsettled"
    assert v["comparisons"]["swap_helps_ikey"]["pairs"] == 3
    # a record that reads the fuller swap into a model whose floor kept it out is invalid, whether it says so or not
    t0 = next(t for t in kc["pairs"] if t["recipient"] == "qwen1.5b")
    name0 = f"{t0['donor']}->{t0['recipient']}"
    silent = _record(t0, kc, fuller_read=True)  # fuller rows, the record's own entry says not read
    assert silent["fuller"] == {"read": False} and KB.swap_read(silent["rows"], "fuller")
    said = _record(t0, kc, fuller_read=True)
    said["fuller"] = {"read": True, "band": [0.2, 0.85], "stride": 4, "layers": [6, 10, 14, 18, 22, 24]}
    for rec in (silent, said):
        bad = dict(recs)
        bad[name0] = rec
        v = KB.assess(kc, bad, stages=STAGES)
        assert v["status"] == "invalid" and "reading" not in v


def test_assess_invalid_and_incomplete_show_nothing_else():
    kc = _kc()
    keys = {"status", "why", "missing", "validity", "meaning"}
    for kw in (dict(noop=False), dict(la=99), dict(gpu="NVIDIA A100"), dict(faults=["x"]), dict(n_limit=64),
               dict(shift={"single/natural": 4}), dict(shift={"single/self_swap": -4}),
               dict(shift={"single/more": 4}), dict(shift={"single/held_out": -4}), dict(fuller_layers=[6, 24])):
        v = KB.assess(kc, _records(kc, **kw), stages=STAGES)
        assert v["status"] == "invalid" and v["why"], kw
        assert set(v) == keys, kw
    assert KB.assess(kc, _records(kc, shift={"single/natural": 3, "single/more": -3}), stages=STAGES)["status"] == "read"
    first = f"{kc['pairs'][0]['donor']}->{kc['pairs'][0]['recipient']}"
    # the fuller swap's no-op alone under its line (0.95): 0.94
    bad = _records(kc)
    for r in bad[first]["rows"][:12]:
        r["hits"]["fuller/noop"] = False
    assert KB.assess(kc, bad, stages=STAGES)["status"] == "invalid"
    ok = _records(kc)
    for r in ok[first]["rows"][:10]:
        r["hits"]["fuller/noop"] = False  # 0.95 is in
    assert KB.assess(kc, ok, stages=STAGES)["status"] == "read"
    bad = _records(kc)
    bad[first]["rows"] = bad[first]["rows"][1:] + bad[first]["rows"][:1]  # out of order, the record's sha kept
    v = KB.assess(kc, bad, stages=STAGES)
    assert v["status"] == "invalid" and any("not K8-kinds'" in w for w in v["why"])
    for read in KB.AGREE:  # the line is 0.99 as amended after the cold read (0.95 as registered)
        bad = _records(kc)
        bad[first]["agreement"][f"{read}_same"] = 197  # 0.985 of 200
        assert KB.assess(kc, bad, stages=STAGES)["status"] == "invalid", read
        ok = _records(kc)
        ok[first]["agreement"][f"{read}_same"] = 198
        assert KB.assess(kc, ok, stages=STAGES)["status"] == "read", read
    for ag in (None, {"same_swaps": {"kinds": True, "more": False}}):
        bad = _records(kc)
        bad[first]["agreement"] = ag
        assert KB.assess(kc, bad, stages=STAGES)["status"] == "invalid"
    for f in ("kinds.py", "k8more.py", "vendor/identifiable_key/align.py", "more_config.yaml"):
        bad = _records(kc)
        bad[first]["shipped"][f] = "0" * 64
        assert KB.assess(kc, bad, stages=STAGES)["status"] == "invalid", f
    own = {"k8both.py": "a" * 64, "config.yaml": "b" * 64}
    assert KB.assess(kc, _records(kc), own, STAGES)["status"] == "read"
    v = KB.assess(kc, _records(kc), own | {"config.yaml": "c" * 64}, STAGES)
    assert v["status"] == "invalid" and len(v["why"]) == 5 and all("config.yaml" in w for w in v["why"])
    for where, val in (("keys_all_sha256", {m: "x" for m in MODELS}), ("ikey_sha256", "x"),
                       ("facts_sha256", "0" * 64)):
        bad = _records(kc)
        bad[first]["inputs"][where] = val
        assert KB.assess(kc, bad, stages=STAGES)["status"] == "invalid", where
    # as amended after the cold read: iKey's maps fit on the names stage's files, and every keys record in its line
    bad = _records(kc)
    bad[first]["ikey"]["names_sha256"] = {m: "x" for m in bad[first]["ikey"]["names_sha256"]}
    assert KB.assess(kc, bad, stages=STAGES)["status"] == "invalid"
    bad = _records(kc)
    del bad[first]["ikey"]
    assert KB.assess(kc, bad, stages=STAGES)["status"] == "invalid"
    for m in MODELS:
        v = KB.assess(kc, _records(kc), stages=dict(STAGES, keys_ok=dict(STAGES["keys_ok"], **{m: False})))
        assert v["status"] == "invalid" and any("keys record" in w for w in v["why"]), m
    assert KB.assess(kc, _records(kc), stages=None)["status"] == "read"  # stages unchecked when not given
    r = _records(kc)
    r[first] = None
    v = KB.assess(kc, r, stages=STAGES)
    assert v["status"] == "incomplete" and len(v["missing"]) == 1 and "outcomes" not in v and "reading" not in v
    kc_none = copy.deepcopy(kc)
    kc_none["fuller"]["chosen"] = None
    v = KB.assess(kc_none, _records(kc), stages=STAGES)
    assert v["status"] == "invalid" and set(v) == keys


def test_agreement():
    rows = [{"r": i, "d": i + 1, "fold": i % 5, "hits": {KB.hit_key("single", x): i % 2 == 0 for x in KB.AGREE}}
            for i in range(10)]
    kinds_rows = [{"r": i, "d": i + 1, "fold": i % 5, "hits": {"natural": i % 2 == 0, "held_out": i % 2 == 0,
                                                              "self_swap": i % 2 == 0, "random_held": i < 3}}
                  for i in range(10)]
    more_rows = [{"r": i, "d": i + 1, "fold": i % 5, "hits": {"more": i % 2 == 0, "random_more": i % 2 == 0}}
                 for i in range(10)]
    ag = KB.agreement(rows, kinds_rows, more_rows)
    assert ag["same_swaps"] == {"kinds": True, "more": True} and ag["n"] == 10
    assert ag["natural_same"] == ag["more_same"] == ag["random_more_same"] == 10
    assert ag["random_held_same"] == 6  # rows 1, 4, 6 and 8 differ (odd and under 3, or even and 3 or more)
    ag = KB.agreement(rows, kinds_rows[::-1], None)
    assert ag["same_swaps"] == {"kinds": False, "more": False} and "natural_same" not in ag


def test_card_scrub_keys():
    """The card's top level carries the question as 'description' and the design as 'method' (the card scrub reads
    'question' as an item field)."""
    src = (CHECK / "app.py").read_text()
    assert '"description": KC["question"]' in src and '"question":' not in src
