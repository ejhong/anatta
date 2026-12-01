"""kinds.py on small made-up cases, and the check's ties to K8: the helpers app.py copies are K8's own, the config
matches K8's card and files, every PopQA relation has one kind; the folds, the sets a pair fits on and reads (and the
out-of-sample check, which must find planted leaks), the weights, the weighted fit (K8's map at equal weights; it
follows the weights), the span share, the reads, the outcomes, the line's reading, the comparisons, the span reading,
each record's validity and the verdict's paths. Claude (Opus 5.5) wrote this file, 1 Dec 2026; amended after the
Opus cold read of that day, before any pair was read."""

import ast
import copy
import hashlib
import json
import math
from pathlib import Path

import k8 as K
import kinds as KK
import pytest
import torch
import yaml

CHECK = Path(__file__).resolve().parent.parent
K8DIR = CHECK.parent / "k8_platos_key"
REPO = CHECK.parent.parent
KC = yaml.safe_load((CHECK / "config.yaml").read_text())
K8C = yaml.safe_load((K8DIR / "config.yaml").read_text())

COPIED = ["_load_cfg", "_snapshot", "_load", "_tokenizer", "_counter", "_forms", "_source", "_match", "_kept", "_short",
          "_select", "_versions", "_facts", "_subject_index", "_out_tensor", "_replace", "_generate", "_swap_hits"]
COPIED_VALUES = ["PINS", "ENV", "MV", "RV"]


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


def test_copied_helpers_are_k8s_own():
    mine_f, mine_v = _defs(CHECK / "app.py")
    k8_f, k8_v = _defs(K8DIR / "app.py")
    for name in COPIED:
        assert mine_f[name] == k8_f[name], f"{name} differs from K8's app.py"
    for name in COPIED_VALUES:
        assert mine_v[name] == k8_v[name], f"{name} differs from K8's app.py"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_config_matches_k8_card_and_files():
    b = KC["base"]
    assert _sha(REPO / b["k8_config"]) == b["k8_config_sha256"]
    for n, h in b["k8_code_sha256"].items():
        assert _sha(K8DIR / n) == h
    assert _sha(REPO / b["k8_card"]) == b["k8_card_sha256"]
    card = json.loads((REPO / b["k8_card"]).read_text())
    assert card["data"]["facts_sha256"] == b["facts_sha256"]
    assert [(p["donor"], p["recipient"]) for p in KC["pairs"]] == [(p["donor"], p["recipient"]) for p in K8C["pairs"]]
    for p in KC["pairs"]:
        row = card["pairs"][f"{p['donor']}->{p['recipient']}"]
        assert (p["la"], p["lb"]) == (row["best"]["la"], row["best"]["lb"])
        assert p["k8_rotated"] == [row["test"]["rotated"]["k"], row["test"]["rotated"]["n"]]
        assert p["k8_self_swap"] == [row["test"]["self_swap"]["k"], row["test"]["self_swap"]["n"]]
        assert p["gpu"] in ("L40S", "H100!")
        for m in (p["donor"], p["recipient"]):
            assert row["inputs"]["keys_sha256"][m] == b["keys_sha256"][m]
            assert row["inputs"]["facts_sha256"] == b["facts_sha256"]
    assert KK.gpu_type("H100!") == "H100" and KK.gpu_type("L40S") == "L40S"
    assert set(KC["reads"]) == set(KK.READS) and len(KC["reads"]) == len(KK.READS)


def test_pairs_run_on_k8s_gpu_types():
    """Each pair's GPU type is the one in K8's pair file (local results; skipped where they are absent, as in CI)."""
    try:
        from anatta import config

        folder = config.load().results_root / "calib" / "k8"
    except Exception:  # noqa: BLE001
        pytest.skip("no results folder")
    if not folder.exists():
        pytest.skip("K8's pair files are not on this machine")
    for p in KC["pairs"]:
        rec = json.loads((folder / f"pair-{p['donor']}-{p['recipient']}.json").read_text())
        assert KK.gpu_type(p["gpu"]).upper() in rec["gpu"].upper()


def test_every_popqa_relation_has_one_kind():
    rels = list(K8C["facts"]["popqa"]["templates"])
    assert len(rels) == 16
    for r in rels:
        assert KK.kind_of(r, KC["kinds"]) == KK.kind_of(f"pq:{r}", KC["kinds"])
    assert KK.kind_of("pq:capital", KC["kinds"]) == "places" and KK.kind_of("pq:author", KC["kinds"]) == "works"
    assert KK.kind_of("pq:sport", KC["kinds"]) == "people"
    with pytest.raises(KeyError):
        KK.kind_of("pq:unknown", KC["kinds"])
    with pytest.raises(KeyError):
        KK.kind_of("x", {"a": ["x"], "b": ["x"]})
    assert KK.in_group("places", "places") and not KK.in_group("places", "primary")
    assert KK.in_group("other", "primary") and KK.in_group("works", "works") and not KK.in_group("works", "people")


def test_folds_are_stable_near_even_and_not_k8s_split():
    folds = [KK.fold_of(f"s{i}", 5, "k8-kinds") for i in range(5000)]
    assert folds == [KK.fold_of(f"s{i}", 5, "k8-kinds") for i in range(5000)]
    for f in range(5):
        assert abs(folds.count(f) / 5000 - 0.2) < 0.02
    assert folds != [KK.fold_of(f"s{i}", 5, "other") for i in range(5000)]


def _made_up_facts():
    """Facts with subjects under two kinds, as in PopQA: a team under sport (people) and country (places), an artist
    under genre (works) and occupation (people), a city under two place templates."""
    facts = []

    def add(subject, relation, answer):
        facts.append({"subject": subject, "relation": f"pq:{relation}", "answer": answer, "answers": [answer]})

    for i in range(60):
        add(f"City{i}", "country", f"Land{i % 7}")
        add(f"City{i}", "capital of", f"Realm{i % 5}")
        add(f"Book{i}", "author", f"Writer{i % 9}")
        add(f"Team{i}", "sport", f"Game{i % 4}")
        add(f"Team{i}", "country", f"Land{(i + 3) % 7}")
        add(f"Artist{i}", "genre", f"Style{i % 6}")
        add(f"Artist{i}", "occupation", f"Job{i % 5}")
    split = {i: ("val" if KK.fold_of(f["subject"], 10, "v") == 0 else "train") for i, f in enumerate(facts)}
    return facts, split


def test_build_sets_out_of_sample():
    facts, split = _made_up_facts()
    kept = list(range(len(facts)))
    s = KK.build_sets(facts, kept, split, KC["kinds"], n_folds=5, salt="t", swap_seed=800)
    assert s["nonval"] and all(split[i] != "val" for i in s["nonval"])
    assert len(s["nonval"]) < len(kept)  # the validation split is set aside
    assert s["swaps"] and KK.out_of_sample_faults(facts, s) == []
    for r, d, f in s["swaps"]:
        assert r != d and s["fold"][r] == s["fold"][d] == f and facts[r]["relation"] == facts[d]["relation"]
    for f, train in s["fold_train"].items():
        assert all(s["fold"][i] != f for i in train)
    subj = {k: {facts[i]["subject"] for i in s["nonval"] if s["kind"][i] == k} for k in ("places", "works", "people")}
    for k, train in s["held_train"].items():
        assert all(s["kind"][i] != k and facts[i]["subject"] not in subj[k] for i in train)
    # shared subjects: a team's country fact leaves the people-held-out fit, an artist's occupation the works one,
    # a team's sport and an artist's occupation the places and works ones in turn
    teams_country = sum(1 for i in s["nonval"] if facts[i]["subject"].startswith("Team") and s["kind"][i] == "places")
    artists_occ = sum(1 for i in s["nonval"] if facts[i]["subject"].startswith("Artist") and s["kind"][i] == "people")
    artists_genre = sum(1 for i in s["nonval"] if facts[i]["subject"].startswith("Artist") and s["kind"][i] == "works")
    assert s["held_shared"]["people"] == teams_country + artists_genre
    assert s["held_shared"]["works"] == artists_occ
    for (k, f), cen in s["centre"].items():
        assert all(s["kind"][i] == k and s["fold"][i] != f for i in cen)


def test_out_of_sample_check_finds_planted_leaks():
    facts, split = _made_up_facts()
    s = KK.build_sets(facts, list(range(len(facts))), split, KC["kinds"], n_folds=5, salt="t", swap_seed=800)
    r, d, f = s["swaps"][0]
    k = s["kind"][d]
    for plant in ("fold_train", "held_train", "centre"):
        bad = copy.deepcopy(s)
        if plant == "fold_train":
            bad["fold_train"][f].append(d)
        elif plant == "held_train":
            bad["held_train"][k].append(r)
        else:
            bad["centre"][(k, f)].append(d)
        assert KK.out_of_sample_faults(facts, bad), plant
    # a fact of another kind that shares the swap's subject is a leak too (one key under two templates)
    twin = next(i for i in s["nonval"] if facts[i]["subject"] == facts[d]["subject"] and i != d) \
        if any(facts[i]["subject"] == facts[d]["subject"] and i != d for i in s["nonval"]) else None
    if twin is not None:
        bad = copy.deepcopy(s)
        bad["held_train"][k].append(twin)
        assert KK.out_of_sample_faults(facts, bad)


def test_kind_weights_give_each_kind_the_same_total():
    kinds = ["places"] * 8 + ["works"] * 3 + ["people"] * 1
    w = KK.kind_weights(kinds)
    assert math.isclose(sum(w), 1.0)
    for k in ("places", "works", "people"):
        assert math.isclose(sum(x for x, y in zip(w, kinds) if y == k), 1 / 3)


def _rot(d, seed):
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).float()


def test_weighted_fit_is_k8s_map_at_equal_weights():
    g = torch.Generator().manual_seed(0)
    xa = torch.randn(60, 6, generator=g)
    xb = 2.0 * xa @ _rot(6, 1).T + 0.3 * torch.randn(60, 6, generator=g) + 1.5
    m, mw = K.fit_map(xa, xb), KK.fit_map_weighted(xa, xb, [1.0] * 60)
    assert torch.allclose(m["R"], mw["R"], atol=1e-4) and math.isclose(m["s"], mw["s"], rel_tol=1e-5)
    assert torch.allclose(m["mu_a"], mw["mu_a"], atol=1e-5) and torch.allclose(m["mu_b"], mw["mu_b"], atol=1e-5)


def test_weighted_fit_follows_the_weights():
    g = torch.Generator().manual_seed(2)
    ra, rb = _rot(5, 3), _rot(5, 4)
    xa1, xa2 = torch.randn(40, 5, generator=g), torch.randn(40, 5, generator=g)
    xa = torch.cat([xa1, xa2])
    xb = torch.cat([xa1 @ ra.T, xa2 @ rb.T])
    heavy_a = KK.fit_map_weighted(xa, xb, [100.0] * 40 + [1.0] * 40)
    heavy_b = KK.fit_map_weighted(xa, xb, [1.0] * 40 + [100.0] * 40)
    assert (heavy_a["R"] - ra).norm() < (heavy_a["R"] - rb).norm()
    assert (heavy_b["R"] - rb).norm() < (heavy_b["R"] - ra).norm()
    # planted rotation and scale, unequal weights, widths that differ (semi-orthogonal R)
    xa = torch.randn(50, 4, generator=g)
    q = _rot(7, 5)[:, :4]
    xb = 3.0 * xa @ q.T + 2.0
    m = KK.fit_map_weighted(xa, xb, torch.rand(50, generator=g) + 0.1)
    assert torch.allclose(m["R"], q, atol=1e-4) and math.isclose(m["s"], 3.0, rel_tol=1e-4)
    assert torch.allclose(K.apply_map(m, xa[:5]), xb[:5], atol=1e-3)


def test_span_share():
    g = torch.Generator().manual_seed(6)
    basis = torch.linalg.qr(torch.randn(10, 3, generator=g))[0]  # a 3-dimensional subspace of R^10
    x = torch.randn(20, 3, generator=g) @ basis.T + 5.0  # rows about a mean, inside it
    mu = x.mean(0)
    inside = torch.randn(4, 3, generator=g) @ basis.T + mu
    resid = torch.randn(4, 10, generator=g)
    outside = resid - (resid @ basis) @ basis.T + mu  # orthogonal to it
    s_in, r = KK.span_share(x, inside)
    s_out, _ = KK.span_share(x, outside)
    assert r == 3 and torch.allclose(s_in, torch.ones(4), atol=1e-4) and torch.allclose(s_out, torch.zeros(4), atol=1e-4)
    half = (inside - mu) + (outside - mu) * ((inside - mu).norm(dim=1) / (outside - mu).norm(dim=1))[:, None] + mu
    s_half, _ = KK.span_share(x, half)
    assert torch.allclose(s_half, torch.full((4,), 0.5), atol=1e-3)
    s_mean, _ = KK.span_share(x, mu[None, :])
    assert float(s_mean[0]) == 0.0


def row(kind, hits, rel="pq:author", span=(0.5, 0.4)):
    return {"kind": kind, "relation": rel, "hits": hits, "span": {"natural": span[0], "held_out": span[1]}}


def hits_of(**on):
    base = {x: False for x in KK.READS}
    base["noop"] = True
    return {**base, **on}


def test_read_pair_groups_retention_and_controls():
    rows = ([row("places", hits_of(natural=True, balanced=True, held_out=False, self_swap=True), "pq:capital")] * 10
            + [row("works", hits_of(natural=True, self_swap=True))] * 4 + [row("works", hits_of(self_swap=True))] * 6
            + [row("people", hits_of(random=True, random_held=True), "pq:sport")] * 2
            + [row("people", hits_of(shuffled=True), "pq:sport")] * 1)
    out = KK.read_pair(rows, fits=list(KK.FITS + KK.DESCRIBED), reads=list(KK.READS), min_self=10, n_boot=200,
                       seed=0)
    assert out["places"]["n"] == 10 and out["places"]["retention"]["natural"] == 1.0
    assert out["places"]["retention"]["held_out"] == 0.0
    assert out["primary"]["n"] == 13 and math.isclose(out["primary"]["retention"]["natural"], 0.4)
    assert out["primary"]["readable"] and not out["people"]["readable"]
    c = out["primary"]["control"]
    assert math.isclose(c["natural"], 100 * 2 / 13)  # the larger of random (2) and shuffled (1)
    assert math.isclose(c["held_out"], 100 * 2 / 13) and c["balanced"] == 0.0 and c["held_centred"] == 0.0
    lo, hi = out["primary"]["retention_ci"]["natural"]
    assert lo <= 0.4 <= hi


def test_outcome_lines():
    m = dict(match=0.5, near=0.4, min_pairs=4)
    r5 = [True] * 5
    assert KK.outcome([0.6, 0.55, 0.5, 0.52, 0.1], r5, **m) == "carries at match"
    assert KK.outcome([0.45, 0.41, 0.6, 0.4, 0.1], r5, **m) == "carries at near"
    assert KK.outcome([0.1, 0.2, 0.3, 0.39, 0.9], r5, **m) == "does not carry"
    assert KK.outcome([0.1, 0.2, 0.45, 0.6, 0.9], r5, **m) == "split"
    assert KK.outcome([0.6] * 5, [True, True, True, False, False], **m) == "not read"
    assert KK.outcome([0.6, 0.6, 0.6, 0.6, float("nan")], r5, **m) == "carries at match"
    assert KK.outcome([0.6] * 5, r5, **m, chance_ok=False) == "chance limited"


def test_line_reading_and_later_fit():
    def lr(h, b, n):
        return KK.line_reading({"held_out": h, "balanced": b, "natural": n})

    assert lr("carries at near", "carries at match", "does not carry") == {"reading": "held_out", "later_fit": "balanced"}
    assert lr("split", "does not carry", "carries at near") == {"reading": "kind_in_fit", "later_fit": "natural"}
    assert lr("does not carry", "carries at near", "carries at near") == {"reading": "kind_in_fit",
                                                                         "later_fit": "balanced"}  # a tie: balanced
    assert lr("does not carry", "carries at near", "carries at match") == {"reading": "kind_in_fit",
                                                                          "later_fit": "natural"}
    assert lr("carries at near", "split", "carries at near") == {"reading": "held_out", "later_fit": "natural"}
    assert lr("does not carry", "does not carry", "does not carry") == {"reading": "none", "later_fit": None}
    assert lr("does not carry", "split", "does not carry") == {"reading": "unsettled", "later_fit": None}
    assert lr("not read", "does not carry", "does not carry")["reading"] == "unsettled"
    # after the cold read: only the held-out fit carrying is unsettled, and the later fit always carries
    assert lr("carries at match", "does not carry", "does not carry") == {"reading": "unsettled", "later_fit": None}
    assert lr("carries at match", "does not carry", "split") == {"reading": "unsettled", "later_fit": None}
    assert lr("does not carry", "chance limited", "carries at near") == {"reading": "kind_in_fit",
                                                                        "later_fit": "natural"}
    assert lr("chance limited", "carries at near", "chance limited") == {"reading": "kind_in_fit",
                                                                        "later_fit": "balanced"}
    assert lr("chance limited", "chance limited", "chance limited")["reading"] == "unsettled"
    for key in ("held_out", "kind_in_fit", "none", "unsettled", "chance limited", "invalid", "incomplete"):
        assert KC["decision"]["meaning"][key]


def test_compare_and_better():
    c = KK.compare([True, True, False, True], [False, True, True, False])
    assert (c["a_only"], c["b_only"]) == (2, 1) and c["p"] == K.mcnemar_p(2, 1)
    strong = [{"a_only": 12, "b_only": 2}] * 4 + [{"a_only": 1, "b_only": 2}]
    b = KK.better(strong, [50] * 5, min_pairs=4, min_share=0.10, alpha=0.05)
    assert b["pairs_ahead"] == 4 and b["holds"] and math.isclose(b["share_of_self"], (49 - 10) / 250)
    weak = [{"a_only": 3, "b_only": 2}] * 5
    assert not KK.better(weak, [50] * 5, min_pairs=4, min_share=0.10, alpha=0.05)["holds"]


def test_span_reading():
    sup = [{"places_nat": 0.9, "primary_nat": 0.6, "primary_held": 0.4, "hit_nat": 0.7, "miss_nat": 0.5}] * 5
    assert KK.span_reading(sup, min_pairs=4)["reading"] == "supports"
    against = [{"places_nat": 0.6, "primary_nat": 0.7, "primary_held": 0.6, "hit_nat": 0.7, "miss_nat": 0.5}] * 5
    assert KK.span_reading(against, min_pairs=4)["reading"] == "against"
    s3_fails = [{"places_nat": 0.9, "primary_nat": 0.6, "primary_held": 0.4, "hit_nat": 0.4, "miss_nat": 0.5}] * 5
    assert KK.span_reading(s3_fails, min_pairs=4)["reading"] == "against"  # after the cold read
    mixed = sup[:3] + s3_fails[:2]
    assert KK.span_reading(mixed, min_pairs=4)["reading"] == "unclear"
    nones = [{"places_nat": None, "primary_nat": 0.6, "primary_held": None, "hit_nat": None, "miss_nat": 0.5}] * 5
    assert KK.span_reading(nones, min_pairs=4) == {"s1_pairs": 0, "s2_pairs": 0, "s3_pairs": 0, "s1_fails": 0,
                                                   "s3_fails": 0, "reading": "unclear"}


GPU_NAME = {"L40S": "NVIDIA L40S", "H100": "NVIDIA H100 80GB HBM3"}


def record(t, *, works_rot=40, held_works=0, anchor_shift=0, self_shift=0, noop=True, random_hits=0,
           random_balanced_hits=0, la=None, gpu=None, span_hit=0.6):
    """A made-up pair record: 100 place swaps (60 carried by every fit, 80 self-swap hits) and 100 works swaps
    (`works_rot` carried by the natural and balanced fits, `held_works` by the held-out fits; 80 self-swap hits)."""
    rows = []
    for i in range(100):
        rows.append(row("places", hits_of(natural=i < 60, balanced=i < 60, held_out=i < 60, held_centred=i < 60,
                                          self_swap=i < 80, noop=noop), "pq:capital", (0.9, 0.9)))
    for i in range(100):
        rows.append(row("works", hits_of(natural=i < works_rot, balanced=i < works_rot, held_out=i < held_works,
                                         held_centred=i < held_works, self_swap=i < 80, random=i < random_hits,
                                         random_balanced=i < random_balanced_hits, noop=noop), "pq:author",
                        (span_hit if i < works_rot else 0.5, 0.3)))
    (k, n), (s, _) = t["k8_rotated"], t["k8_self_swap"]
    return {"donor": t["donor"], "recipient": t["recipient"], "la": la or t["la"], "lb": t["lb"], "n_limit": None,
            "rows": rows, "anchor": {"k": k + anchor_shift, "self_k": s + self_shift, "n": n},
            "gpu": gpu or GPU_NAME[KK.gpu_type(t["gpu"])],
            "inputs": {"facts_sha256": KC["base"]["facts_sha256"], "keys_sha256": KC["base"]["keys_sha256"]}}


def records(**kw):
    return {f"{t['donor']}->{t['recipient']}": record(t, **kw) for t in KC["pairs"]}


def test_assess_reads_and_comparisons():
    v = KK.assess(KC, records())
    assert v["status"] == "read" and not v["why"] and not v["missing"]
    assert v["outcomes"]["primary"] == {"natural": "carries at match", "balanced": "carries at match",
                                        "held_out": "does not carry", "held_centred": "does not carry"}
    assert v["line"] == {"reading": "kind_in_fit", "later_fit": "balanced"}
    assert v["meaning"] == KC["decision"]["meaning"]["kind_in_fit"]
    assert v["comparisons"]["kind_in_fit_helps"]["holds"] and not v["comparisons"]["balance_helps"]["holds"]
    assert not v["comparisons"]["centre_helps"]["holds"]
    assert v["outcomes"]["places"]["held_out"] == "carries at match"
    assert v["span"]["reading"] == "supports"  # s1: 0.6 < 0.9; s3: hits 0.6 > misses 0.5
    assert KK.assess(KC, records(span_hit=0.4))["span"]["reading"] == "against"
    low = KK.assess(KC, records(works_rot=10))
    assert low["line"]["reading"] == "none" and low["meaning"] == KC["decision"]["meaning"]["none"]
    only_held = KK.assess(KC, records(works_rot=10, held_works=45))
    assert only_held["outcomes"]["primary"]["held_out"] == "carries at match"
    assert only_held["line"] == {"reading": "unsettled", "later_fit": None}
    both = KK.assess(KC, records(held_works=45))
    assert both["line"] == {"reading": "held_out", "later_fit": "balanced"}


def test_assess_chance_per_fit():
    v = KK.assess(KC, records(random_hits=12))  # 12 of 100 works swaps: the natural fit's control at 12%
    assert v["status"] == "read" and v["outcomes"]["primary"]["natural"] == "chance limited"
    assert v["outcomes"]["primary"]["balanced"] == "carries at match"
    assert v["line"] == {"reading": "kind_in_fit", "later_fit": "balanced"}
    assert v["outcomes"]["places"]["natural"] == "carries at match"  # no control hit among places
    w = KK.assess(KC, records(random_balanced_hits=12))
    assert w["outcomes"]["primary"]["balanced"] == "chance limited"
    assert w["line"] == {"reading": "kind_in_fit", "later_fit": "natural"}
    assert KK.assess(KC, records(random_hits=5))["outcomes"]["primary"]["natural"] == "carries at match"  # 5% is in


def test_assess_invalid_and_incomplete_show_nothing_else():
    for kw in (dict(anchor_shift=5), dict(self_shift=5), dict(noop=False), dict(la=99), dict(gpu="NVIDIA A100")):
        v = KK.assess(KC, records(**kw))
        assert v["status"] == "invalid" and v["why"], kw
        assert set(v) == {"status", "why", "missing", "validity", "meaning"}, kw
    assert KK.assess(KC, records(anchor_shift=3, self_shift=-3))["status"] == "read"  # tolerance 3 or 4
    h100 = KK.assess(KC, records(gpu="NVIDIA H100 80GB HBM3"))  # four pairs were graded on an L40S
    assert h100["status"] == "invalid" and len(h100["why"]) == 4
    r = records()
    r[next(iter(r))] = None
    v = KK.assess(KC, r)
    assert v["status"] == "incomplete" and len(v["missing"]) == 1 and "outcomes" not in v and "line" not in v
    bad = records()
    first = next(iter(bad))
    bad[first]["inputs"] = {"facts_sha256": "0" * 64, "keys_sha256": KC["base"]["keys_sha256"]}
    assert KK.assess(KC, bad)["status"] == "invalid"
    smoke = records()
    smoke[first]["n_limit"] = 64
    assert KK.assess(KC, smoke)["status"] == "invalid"
