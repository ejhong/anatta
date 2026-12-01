"""kinds.py on small made-up cases, and the check's ties to K8: the helpers app.py copies are K8's own, the config
matches K8's card and files, every PopQA relation has one kind; the folds, the weights, the weighted fit (K8's map at
equal weights; it follows the weights), the span share, the reads, the outcomes, the line's reading, the comparisons,
the span reading and the verdict's validity paths. Claude (Opus 5.5) wrote this file, 1 Dec 2026."""

import ast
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
        for m in (p["donor"], p["recipient"]):
            assert row["inputs"]["keys_sha256"][m] == b["keys_sha256"][m]
            assert row["inputs"]["facts_sha256"] == b["facts_sha256"]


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
            + [row("people", hits_of(random=True), "pq:sport")] * 2)
    out = KK.read_pair(rows, fits=list(KK.FITS), reads=list(KK.READS), min_self=10, n_boot=200, seed=0)
    assert out["places"]["n"] == 10 and out["places"]["retention"]["natural"] == 1.0
    assert out["places"]["retention"]["held_out"] == 0.0
    assert out["primary"]["n"] == 12 and math.isclose(out["primary"]["retention"]["natural"], 0.4)
    assert out["primary"]["readable"] and not out["people"]["readable"]
    assert math.isclose(out["primary"]["control_max"], 100 * 2 / 12)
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


def test_line_reading_and_later_fit():
    o = {"held_out": "carries at near", "balanced": "carries at match", "natural": "does not carry"}
    assert KK.line_reading(o) == {"reading": "held_out", "later_fit": "balanced"}
    o = {"held_out": "split", "balanced": "does not carry", "natural": "carries at near"}
    assert KK.line_reading(o) == {"reading": "kind_in_fit", "later_fit": "natural"}
    o = {"held_out": "does not carry", "balanced": "carries at near", "natural": "carries at near"}
    assert KK.line_reading(o) == {"reading": "kind_in_fit", "later_fit": "balanced"}  # a tie goes to balanced
    o = {"held_out": "does not carry", "balanced": "carries at near", "natural": "carries at match"}
    assert KK.line_reading(o) == {"reading": "kind_in_fit", "later_fit": "natural"}
    o = {"held_out": "carries at near", "balanced": "split", "natural": "carries at near"}
    assert KK.line_reading(o) == {"reading": "held_out", "later_fit": "natural"}
    o = {"held_out": "does not carry", "balanced": "does not carry", "natural": "does not carry"}
    assert KK.line_reading(o) == {"reading": "none", "later_fit": None}
    o = {"held_out": "does not carry", "balanced": "split", "natural": "does not carry"}
    assert KK.line_reading(o) == {"reading": "unsettled", "later_fit": None}
    o = {"held_out": "not read", "balanced": "does not carry", "natural": "does not carry"}
    assert KK.line_reading(o)["reading"] == "unsettled"
    for key in ("held_out", "kind_in_fit", "none", "unsettled", "chance_limited", "invalid"):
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
    mixed = sup[:3] + against[:2]
    assert KK.span_reading(mixed, min_pairs=4)["reading"] == "unclear"
    nones = [{"places_nat": None, "primary_nat": 0.6, "primary_held": None, "hit_nat": None, "miss_nat": 0.5}] * 5
    assert KK.span_reading(nones, min_pairs=4) == {"s1_pairs": 0, "s2_pairs": 0, "s3_pairs": 0, "reading": "unclear"}


def record(t, *, works_rot=40, anchor_shift=0, noop=True, random_hits=0, la=None):
    """A made-up pair record: 100 place swaps (60 carried by every fit, 80 self-swap hits) and 100 works swaps
    (`works_rot` carried by the natural and balanced fits and none held out; 80 self-swap hits)."""
    rows = []
    for i in range(100):
        rows.append(row("places", hits_of(natural=i < 60, balanced=i < 60, held_out=i < 60, self_swap=i < 80,
                                          noop=noop), "pq:capital", (0.9, 0.9)))
    for i in range(100):
        rows.append(row("works", hits_of(natural=i < works_rot, balanced=i < works_rot, self_swap=i < 80,
                                         random=i < random_hits, noop=noop), "pq:author", (0.6, 0.3)))
    k, n = t["k8_rotated"]
    return {"donor": t["donor"], "recipient": t["recipient"], "la": la or t["la"], "lb": t["lb"], "n_limit": None,
            "rows": rows, "anchor": {"k": k + anchor_shift, "n": n},
            "inputs": {"facts_sha256": KC["base"]["facts_sha256"], "keys_sha256": KC["base"]["keys_sha256"]}}


def records(**kw):
    return {f"{t['donor']}->{t['recipient']}": record(t, **kw) for t in KC["pairs"]}


def test_assess_reads_validity_and_order():
    v = KK.assess(KC, records())
    assert v["status"] == "read" and not v["why"] and not v["missing"]
    assert v["outcomes"]["primary"] == {"natural": "carries at match", "balanced": "carries at match",
                                        "held_out": "does not carry"}
    assert v["line"] == {"reading": "kind_in_fit", "later_fit": "balanced"}
    assert v["meaning"] == KC["decision"]["meaning"]["kind_in_fit"]
    assert v["comparisons"]["kind_in_fit_helps"]["holds"] and not v["comparisons"]["balance_helps"]["holds"]
    assert v["outcomes"]["places"]["held_out"] == "carries at match"
    assert v["span"]["reading"] == "unclear"  # s1 holds (0.6 < 0.9); s3: no misses differ in share here
    low = KK.assess(KC, records(works_rot=10))
    assert low["line"]["reading"] == "none" and low["meaning"] == KC["decision"]["meaning"]["none"]


def test_assess_invalid_incomplete_and_chance():
    assert KK.assess(KC, records(anchor_shift=5))["status"] == "invalid"  # tolerance max(3, 2% of 153..228) = 3 or 4
    assert KK.assess(KC, records(anchor_shift=3))["status"] == "read"
    assert KK.assess(KC, records(noop=False))["status"] == "invalid"
    assert KK.assess(KC, records(la=99))["status"] == "invalid"
    r = records()
    r[next(iter(r))] = None
    v = KK.assess(KC, r)
    assert v["status"] == "incomplete" and v["line"] is None and len(v["missing"]) == 1
    bad = records()
    first = next(iter(bad))
    bad[first]["inputs"] = {"facts_sha256": "0" * 64, "keys_sha256": KC["base"]["keys_sha256"]}
    assert KK.assess(KC, bad)["status"] == "invalid"
    assert KK.assess(KC, records(random_hits=12))["status"] == "chance_limited"  # 12 of 100 works swaps = 12%
