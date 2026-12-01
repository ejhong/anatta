"""k8more.py on small made-up cases, and the check's ties to K8 and K8-kinds: the helpers app.py copies are K8's own,
the config matches K8-kinds' card and files (and its swap lists, where its pair files are on this machine), every
relation in K8's facts has one kind; the bigger fit's sets (and the out-of-sample check, which must find planted
leaks), the dose, the swap lists' sha256, the reads, the reading, each record's validity and the verdict's paths.
Claude (Opus 5.5) wrote this file, 1 Dec 2026."""

import ast
import copy
import hashlib
import json
from pathlib import Path

import k8more as KM
import kinds as KK
import pytest
import yaml

CHECK = Path(__file__).resolve().parent.parent
K8DIR = CHECK.parent / "k8_platos_key"
KINDSDIR = CHECK.parent / "k8_kinds"
REPO = CHECK.parent.parent
KC = yaml.safe_load((CHECK / "config.yaml").read_text())
K8C = yaml.safe_load((K8DIR / "config.yaml").read_text())
KINDS_C = yaml.safe_load((KINDSDIR / "config.yaml").read_text())
KINDS = KINDS_C["kinds"]

COPIED = ["_load_cfg", "_snapshot", "_load", "_tokenizer", "_counter", "_forms", "_source", "_match", "_kept", "_short",
          "_select", "_versions", "_facts", "_subject_index", "_out_tensor", "_replace", "_generate", "_swap_hits"]
COPIED_VALUES = ["PINS", "ENV", "MV", "RV"]
# CounterFact's relations in K8's facts, as K8's extraction records list them (results calib/k8/extract3-*.json)
CF_RELATIONS = ["P101", "P103", "P106", "P108", "P127", "P131", "P136", "P138", "P1412", "P159", "P17", "P176", "P19",
                "P190", "P20", "P27", "P276", "P36", "P364", "P37", "P407", "P495", "P740", "P937"]
GPU_NAME = {"L40S": "NVIDIA L40S", "H100": "NVIDIA H100 80GB HBM3"}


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


def test_copied_helpers_are_k8s_own():
    mine_f, mine_v = _defs(CHECK / "app.py")
    k8_f, k8_v = _defs(K8DIR / "app.py")
    for name in COPIED:
        assert mine_f[name] == k8_f[name], f"{name} differs from K8's app.py"
    for name in COPIED_VALUES:
        assert mine_v[name] == k8_v[name], f"{name} differs from K8's app.py"


def test_config_matches_k8_and_k8_kinds():
    b = KC["base"]
    assert _sha(REPO / b["k8_config"]) == b["k8_config_sha256"]
    for n, h in b["k8_code_sha256"].items():
        assert _sha(K8DIR / n) == h
    assert _sha(REPO / b["kinds_config"]) == b["kinds_config_sha256"]
    for n, h in b["kinds_code_sha256"].items():
        assert _sha(KINDSDIR / n) == h
    assert _sha(REPO / b["kinds_card"]) == b["kinds_card_sha256"]
    assert b["facts_sha256"] == KINDS_C["base"]["facts_sha256"] and b["keys_sha256"] == KINDS_C["base"]["keys_sha256"]
    card = json.loads((REPO / b["kinds_card"]).read_text())
    assert card["status"] == "read"
    mine = [(p["donor"], p["recipient"], p["la"], p["lb"], p["gpu"]) for p in KC["pairs"]]
    assert mine == [(p["donor"], p["recipient"], p["la"], p["lb"], p["gpu"]) for p in KINDS_C["pairs"]]
    for p in KC["pairs"]:
        g = card["pairs"][f"{p['donor']}->{p['recipient']}"]["groups"]
        n = g["places"]["n"] + g["primary"]["n"]
        for read, key in (("natural", "kinds_natural"), ("self_swap", "kinds_self_swap")):
            assert p[key] == [g["places"]["reads"][read]["k"] + g["primary"]["reads"][read]["k"], n]
        assert p["swaps"] == n == card["pairs"][f"{p['donor']}->{p['recipient']}"]["swaps"]
    assert KC["kinds"] == "from_kinds_config"
    assert KC["reads"] == list(KM.READS)


def test_swap_lists_are_k8_kinds_records_where_present():
    from anatta import config

    root = config.load().results_root / "calib" / "k8-kinds"
    files = {p["donor"] + "->" + p["recipient"]: root / f"pair-{p['donor']}-{p['recipient']}.json" for p in KC["pairs"]}
    if not all(f.exists() for f in files.values()):
        pytest.skip("K8-kinds' pair files are not on this machine")
    for p in KC["pairs"]:
        rows = json.loads(files[p["donor"] + "->" + p["recipient"]].read_text())["rows"]
        assert KM.swaps_sha256([(r["r"], r["d"], r["fold"]) for r in rows]) == p["swaps_sha256"]
        assert len(rows) == p["swaps"]


def test_every_relation_has_one_kind():
    for r in K8C["facts"]["popqa"]["templates"]:
        assert KM.kind_of_any(f"pq:{r}", KINDS, KC["cf_kinds"]) == KK.kind_of(r, KINDS)
    listed = [r for rels in KC["cf_kinds"].values() for r in rels]
    assert len(listed) == len(set(listed))
    for r in CF_RELATIONS:
        assert KM.kind_of_any(r, KINDS, KC["cf_kinds"]) in ("people", "places", "works", "other")
    assert KM.kind_of_any("P27", KINDS, KC["cf_kinds"]) == "people"
    assert KM.kind_of_any("P176", KINDS, KC["cf_kinds"]) == "other"
    with pytest.raises(KeyError):
        KM.kind_of_any("P999", KINDS, KC["cf_kinds"])
    with pytest.raises(KeyError):
        KM.kind_of_any("P1", KINDS, {"a": ["P1"], "b": ["P1"]})


def _made_up_facts():
    """PopQA-like facts (places, works, people; a team under two kinds) and CounterFact-like ones, some of whose
    subjects are PopQA subjects up to case and spacing; K8's validation split by a hash."""
    facts = []

    def add(subject, relation, answer, source="popqa"):
        facts.append({"subject": subject, "relation": relation, "answer": answer, "answers": [answer],
                      "source": source})

    for i in range(60):
        add(f"City{i}", "pq:country", f"Land{i % 7}")
        add(f"Book{i}", "pq:author", f"Writer{i % 9}")
        add(f"Team{i}", "pq:sport", f"Game{i % 4}")
        add(f"Team{i}", "pq:country", f"Land{(i + 3) % 7}")
    n_pq = len(facts)
    for i in range(40):
        add(f"person{i}", "P27", f"Land{i % 7}", "counterfact")       # subjects of their own
        add(f"Product{i}", "P176", f"Maker{i % 5}", "counterfact")
    for i in range(20):
        add(f"  book{i} ", "P407", f"Tongue{i % 3}", "counterfact")   # Book{i} up to case and spacing
        add(f"TEAM {i}", "P27", f"Land{i % 7}", "counterfact")       # not Team{i}: a space inside
    split = {i: ("val" if KK.fold_of(f["subject"], 10, "v") == 0 else "train") for i, f in enumerate(facts)}
    return facts, split, n_pq


def _sets_of(facts, split, n_pq):
    kept = [i for i in range(n_pq)]  # K8's selection keeps PopQA's facts only
    s = KK.build_sets(facts, kept, split, KINDS, n_folds=5, salt="t", swap_seed=800)
    both = list(range(len(facts)))
    return s, KM.build_more(facts, both, s, n_folds=5)


def test_build_more_out_of_sample():
    facts, split, n_pq = _made_up_facts()
    s, m = _sets_of(facts, split, n_pq)
    nonval = set(s["nonval"])
    assert set(m["pool"]) == set(range(len(facts))) - nonval
    assert any(split[i] == "val" for i in m["pool"] if i < n_pq)  # PopQA's validation split joins the pool
    for f in range(5):
        read_s = {KM.norm(facts[i]["subject"]) for i in s["nonval"] if s["fold"][i] == f}
        assert all(KM.norm(facts[i]["subject"]) not in read_s for i in m["extra"][f])
        assert m["dropped"][f] == len(m["pool"]) - len(m["extra"][f])
        assert m["more_train"][f][:len(s["fold_train"][f])] == list(s["fold_train"][f])
        assert len(m["more_train"][f]) == len(s["fold_train"][f]) + len(m["extra"][f])
        # a CounterFact book whose subject is a fold-f book up to case and spacing is left out of fold f's fit
        books = {KM.norm(facts[i]["subject"]) for i in s["nonval"] if s["fold"][i] == f
                 and facts[i]["subject"].startswith("Book")}
        assert not any(KM.norm(facts[i]["subject"]) in books for i in m["extra"][f])
        assert any(KM.norm(facts[i]["subject"]) in books for i in m["pool"]) == bool(books)
    assert KK.out_of_sample_faults(facts, s) == [] and KM.more_faults(facts, s, m) == []
    assert KM.norm("  Book1 \t x ") == "book1 x"


def test_norm_is_stricter_than_case_and_spacing():
    assert KM.norm("Café") == KM.norm("Café") == KM.norm("CAFE")  # NFC, NFD and no accent alike
    assert KM.norm("The Beatles") == KM.norm("beatles") == KM.norm("the  beatles")
    assert KM.norm("Theodore") == "theodore" and KM.norm("Other") == "other"  # only a leading word 'the'
    assert KM.norm("A.B. Smith") == KM.norm("a b smith") and KM.norm("Spider-Man") == KM.norm("spider man")
    assert KM.norm("ｆｕｌｌ") == "full"  # compatibility forms
    assert KM.norm("東京") == "東京" and KM.norm("Team1") != KM.norm("TEAM 1")
    facts = [{"subject": "Café Noir"}, {"subject": "cafe noir!"}]
    assert KM.norm(facts[0]["subject"]) == KM.norm(facts[1]["subject"])


def test_more_faults_finds_planted_leaks():
    facts, split, n_pq = _made_up_facts()
    s, m = _sets_of(facts, split, n_pq)
    r, d, f = s["swaps"][0]
    twin = next(i for i in m["pool"] if KM.norm(facts[i]["subject"]) == KM.norm(facts[d]["subject"])) \
        if any(KM.norm(facts[i]["subject"]) == KM.norm(facts[d]["subject"]) for i in m["pool"]) else None
    facts2 = facts + [{"subject": facts[d]["subject"].upper(), "relation": "P27", "answer": "X", "answers": ["X"],
                       "source": "counterfact"}]
    leak = len(facts2) - 1
    bad = copy.deepcopy(m)
    bad["extra"][f].append(leak)
    bad["more_train"][f].append(leak)
    assert KM.more_faults(facts2, s, bad)  # an added fact with the swap's subject in capitals
    if twin is not None:
        bad = copy.deepcopy(m)
        bad["extra"][f].append(twin)
        assert KM.more_faults(facts, s, bad)
    bad = copy.deepcopy(m)
    bad["more_train"][f] = bad["more_train"][f][1:]
    assert KM.more_faults(facts, s, bad)  # a natural fact left out
    bad = copy.deepcopy(m)
    bad["more_train"][f].append(bad["more_train"][f][0])
    assert KM.more_faults(facts, s, bad)  # a fact twice
    bad = copy.deepcopy(m)
    bad["extra"][f].append(s["nonval"][0])
    assert KM.more_faults(facts, s, bad)  # a fact of K8-kinds' sets added


def test_case_only_shared_and_dose():
    facts, split, n_pq = _made_up_facts()
    s, m = _sets_of(facts, split, n_pq)
    assert KM.case_only_shared(facts, s) == 0  # exact-subject folds and no case twins among PopQA's facts here
    facts2 = copy.deepcopy(facts)
    r, d, f = s["swaps"][0]
    other = next(i for i in s["fold_train"][f])
    facts2[other]["subject"] = facts2[d]["subject"].lower() + " "
    assert KM.case_only_shared(facts2, s) >= 1
    dz = KM.dose(facts, m["pool"], KINDS, KC["cf_kinds"])
    assert dz["n"] == len(m["pool"]) and sum(dz["by_kind"].values()) == dz["n"]
    assert set(dz["by_source"]) == {"counterfact", "popqa"} and dz["by_kind"]["other"] == 40


def test_swaps_sha256():
    a = KM.swaps_sha256([(1, 2, 0), (3, 4, 1)])
    assert a == KM.swaps_sha256([[1, 2, 0], [3, 4, 1]])
    assert a != KM.swaps_sha256([(3, 4, 1), (1, 2, 0)]) and a != KM.swaps_sha256([(1, 2, 1), (3, 4, 1)])


def _row(j, kind, relation, **hits):
    return {"r": 2 * j, "d": 2 * j + 1, "fold": j % 5, "kind": kind, "relation": relation,
            "hits": {x: bool(hits.get(x, False)) for x in KM.READS}, "span": {"natural": 0.5, "more": 0.7}}


def _record(t, *, prim_more=50, prim_nat=25, places=60, self_k=80, random_more=0, random=0, noop=True, nat_shift=0,
            self_shift=0, gpu=None, la=None, faults=None, n_limit=None):
    """A made-up pair record: 100 place swaps (`places` carried by both fits, 80 self-swap hits) and 100 works swaps
    (`prim_more` carried by the bigger fit, `prim_nat` by the natural one, 80 self-swap hits)."""
    rows = []
    for i in range(100):
        rows.append(_row(i, "places", "pq:capital", natural=i < places + nat_shift, more=i < places,
                         self_swap=i < self_k + self_shift, noop=noop))
    for i in range(100):
        rows.append(_row(100 + i, "works", "pq:author", natural=i < prim_nat, more=i < prim_more, random=i < random,
                         random_more=i < random_more, self_swap=i < self_k, noop=noop))
    b = KC["base"]
    return {"donor": t["donor"], "recipient": t["recipient"], "la": la or t["la"], "lb": t["lb"], "n_limit": n_limit,
            "widths": {"donor": 1536, "recipient": 3584},
            "folds": [{"fold": f, "cross_rank": {
                "natural": {"1e-06": 500, "min_ratio": 1e-9, "distinct": 520, "noise_ratio": 2e-7},
                "more": {"1e-02": 1200, "1e-04": 1445, "1e-06": 1536, "min_ratio": 5e-6 if f else 1e-6,
                         "distinct": 1800, "noise_ratio": None}}} for f in range(5)],
            "rows": rows, "swaps_sha256": KM.swaps_sha256([(r["r"], r["d"], r["fold"]) for r in rows]),
            "faults": faults or [], "gpu": gpu or GPU_NAME[KK.gpu_type(t["gpu"])],
            "agreement": {"same_swaps": True, "n": len(rows), "natural_same": len(rows), "self_swap_same": len(rows),
                          "random_same": len(rows), "noop_same": len(rows)},
            "shipped": {"k8.py": b["k8_code_sha256"]["k8.py"], "kinds.py": b["kinds_code_sha256"]["kinds.py"],
                        "k8_config.yaml": b["k8_config_sha256"], "kinds_config.yaml": b["kinds_config_sha256"],
                        "k8more.py": "a" * 64, "config.yaml": "b" * 64},
            "inputs": {"facts_sha256": KC["base"]["facts_sha256"], "keys_sha256": KC["base"]["keys_sha256"]}}


def _kc():
    """The config with each pair's record from K8-kinds made to fit the made-up records (60 + 25 natural hits, 160
    self-swap hits, 200 swaps)."""
    kc = copy.deepcopy(KC)
    proto = _record(kc["pairs"][0])
    for t in kc["pairs"]:
        t.update(swaps=200, swaps_sha256=proto["swaps_sha256"], kinds_natural=[85, 200], kinds_self_swap=[160, 200])
    return kc


def _records(kc, **kw):
    return {f"{t['donor']}->{t['recipient']}": _record(t, **kw) for t in kc["pairs"]}


def test_read_pair_and_reading():
    rows = _record(KC["pairs"][0], prim_more=48, random_more=3)["rows"]
    g = KM.read_pair(rows, min_self=30, n_boot=200, seed=8)
    assert g["primary"]["n"] == 100 and g["primary"]["retention"]["more"] == pytest.approx(48 / 80)
    assert g["primary"]["retention"]["natural"] == pytest.approx(25 / 80)
    assert g["primary"]["control"]["more"] == pytest.approx(3.0) and g["primary"]["readable"]
    assert g["places"]["retention"]["more"] == pytest.approx(60 / 80) and g["people"]["n"] == 0
    assert KM.reading("carries at match") == KM.reading("carries at near") == "mended"
    assert KM.reading("does not carry") == "not_mended"
    for o in ("split", "not read", "chance limited"):
        assert KM.reading(o) == "unsettled"


def test_assess_reads():
    kc = _kc()
    v = KM.assess(kc, _records(kc))
    assert v["status"] == "read" and not v["why"] and not v["missing"]
    assert v["outcomes"]["primary"] == {"more": "carries at match", "natural": "does not carry"}
    assert v["reading"] == "mended" and v["meaning"] == kc["decision"]["meaning"]["mended"]
    assert v["combination"] == "mended" and v["wording"] == kc["decision"]["combinations"]["mended"]
    assert v["comparisons"]["more_helps"]["holds"]
    assert v["outcomes"]["places"]["more"] == "carries at match"
    near = KM.assess(kc, _records(kc, prim_more=33))  # 33 / 80 = 0.41
    assert near["outcomes"]["primary"]["more"] == "carries at near" and near["reading"] == "mended"
    low = KM.assess(kc, _records(kc, prim_more=28))  # 0.35
    assert low["reading"] == "not_mended" and low["meaning"] == kc["decision"]["meaning"]["not_mended"]
    assert not low["comparisons"]["more_helps"]["holds"]  # 3 extra hits of 80 a pair: under a share of 0.10
    assert low["combination"] == "not_mended_flat"
    # 0.39 against 0.19, a gain short of the line (the natural fit's total kept at the anchor's 85 by 10 more places)
    helps = KM.assess(kc, _records(kc, prim_more=31, prim_nat=15, nat_shift=10))
    assert helps["reading"] == "not_mended" and helps["combination"] == "not_mended_helps"
    assert helps["wording"] == kc["decision"]["combinations"]["not_mended_helps"]
    mixed = _records(kc, prim_more=28)
    for name in list(mixed)[:2]:
        mixed[name] = _record(next(t for t in kc["pairs"] if f"{t['donor']}->{t['recipient']}" == name),
                              prim_more=50)
    m = KM.assess(kc, mixed)  # 2 pairs carry (7B-1.5B both ways), 3 fail: split, not by width
    assert m["reading"] == "unsettled" and m["combination"] == "split_other"
    width = _records(kc, prim_more=28)
    for name in width:
        if "qwen1.5b" in name.split("->"):
            width[name] = _record(next(t for t in kc["pairs"] if f"{t['donor']}->{t['recipient']}" == name),
                                  prim_more=40)
    w = KM.assess(kc, width)  # the three pairs with 1.5B at 0.50, the two 14B-7B pairs at 0.35
    assert w["reading"] == "unsettled" and w["combination"] == "split_by_width"
    assert w["reach"] == {n: "qwen1.5b" in n.split("->") for n in width}


def test_combination():
    small = {"qwen7b->qwen1.5b": True, "qwen1.5b->qwen7b": True, "qwen14b->qwen1.5b": True}
    wide = {"qwen14b->qwen7b": False, "qwen7b->qwen14b": False}
    assert KM.combination("split", False, small | wide) == "split_by_width"
    assert KM.combination("split", True, small | wide | {"qwen14b->qwen1.5b": None}) == "split_other"
    assert KM.combination("split", False, small | wide | {"qwen14b->qwen7b": True}) == "split_other"
    assert KM.combination("split", False, {k: not v for k, v in (small | wide).items()}) == "split_other"
    assert KM.combination("carries at near", False, {}) == KM.combination("carries at match", True, {}) == "mended"
    assert KM.combination("does not carry", True, {}) == "not_mended_helps"
    assert KM.combination("does not carry", False, {}) == "not_mended_flat"
    assert KM.combination("chance limited", False, {}) == "chance_limited"
    assert KM.combination("not read", False, {}) == "not_read"
    assert set(KC["decision"]["combinations"]) == set(KM.COMBINATIONS)


def test_cross_rank():
    import torch

    g = torch.Generator().manual_seed(0)
    xa, xb = torch.randn(50, 20, generator=g), torch.randn(50, 30, generator=g)
    full = KM.cross_rank(xa, xb)
    assert full["1e-06"] == 20 and 0 < full["min_ratio"] < 1  # more rows than the smaller width
    assert full["distinct"] == 50 and full["noise_ratio"] is None  # no singular value at index 49 of 20
    few = KM.cross_rank(xa[:11], xb[:11])  # 11 rows, centred: rank 10, under both widths
    assert few["1e-06"] == 10 and few["distinct"] == 11
    assert few["noise_ratio"] < 1e-5 and few["min_ratio"] <= few["noise_ratio"]  # index 10 on is rounding alone
    rep = KM.cross_rank(torch.cat([xa[:11], xa[:5]]), torch.cat([xb[:11], xb[:5]]))  # five keys twice
    assert rep["distinct"] == 11 and rep["1e-06"] == 10 and rep["noise_ratio"] < 1e-5
    # one set of keys into itself: the cross-covariance's singular values are the squares of the keys', so a
    # direction weak in the keys is far weaker in it, and the stricter tolerances count fewer directions
    scale = torch.logspace(0, -2.5, 20)
    x = torch.randn(200, 20, generator=g) * scale
    r = KM.cross_rank(x, x)
    assert r["1e-02"] < r["1e-04"] <= r["1e-06"] == 20
    assert set(r) == {"1e-02", "1e-04", "1e-06", "min_ratio", "distinct", "noise_ratio"}


def test_numerically_fixed():
    def folds(more_ratio, more_distinct=1800, nat_noise=2e-7):
        return [{"cross_rank": {"natural": {"noise_ratio": nat_noise},
                                "more": {"min_ratio": more_ratio, "distinct": more_distinct}}} for _ in range(5)]

    w = {"donor": 3584, "recipient": 1536}
    assert KM.numerically_fixed(folds(5e-6), w) is True  # 25 times the rounding level, past the width
    assert KM.numerically_fixed(folds(1e-6), w) is False  # 5 times: within reach of rounding
    assert KM.numerically_fixed(folds(5e-6, more_distinct=1536), w) is False  # 1,535 directions at most
    assert KM.numerically_fixed(folds(5e-6, more_distinct=1537), w) is True
    assert KM.numerically_fixed(folds(5e-6, nat_noise=None), w) is None
    assert KM.numerically_fixed([], w) is None and KM.numerically_fixed(folds(5e-6), None) is None


def test_span_prediction():
    rows = []
    for i in range(100):
        rows.append(_row(i, "people", "pq:father", natural=i < 20, more=i < 50, self_swap=i < 80))
    for i in range(100):
        rows.append(_row(100 + i, "works", "pq:author", natural=i < 25, more=i < 30, self_swap=i < 80))
    def sp_of(rs, small_model=True):
        return KM.span_prediction(KM.read_pair(rs, min_self=30, n_boot=50, seed=8), KM.compare_groups(rs), small_model)

    sp = sp_of(rows)
    assert sp["people_gain"] == pytest.approx(30 / 80) and sp["works_gain"] == pytest.approx(5 / 80)
    assert sp["p1"] is True and sp["p2"] is False  # works: 5 against 0, p = 0.0625
    assert sp["people_control_more"] == pytest.approx(0.0)
    rows2 = [dict(r, hits=dict(r["hits"], more=r["hits"]["more"] or (r["kind"] == "works" and r["r"] < 280)))
             for r in rows]
    assert sp_of(rows2)["p2"] is True  # works: 15 against 0
    assert sp_of(rows2, small_model=False)["p2"] is None
    few = [r for r in rows if r["kind"] == "works" or r["r"] < 40]  # 20 people swaps, 20 self-swap hits: unreadable
    assert sp_of(few)["p1"] is None


def test_compare_groups():
    rows = _record(KC["pairs"][0], prim_more=48, places=60, nat_shift=5)["rows"]  # natural carries 5 more places
    c = KM.compare_groups(rows)
    assert c["places"] == {"a_only": 0, "b_only": 5, "p": pytest.approx(0.0625)}
    assert c["works"]["a_only"] == 23 and c["works"]["b_only"] == 0 and c["primary"] == c["works"]
    assert c["people"] == {"a_only": 0, "b_only": 0, "p": 1.0}


def test_assess_described_parts():
    kc = _kc()
    v = KM.assess(kc, _records(kc))
    assert v["span_prediction"]["p2_asked"] == 3 and v["span_prediction"]["p1_asked"] == 0  # no people swaps here
    assert v["span_prediction"]["numerically_fixed"] == []  # fold 0's weakest direction is 5 times the rounding
    assert set(next(iter(v["pairs"].values()))["compare_groups"]) == set(KM.GROUPS)
    r = _records(kc)
    for p in r.values():
        p["folds"][0]["cross_rank"]["more"]["min_ratio"] = 5e-6
    assert len(KM.assess(kc, r)["span_prediction"]["numerically_fixed"]) == 5


def test_assess_chance_per_fit():
    kc = _kc()
    v = KM.assess(kc, _records(kc, random_more=6))  # the bigger fit's control at 6% of the works swaps
    assert v["outcomes"]["primary"]["more"] == "chance limited" and v["reading"] == "unsettled"
    assert v["outcomes"]["places"]["more"] == "carries at match"
    assert KM.assess(kc, _records(kc, random_more=5))["outcomes"]["primary"]["more"] == "carries at match"  # 5% is in
    w = KM.assess(kc, _records(kc, random=6))
    assert w["outcomes"]["primary"]["natural"] == "chance limited" and w["reading"] == "mended"


def test_assess_invalid_and_incomplete_show_nothing_else():
    kc = _kc()
    for kw in (dict(nat_shift=4), dict(self_shift=-4), dict(noop=False), dict(la=99), dict(gpu="NVIDIA A100"),
               dict(faults=["x"]), dict(n_limit=64)):
        v = KM.assess(kc, _records(kc, **kw))
        assert v["status"] == "invalid" and v["why"], kw
        assert set(v) == {"status", "why", "missing", "validity", "meaning"}, kw
    assert KM.assess(kc, _records(kc, nat_shift=3, self_shift=-3))["status"] == "read"  # tolerance max(3, 2)
    h100 = KM.assess(kc, _records(kc, gpu="NVIDIA H100 80GB HBM3"))  # four pairs run on an L40S
    assert h100["status"] == "invalid" and len(h100["why"]) == 4
    bad = _records(kc)
    first = next(iter(bad))
    bad[first]["swaps_sha256"] = "0" * 64
    assert KM.assess(kc, bad)["status"] == "invalid"
    bad = _records(kc)
    bad[first]["rows"] = bad[first]["rows"][:-1]
    assert KM.assess(kc, bad)["status"] == "invalid"
    bad = _records(kc)
    bad[first]["inputs"] = {"facts_sha256": "0" * 64, "keys_sha256": KC["base"]["keys_sha256"]}
    assert KM.assess(kc, bad)["status"] == "invalid"
    # after the Opus cold read: the sha256 recomputed from the rows, the agreement with K8-kinds, the shipped files
    bad = _records(kc)
    bad[first]["rows"] = bad[first]["rows"][1:] + bad[first]["rows"][:1]  # rows out of order, the record's sha kept
    v = KM.assess(kc, bad)
    assert v["status"] == "invalid" and any("not K8-kinds'" in w for w in v["why"])
    for read in ("natural", "self_swap", "random"):
        bad = _records(kc)
        bad[first]["agreement"][f"{read}_same"] = 189  # 0.945 of 200
        v = KM.assess(kc, bad)
        assert v["status"] == "invalid" and set(v) == {"status", "why", "missing", "validity", "meaning"}, read
        ok = _records(kc)
        ok[first]["agreement"][f"{read}_same"] = 190  # 0.95 is in
        assert KM.assess(kc, ok)["status"] == "read", read
    bad = _records(kc)
    bad[first]["agreement"]["noop_same"] = 0  # the no-op's agreement is shown, not checked
    assert KM.assess(kc, bad)["status"] == "read"
    for ag in (None, {"same_swaps": False}):
        bad = _records(kc)
        bad[first]["agreement"] = ag
        assert KM.assess(kc, bad)["status"] == "invalid"
    bad = _records(kc)
    bad[first]["shipped"]["kinds.py"] = "0" * 64
    assert KM.assess(kc, bad)["status"] == "invalid"
    own = {"k8more.py": "a" * 64, "config.yaml": "b" * 64}
    assert KM.assess(kc, _records(kc), own)["status"] == "read"
    v = KM.assess(kc, _records(kc), own | {"config.yaml": "c" * 64})
    assert v["status"] == "invalid" and len(v["why"]) == 5 and all("config.yaml" in w for w in v["why"])
    r = _records(kc)
    r[first] = None
    v = KM.assess(kc, r)
    assert v["status"] == "incomplete" and len(v["missing"]) == 1 and "outcomes" not in v and "reading" not in v
