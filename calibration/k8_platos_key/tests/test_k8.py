"""k8.py on small made-up cases: the templates and facts from CounterFact-shaped records, the split, the subject's last
token, the swap pairs, the layer grid, the map (it recovers a planted rotation and scale, across widths too), its two
controls, mutual k-NN against a brute-force count, the answer match, Wilson intervals, the participation ratio and the
grade."""

import math

import k8 as K
import pytest
import torch


def rec(rel, prompt, subj, true):
    return {"requested_rewrite": {"relation_id": rel, "prompt": prompt, "subject": subj,
                                  "target_true": {"str": true}, "target_new": {"str": "x"}}}


def test_templates_skip_subject_first_and_take_the_most_frequent():
    recs = [rec("P1", "{} is located in", "a", "x"), rec("P1", "{} is located in", "b", "y"),
            rec("P1", "The location of {} is", "c", "z"),
            rec("P2", "{}, produced by", "d", "w"),
            rec("P3", "The capital of {} is", "e", "v"), rec("P3", "In {}, the capital is", "f", "u"),
            rec("P3", "In {}, the capital is", "g", "t")]
    t = K.choose_templates(recs)
    assert t == {"P1": "The location of {} is", "P3": "In {}, the capital is"}  # P2 has only a subject-first one


def test_facts_dedupe_conflicts_minimum_answers_and_cap():
    recs = [rec("P1", "The capital of {} is", f"S{i}", f"A{i % 4}") for i in range(10)]
    recs += [rec("P1", "The capital of {} is", "S0", "A0")]  # a repeat with the same answer: kept once
    recs += [rec("P1", "The capital of {} is", "S1", "other")]  # a conflict: S1 dropped
    recs += [rec("P2", "The maker of {} is", f"T{i}", "same") for i in range(5)]  # one distinct answer: dropped
    facts = K.build_facts(recs, min_answers=3, max_per_relation=100, seed=0)
    subjects = [f["subject"] for f in facts]
    assert "S1" not in subjects and subjects.count("S0") == 1 and not any(s.startswith("T") for s in subjects)
    f = next(f for f in facts if f["subject"] == "S2")
    assert f["prompt"] == "The capital of S2 is" and f["prefix"] == "The capital of S2" and f["answer"] == "A2"
    assert [f["id"] for f in facts] == list(range(len(facts)))
    capped = K.build_facts(recs, min_answers=1, max_per_relation=4, seed=0)
    assert sum(f["relation"] == "P1" for f in capped) == 4
    assert capped == K.build_facts(recs, min_answers=1, max_per_relation=4, seed=0)  # seeded


def test_split_is_stable_and_near_its_fractions():
    fr = {"train": 0.7, "val": 0.1, "test": 0.2}
    splits = [K.split_of(f"subject {i}", fr) for i in range(5000)]
    assert splits == [K.split_of(f"subject {i}", fr) for i in range(5000)]
    assert abs(splits.count("train") / 5000 - 0.7) < 0.03 and abs(splits.count("val") / 5000 - 0.1) < 0.02


def test_subject_last_index():
    assert K.subject_last_index([5, 6, 7], [5, 6, 7, 8]) == 2
    assert K.subject_last_index([5, 6, 9], [5, 6, 7, 8]) is None  # the boundary moved
    assert K.subject_last_index([5, 6, 7, 8], [5, 6, 7, 8]) is None  # nothing after the subject
    assert K.subject_last_index([], [5]) is None


def test_swaps_same_relation_different_answer_seeded():
    facts = [{"id": i, "relation": "P1" if i < 6 else "P2", "answer": f"A{i % 3}"} for i in range(9)]
    facts[8]["answer"] = facts[6]["answer"] = facts[7]["answer"] = "same"  # P2: no possible donor
    pairs = K.make_swaps(facts, list(range(9)), seed=3, n_max=None)
    assert {r for r, _ in pairs} == set(range(6))
    for r, d in pairs:
        assert facts[r]["relation"] == facts[d]["relation"] and facts[r]["answer"] != facts[d]["answer"]
    assert pairs == K.make_swaps(facts, list(range(9)), seed=3, n_max=None)
    assert len(K.make_swaps(facts, list(range(9)), seed=3, n_max=4)) == 4


def test_layer_grid():
    assert K.layer_grid(28, first=3, step=2, max_frac=0.7) == [1, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19]
    g = K.layer_grid(48, first=3, step=2, max_frac=0.7)
    assert g[:4] == [1, 2, 3, 5] and g[-1] == 33 and len(g) == 18


def planted(n, da, db, seed):
    g = torch.Generator().manual_seed(seed)
    xa = torch.randn(n, da, generator=g) * 3 + 1.5
    q, _ = torch.linalg.qr(torch.randn(max(da, db), min(da, db), generator=g))
    rot = q if db >= da else q.T  # db x da
    mu_b = torch.randn(db, generator=g)
    xb = mu_b + 0.4 * (xa - xa.mean(0)) @ rot.T
    return xa, xb, rot


@pytest.mark.parametrize("da,db", [(16, 16), (12, 20), (20, 12)])
def test_fit_map_recovers_a_planted_rotation_and_scale(da, db):
    xa, xb, rot = planted(200, da, db, seed=da + db)
    m = K.fit_map(xa, xb)
    assert m["R"].shape == (db, da)
    if db >= da:  # nothing lost: the rotation, the scale and every point come back
        assert m["s"] == pytest.approx(0.4, rel=1e-4)
        assert torch.allclose(m["R"], rot, atol=1e-3)
        assert torch.allclose(K.apply_map(m, xa), xb, atol=1e-3)
    else:  # a narrowing map: R has orthonormal rows; with a finite, not quite isotropic sample Procrustes finds the
        # planted projection only approximately, and the post's s matches spread, not the planted factor
        assert torch.allclose(m["R"] @ m["R"].T, torch.eye(db), atol=1e-4)
        mapped, target = (K.apply_map(m, xa) - m["mu_b"]).flatten(), (xb - xb.mean(0)).flatten()
        assert torch.nn.functional.cosine_similarity(mapped, target, dim=0) > 0.95


def test_fit_map_of_a_model_onto_itself_is_the_identity():
    x = torch.randn(300, 10, generator=torch.Generator().manual_seed(1))
    m = K.fit_map(x, x)
    assert torch.allclose(m["R"], torch.eye(10), atol=1e-4) and m["s"] == pytest.approx(1.0)


def test_controls_break_the_map():
    xa, xb, _ = planted(300, 16, 16, seed=7)
    m = K.fit_map(xa, xb)
    err = lambda mm: (K.apply_map(mm, xa) - xb).norm().item()  # noqa: E731
    assert err(m) < 1e-2
    r = K.random_map(m, seed=0)
    assert torch.allclose(r["R"].T @ r["R"], torch.eye(16), atol=1e-4) and err(r) > 10 * (err(m) + 1)
    sh = K.shuffled_map(xa, xb, seed=0)
    assert err(sh) > 10 * (err(m) + 1)
    wide = K.random_map(K.fit_map(*planted(100, 8, 20, seed=2)[:2]), seed=1)
    assert wide["R"].shape == (20, 8) and torch.allclose(wide["R"].T @ wide["R"], torch.eye(8), atol=1e-4)


def brute_mknn(a, b, k):
    def nb(x):
        x = torch.nn.functional.normalize(x, dim=1)
        s = (x @ x.T).tolist()
        return [set(sorted((j for j in range(len(row)) if j != i), key=lambda j: -row[j])[:k])
                for i, row in enumerate(s)]
    na, nbb = nb(a), nb(b)
    return sum(len(x & y) / k for x, y in zip(na, nbb)) / len(a)


def test_mutual_knn_against_brute_force_and_identity():
    g = torch.Generator().manual_seed(4)
    a, b = torch.randn(40, 8, generator=g), torch.randn(40, 6, generator=g)
    assert K.mutual_knn(a, b, 5) == pytest.approx(brute_mknn(a, b, 5))
    assert K.mutual_knn(a, a, 5) == pytest.approx(1.0)


def test_answer_match():
    assert K.answer_matches(" Paris, the capital", "Paris")
    assert K.answer_matches("\nParis", "Paris")
    assert not K.answer_matches(" the city of Paris", "Paris")
    assert not K.answer_matches(" paris", "Paris")


def test_wilson_and_participation_ratio():
    lo, hi = K.wilson(41, 100)
    assert lo < 0.41 < hi and hi - lo < 0.2
    assert all(math.isnan(v) for v in K.wilson(0, 0))
    x = torch.zeros(50, 8)
    x[:, 0] = torch.randn(50, generator=torch.Generator().manual_seed(0))
    assert K.participation_ratio(x) == pytest.approx(1.0, abs=1e-4)
    assert K.participation_ratio(torch.randn(4000, 8, generator=torch.Generator().manual_seed(1))) > 7.5


BANDS = {"controls": {"match": 3.0, "near": 5.0}, "retention": {"match": [0.5, 0.9], "near": [0.4, 0.95]},
         "rotated": {"match": 12.0, "near": 20.0}}


def test_grade_pair_and_all():
    target = {"rotated": 39.0, "self_swap": 63.0}
    ok = K.grade_pair({"rotated": 41.0, "self_swap": 60.0, "random": 0.5, "shuffled": 1.0}, target, BANDS)
    assert ok["grade"] == "match"
    near = K.grade_pair({"rotated": 25.0, "self_swap": 45.0, "random": 0.5, "shuffled": 1.0}, target, BANDS)
    assert near["items"]["rotated"] == "near" and near["grade"] == "near"
    bad = K.grade_pair({"rotated": 41.0, "self_swap": 60.0, "random": 6.0, "shuffled": 1.0}, target, BANDS)
    assert bad["grade"] == "fail"
    low = K.grade_pair({"rotated": 10.0, "self_swap": 0.0, "random": 0.0, "shuffled": 0.0}, target, BANDS)
    assert low["items"]["retention"] == "fail" and low["grade"] == "fail"
    edge = K.grade_pair({"rotated": 51.0, "self_swap": 60.0, "random": 3.0, "shuffled": 3.0}, target, BANDS)
    assert edge["items"]["rotated"] == "match" and edge["items"]["controls"] == "match"
    five = {f"p{i}": {"grade": "match"} for i in range(5)}
    assert K.grade_all(five, n_pairs=5, min_match=4)["outcome"] == "pass"
    assert K.grade_all({**five, "p0": {"grade": "near"}, "p1": {"grade": "near"}}, n_pairs=5,
                       min_match=4)["outcome"] == "near"
    assert K.grade_all({**five, "p0": {"grade": "fail"}}, n_pairs=5, min_match=4)["outcome"] == "fail"
    assert K.grade_all({"p0": {"grade": "match"}}, n_pairs=5, min_match=4)["outcome"] == "incomplete"
