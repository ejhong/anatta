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


def test_templates_take_the_most_frequent_with_one_slot():
    recs = [rec("P1", "{} is located in", "a", "x"), rec("P1", "{} is located in", "b", "y"),
            rec("P1", "The location of {} is", "c", "z"),
            rec("P2", "{} and {} are", "d", "w"),
            rec("P3", "The capital of {} is", "e", "v"), rec("P3", "In {}, the capital is", "f", "u"),
            rec("P3", "In {}, the capital is", "g", "t"), rec("P3", "The capital of {} is", "h", "s")]
    t = K.choose_templates(recs)
    assert t == {"P1": "{} is located in", "P3": "In {}, the capital is"}  # P2: two slots; P3: a tie, first sorted


def facts_of(recs, **kw):
    args = {"min_answers": 3, "max_per_answer": 100, "max_per_relation": 100, "seed": 0, "lead": "\n"}
    return K.build_facts(recs, **{**args, **kw})


def test_facts_lead_dedupe_conflicts_minimum_answers_and_caps():
    recs = [rec("P1", "{} is the capital of", f"S{i}", f"A{i % 4}") for i in range(10)]
    recs += [rec("P1", "{} is the capital of", "S0", "A0")]  # a repeat with the same answer: kept once
    recs += [rec("P1", "{} is the capital of", "S1", "other")]  # a conflict: S1 dropped
    recs += [rec("P2", "The maker of {} is", f"T{i}", "same") for i in range(5)]  # one distinct answer: dropped
    facts = facts_of(recs)
    subjects = [f["subject"] for f in facts]
    assert "S1" not in subjects and subjects.count("S0") == 1 and not any(s.startswith("T") for s in subjects)
    f = next(f for f in facts if f["subject"] == "S2")
    assert f["prompt"] == "\nS2 is the capital of" and f["prefix"] == "\nS2" and f["answer"] == "A2"
    assert [f["id"] for f in facts] == list(range(len(facts)))
    per_answer = facts_of(recs, max_per_answer=1)  # one fact per answer: A0..A3
    assert sorted(f["answer"] for f in per_answer) == ["A0", "A1", "A2", "A3"]
    capped = facts_of(recs, min_answers=1, max_per_relation=4)
    assert sum(f["relation"] == "P1" for f in capped) == 4
    assert capped == facts_of(recs, min_answers=1, max_per_relation=4)  # seeded
    inner = facts_of([rec("P3", "The capital of {} is", f"C{i}", f"B{i}") for i in range(4)], lead="")
    assert inner[0]["prompt"] == "The capital of C0 is" and inner[0]["prefix"] == "The capital of C0"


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


def test_answer_in_subject_whole_words_any_case():
    def f(subject, answer):
        return {"subject": subject, "answer": answer}
    # invented names, not items of any data set
    assert K.answer_in_subject(f("Zorvex Q7", "Zorvex"))
    assert K.answer_in_subject(f("KRV Tourer", "krv"))
    assert K.answer_in_subject(f("Guild of Ostravia", "Ostravia"))
    assert not K.answer_in_subject(f("Ostravian Guild of Glassmakers", "Ostravia"))  # a word's stem, not the word
    assert not K.answer_in_subject(f("Zorvexland", "Zorvex"))
    assert not K.answer_in_subject(f("Marel Dunoyer", "French"))
    assert not K.answer_in_subject(f("Q++ Builder", ""))
    assert K.answer_in_subject(f("The Q++ Builder", "Q++"))  # the answer is escaped, not read as a pattern


def test_subject_tokens_follows_the_space_before_the_subject():
    seen = []

    def count(text):
        seen.append(text)
        return len(text.split())
    mid = {"subject": "Marel Dunoyer", "prefix": "\nThe mother tongue of Marel Dunoyer"}
    first = {"subject": "Zorvex Q7", "prefix": "\nZorvex Q7"}
    assert K.subject_tokens(mid, count) == 2 and seen[-1] == " Marel Dunoyer"
    assert K.subject_tokens(first, count) == 2 and seen[-1] == "Zorvex Q7"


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
    assert K.mutual_knn(a[:4], b[:4], 10) == pytest.approx(1.0)  # k cut to n - 1: every other row is a neighbour
    assert math.isnan(K.mutual_knn(a[:1], b[:1], 10))


def test_answer_match():
    assert K.answer_matches(" Paris, the capital", "Paris")
    assert K.answer_matches("\nParis", "Paris")
    assert K.answer_matches(" a politician and", "politician")
    assert K.answer_matches(" The Hague", "The Hague") and K.answer_matches(" Hague", "The Hague")
    assert K.answer_matches(" the BBC", "BBC") and K.answer_matches(" an actor", "actor")
    assert not K.answer_matches(" the city of Paris", "Paris")
    assert not K.answer_matches(" paris", "Paris")
    assert not K.answer_matches(" anthem", "them")  # "an" without its space is no article
    assert not K.answer_matches(" Paris", " ")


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


# ---------------------------------------------------------------------------------------------- mend 3 (invented data)


def test_matches_any_aliases_case_and_word_end():
    assert K.matches_any(" Zorvia, a city", ["Zorvia"])
    assert K.matches_any(" the Zorvian Union", ["Zorvian Union", "ZU"])  # one leading article stripped
    assert K.matches_any(" zorvian union", ["Zorvian Union"])  # case ignored
    assert not K.matches_any(" ZUSSR", ["ZU"])  # the form must end at a word's end
    assert K.matches_any(" ZU.", ["ZU"])
    assert not K.matches_any(" A", ["A"])  # forms under two characters are ignored
    assert not K.matches_any("", ["Zorvia"])
    assert not K.matches_any(" Ostravia", ["Zorvia", "Kelmar"])


def test_distinct_answers_by_id_and_by_any_shared_form():
    f = {"answer": "Zorvia", "answer_id": "Q1", "answers": ["Zorvia", "ZV"]}
    assert K.distinct_answers(f, {"answer": "Kelmar", "answer_id": "Q2", "answers": ["Kelmar"]})
    assert not K.distinct_answers(f, {"answer": "Zorvia", "answer_id": "Q1", "answers": ["Zorvia"]})  # same id
    assert not K.distinct_answers(f, {"answer": "The Zorvia", "answer_id": "Q3", "answers": ["the zorvia"]})  # a form
    assert K.distinct_answers({"answer": "A1"}, {"answer": "A2"})  # CounterFact facts: the answer is the id
    assert not K.distinct_answers({"answer": "Kelmar"}, {"answer": "kelmar"})


def test_answer_in_subject_reads_every_form():
    f = {"subject": "Zorvia Grand Hotel", "answer": "Republic of Zorvia", "answers": ["Republic of Zorvia", "Zorvia"]}
    assert K.answer_in_subject(f)
    assert not K.answer_in_subject({"subject": "Grand Hotel", "answer": "Zorvia", "answers": ["Zorvia", "ZV"]})


def _row(prop, subj, obj, oid, extra='[]'):
    return {"prop": prop, "subj": subj, "obj": obj, "obj_id": oid, "possible_answers": extra}


def test_build_popqa_facts_templates_clashes_caps_and_forms():
    rows = [_row("capital", f"Land{i}", f"City{i % 3}", f"Q{i % 3}", f'["City{i % 3}", "C"]') for i in range(9)]
    rows += [_row("capital", "Land0", "City0", "Q0")]  # a repeat of the same fact: kept once
    rows += [_row("capital", "Twinland", "City1", "Q1"), _row("capital", "Twinland", "City2", "Q2")]  # a clash
    rows += [_row("capital", "Oddland", "City1", "Q1", "not json")]  # malformed forms: the object's name alone
    rows += [_row("director", f"Film{i}", "Maker", "Q9") for i in range(3)]  # one answer: under min_answers
    rows += [_row("color", "Thing", "Blue", "Q5")]  # no template
    t = {"capital": "The capital of {} is", "director": "{} was directed by"}
    facts = K.build_popqa_facts(rows, templates=t, min_answers=3, max_per_answer=3, max_per_relation=100, seed=8,
                                lead="\n", min_alias=2)
    subjects = [f["subject"] for f in facts]
    assert all(f["relation"] == "pq:capital" and f["source"] == "popqa" for f in facts)
    assert "Twinland" not in subjects and subjects.count("Land0") == 1
    per = {}
    for f in facts:
        per[f["answer_id"]] = per.get(f["answer_id"], 0) + 1
    assert max(per.values()) <= 3 and set(per) == {"Q0", "Q1", "Q2"}  # the cap of 3 per answer (Q1 had 4 facts)
    odd = [f for f in facts if f["subject"] == "Oddland"]
    assert not odd or odd[0]["answers"] == ["City1"]
    f = next(f for f in facts if f["subject"] == "Land0")
    assert f["answers"] == ["City0"]  # "C" is under two characters
    assert f["prompt"] == "\nThe capital of Land0 is" and f["prefix"] == "\nThe capital of Land0"
    again = K.build_popqa_facts(rows, templates=t, min_answers=3, max_per_answer=3, max_per_relation=100, seed=8,
                                lead="\n", min_alias=2)
    assert again == facts


def test_swaps_never_pair_facts_that_share_an_accepted_form():
    facts = [{"id": 0, "relation": "pq:capital", "answer": "Zorvia", "answer_id": "Q1", "answers": ["Zorvia"]},
             {"id": 1, "relation": "pq:capital", "answer": "Zorvia City", "answer_id": "Q2",
              "answers": ["Zorvia City", "Zorvia"]},
             {"id": 2, "relation": "pq:capital", "answer": "Kelmar", "answer_id": "Q3", "answers": ["Kelmar"]}]
    for r, d in K.make_swaps(facts, [0, 1, 2], seed=1, n_max=None):
        assert {r, d} != {0, 1}


def test_usable_ceilings_and_the_design_rule():
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load((Path(K.__file__).parent / "config.yaml").read_text())
    need = K.usable_ceilings(cfg["pairs"], cfg["bands"], 0.73)
    assert need == pytest.approx({"qwen1.5b": 27 / 0.73, "qwen7b": 31 / 0.73, "qwen14b": 33 / 0.73})
    order = [{"source": "popqa", "lengths": "all"}, {"source": "popqa", "lengths": "short"},
             {"source": "pooled", "lengths": "all"}, {"source": "pooled", "lengths": "short"}]

    swaps = {"popqa/all": {"a": 400, "b": 90}, "popqa/short": {"a": 160, "b": 150},
             "pooled/all": {"a": 900, "b": 800}, "pooled/short": {"a": 300, "b": 280}}
    need = {"m1": 40.0, "m2": 45.0}
    ceil = {"popqa/all": {"m1": 50.0, "m2": 50.0}, "popqa/short": {"m1": 39.9, "m2": 60.0},
            "pooled/all": {"m1": 41.0, "m2": 45.0}, "pooled/short": {"m1": 60.0, "m2": 60.0}}
    got = K.choose_design(order, swaps, ceil, need, 150)
    assert got["design"] == {"source": "pooled", "lengths": "all"}
    assert got["why"]["popqa/all"] == {"pairs_short_of_swaps": ["b"], "models_short_of_ceiling": []}
    assert got["why"]["popqa/short"] == {"pairs_short_of_swaps": [], "models_short_of_ceiling": ["m1"]}
    assert K.choose_design(order, swaps, ceil, {"m1": 99.0, "m2": 0.0}, 150)["design"] is None



# ------------------------------------------------------------------- after the cold read of 1 Dec (invented data)


def test_distinct_answers_refuses_a_form_that_would_score_as_the_other():
    def f(aid, *forms):
        return {"answer": forms[0], "answer_id": aid, "answers": list(forms)}
    assert not K.distinct_answers(f("Q1", "Zorvian"), f("Q2", "Zorvian rock"))  # a prefix at a word's end
    assert not K.distinct_answers(f("Q2", "Zorvian rock"), f("Q1", "Zorvian"))  # either way round
    assert not K.distinct_answers(f("Q1", "Kel"), f("Q2", "Kel-Mar"))
    assert not K.distinct_answers(f("Q1", "Kel"), f("Q2", "Kel's Landing"))
    assert not K.distinct_answers(f("Q1", "Ostra", "OS"), f("Q2", "Vellin", "os vellin"))  # through an alias
    assert K.distinct_answers(f("Q1", "Zorvian"), f("Q2", "Zorvianic"))  # not at a word's end
    assert K.distinct_answers(f("Q1", "Kelmar"), f("Q2", "Ostravia"))


def test_swaps_skip_a_donor_whose_answer_is_in_the_recipient_subject():
    facts = [{"id": 0, "relation": "R", "subject": "Ostravia Grand Hotel", "answer": "Kelmar", "answers": ["Kelmar"]},
             {"id": 1, "relation": "R", "subject": "Vellin", "answer": "Ostravia", "answers": ["Ostravia"]},
             {"id": 2, "relation": "R", "subject": "Dunmoor", "answer": "Zorvia", "answers": ["Zorvia"]}]
    swaps = K.make_swaps(facts, [0, 1, 2], seed=4, n_max=None)
    assert (0, 1) not in swaps and any(r == 0 for r, _ in swaps)


def test_orth_error_of_a_fitted_map_is_small():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    for da, db in ((8, 6), (6, 8), (7, 7)):
        m = K.fit_map(torch.randn(50, da, generator=g), torch.randn(50, db, generator=g))
        assert m["R"].shape == (db, da) and K.orth_error(m["R"]) < 1e-4
    assert K.orth_error(2 * torch.eye(3)) == pytest.approx(3.0)


# ------------------------------------------------------------------ after the second cold read of 1 Dec (no data)


def test_mcnemar_exact_two_sided():
    assert K.mcnemar_p(0, 0) == 1.0
    assert K.mcnemar_p(5, 5) == 1.0
    assert K.mcnemar_p(10, 0) == pytest.approx(2 / 1024)
    assert K.mcnemar_p(0, 10) == pytest.approx(2 / 1024)
    assert K.mcnemar_p(8, 2) == pytest.approx(2 * (1 + 10 + 45) / 1024)


def test_fit_size_named_needs_both_the_points_and_the_test():
    rule = dict(min_points=8, alpha=0.05)
    assert K.fit_size_named(50.0, 40.0, 20, 4, **rule)  # 10 points, p about 0.002
    assert not K.fit_size_named(47.0, 40.0, 20, 4, **rule)  # under 8 points
    assert not K.fit_size_named(50.0, 40.0, 9, 6, **rule)  # 10 points, but p about 0.6
    assert not K.fit_size_named(30.0, 40.0, 4, 20, **rule)  # the larger fit reads lower
