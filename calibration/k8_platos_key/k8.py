"""Calibration K8, the pure parts: does the lab's own code reproduce Plato's Key (Cheng, Liu, Yau and Ré, Hazy
Research blog post of 25 Nov 2026; no paper or code released) on the Qwen2.5 base models? README.md has the claim, the
sources, the protocol and every known difference from the post; config.yaml every setting, the targets and the bands.
app.py runs these functions on Modal. Claude (Opus 5.5) wrote this file, 1 Dec 2026.

What is here, all free of models and GPUs (tests/test_k8.py checks each):
  facts      the fact set from CounterFact's requested rewrites: one template per relation behind a fixed lead, one fact
             per (relation, subject), a cap per answer, the subject's last token, the split by subject, the swap pairs,
             mend 2's two rules (an answer inside its subject; the subject's length in tokens), and mend 3's PopQA facts
             (Mallen et al. 2023; every accepted form of an answer);
  maps       the post's map (a centred orthogonal Procrustes rotation and one global scale, in closed form), its two
             controls (a random rotation; a rotation fit on shuffled pairs), and mutual k-NN for the layer choice the
             post reports against;
  scores     the answer match (mend 3: any accepted form, case ignored, ending at a word's end), Wilson intervals, the
             participation ratio, and the grade against the registered bands;
  design     mend 3's rule, fixed before the floors it reads: which facts and which subject lengths the grade uses.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict

# torch is imported inside the functions that need it: the laptop side (the Modal CLI's venv) has no torch.

# ------------------------------------------------------------------------------------------------------------ facts


def choose_templates(records: list[dict]) -> dict[str, str]:
    """Per relation, the most frequent requested-rewrite template with exactly one subject slot; ties go to the template
    that sorts first. (Most CounterFact templates open with the subject; build_facts puts a fixed lead before every
    prompt so that no subject sits at position 0, where a model with no start token puts its attention sink: Vernij,
    "Plato's Imprint", 30 Nov 2026.)"""
    by_rel: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        rw = r["requested_rewrite"]
        by_rel[rw["relation_id"]][rw["prompt"]] += 1
    out = {}
    for rel, counts in by_rel.items():
        ok = [(-n, t) for t, n in counts.items() if t.count("{}") == 1]
        if ok:
            out[rel] = sorted(ok)[0][1]
    return out


def build_facts(records: list[dict], *, min_answers: int, max_per_answer: int, max_per_relation: int, seed: int,
                lead: str) -> list[dict]:
    """One fact per (relation, subject), under the relation's chosen template.

    A fact is {id, relation, subject, answer, prompt, prefix}: prompt is lead + the template filled with the subject,
    prefix lead + the template's text before the slot + the subject (so its last token is the subject's last token). The
    answer is the record's true target, stripped. Dropped: a (relation, subject) seen with two different true answers;
    an empty subject or answer; a relation with fewer than min_answers distinct answers. Then, per relation, each answer
    keeps at most max_per_answer facts and the relation at most max_per_relation (seeded samples), so that no answer is
    common enough for a key that carries nothing to score by landing on it. Ids are stable: relation, then subject."""
    templates = choose_templates(records)
    seen: dict[tuple[str, str], set] = defaultdict(set)
    for r in records:
        rw = r["requested_rewrite"]
        rel, subj, ans = rw["relation_id"], rw["subject"].strip(), rw["target_true"]["str"].strip()
        if rel in templates and subj and ans:
            seen[(rel, subj)].add(ans)
    by_rel: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for (rel, subj), answers in seen.items():
        if len(answers) == 1:
            by_rel[rel].append((subj, next(iter(answers))))
    facts = []
    for rel in sorted(by_rel):
        items = sorted(by_rel[rel])
        if len({a for _, a in items}) < min_answers:
            continue
        per: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for subj, ans in items:
            per[ans].append((subj, ans))
        rng = random.Random(f"{seed}:{rel}")
        kept = []
        for ans in sorted(per):
            v = per[ans]
            kept += v if len(v) <= max_per_answer else rng.sample(v, max_per_answer)
        if len(kept) > max_per_relation:
            kept = random.Random(f"{seed}:{rel}:rel").sample(kept, max_per_relation)
        t = templates[rel]
        head = t[: t.index("{}")]
        for subj, ans in sorted(kept):
            facts.append({"relation": rel, "subject": subj, "answer": ans, "prompt": lead + t.replace("{}", subj),
                          "prefix": lead + head + subj})
    for i, f in enumerate(facts):
        f["id"] = i
    return facts


def _answers(f: dict) -> list[str]:
    return f.get("answers") or [f["answer"]]


def _answer_id(f: dict) -> str:
    return f.get("answer_id") or f["answer"]


def build_popqa_facts(rows: list[dict], *, templates: dict[str, str], min_answers: int, max_per_answer: int,
                      max_per_relation: int, seed: int, lead: str, min_alias: int) -> list[dict]:
    """Mend 3: PopQA rows (Mallen et al. 2023; columns subj, prop, obj, obj_id, possible_answers) as facts, one per
    (relation, subject) under the relation's cloze template (config facts.popqa.templates, one "{}" for the subject;
    PopQA's own questions are not used, as base models complete statements). A fact is {relation 'pq:<prop>', subject,
    answer (the object's name), answer_id (its Wikidata id), answers (the object's name, then PopQA's possible answers,
    each stripped, at least min_alias characters, without repeats), prompt, prefix, source 'popqa'}; prompt and prefix
    as in build_facts. Dropped: a relation with no template; a row with no subject, no id or no answer; a (relation,
    subject) seen with two answer ids. Then build_facts' caps, by answer id: at least min_answers ids in a relation, at
    most max_per_answer facts per id and max_per_relation per relation (seeded samples). Sorted by relation, then
    subject; ids are left to the caller, which numbers the pooled set."""
    seen: dict[tuple[str, str], dict] = {}
    clash: set[tuple[str, str]] = set()
    for r in rows:
        prop, subj = (r.get("prop") or "").strip(), (r.get("subj") or "").strip()
        obj, oid = (r.get("obj") or "").strip(), (r.get("obj_id") or "").strip()
        if prop not in templates or not subj or not oid:
            continue
        try:
            extra = json.loads(r.get("possible_answers") or "[]")
        except ValueError:
            extra = []
        answers: list[str] = []
        for a in [obj] + [x for x in (extra if isinstance(extra, list) else []) if isinstance(x, str)]:
            a = a.strip()
            if len(a) >= min_alias and a not in answers:
                answers.append(a)
        if not answers:
            continue
        key = (prop, subj)
        if key in seen and seen[key]["answer_id"] != oid:
            clash.add(key)
            continue
        seen.setdefault(key, {"subject": subj, "answer": answers[0], "answer_id": oid, "answers": answers})
    by_rel: dict[str, list[dict]] = defaultdict(list)
    for (prop, subj), f in seen.items():
        if (prop, subj) not in clash:
            by_rel[prop].append(f)
    facts = []
    for prop in sorted(by_rel):
        items = sorted(by_rel[prop], key=lambda f: f["subject"])
        per: dict[str, list[dict]] = defaultdict(list)
        for f in items:
            per[f["answer_id"]].append(f)
        if len(per) < min_answers:
            continue
        rng = random.Random(f"{seed}:pq:{prop}")
        kept = []
        for aid in sorted(per):
            v = per[aid]
            kept += v if len(v) <= max_per_answer else rng.sample(v, max_per_answer)
        if len(kept) > max_per_relation:
            kept = random.Random(f"{seed}:pq:{prop}:rel").sample(kept, max_per_relation)
        t = templates[prop]
        head = t[: t.index("{}")]
        for f in sorted(kept, key=lambda f: f["subject"]):
            facts.append({"relation": f"pq:{prop}", "subject": f["subject"], "answer": f["answer"],
                          "answer_id": f["answer_id"], "answers": f["answers"], "source": "popqa",
                          "prompt": lead + t.replace("{}", f["subject"]), "prefix": lead + head + f["subject"]})
    return facts


def distinct_answers(f: dict, g: dict, *, min_len: int = 2) -> bool:
    """Two facts' answers differ: different answer ids (for CounterFact, the answer itself), and no accepted form of
    either fact would be scored as the other's answer by matches_any (same form, or one form a word-boundary prefix of
    the other: "pop" against "pop rock"). Before the cold read of 1 Dec 2026 only identical forms were refused, so a
    recipient that gave its own answer could be scored as giving the donor's."""
    if _answer_id(f) == _answer_id(g):
        return False
    fa, ga = _answers(f), _answers(g)
    return not (any(matches_any(a, ga, min_len=min_len) for a in fa)
                or any(matches_any(a, fa, min_len=min_len) for a in ga))


def forms_in_text(forms: list[str], text: str) -> bool:
    """True when one of the forms appears in the text as whole words, any case."""
    for a in forms:
        a = a.strip()
        if a and re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", text, re.IGNORECASE):
            return True
    return False


def split_of(subject: str, fractions: dict[str, float]) -> str:
    """'train', 'val' or 'test' from the sha256 of the subject, so a subject sits in one split for every model pair."""
    u = int(hashlib.sha256(subject.encode("utf-8")).hexdigest()[:12], 16) / float(16 ** 12)
    if u < fractions["train"]:
        return "train"
    if u < fractions["train"] + fractions["val"]:
        return "val"
    return "test"


def subject_last_index(prefix_ids: list[int], prompt_ids: list[int]) -> int | None:
    """The index, in the prompt's tokens, of the subject's last token: the prefix (template head plus subject) must
    tokenize as the prompt's first tokens; otherwise the boundary moved and the fact is dropped (None)."""
    n = len(prefix_ids)
    if n == 0 or n >= len(prompt_ids) or prompt_ids[:n] != prefix_ids:
        return None
    return n - 1


def make_swaps(facts: list[dict], ids: list[int], *, seed: int, n_max: int | None) -> list[tuple[int, int]]:
    """Swap pairs (recipient fact, donor fact) among `ids`: the same relation, different answers. Each recipient fact
    gets one donor, drawn with a seeded generator, among facts whose answers differ (distinct_answers) and whose
    answer does not appear in the recipient's subject (a recipient could copy it from its own prompt; added after the
    cold read of 1 Dec 2026); recipients without a possible donor are left out. At most n_max pairs (a seeded sample) when n_max is set. A pair asks: with the donor subject's key in place of the recipient
    subject's, does the recipient model give the donor fact's answer?"""
    by_rel: dict[str, list[int]] = defaultdict(list)
    for i in sorted(ids):
        by_rel[facts[i]["relation"]].append(i)
    rng = random.Random(seed)
    pairs = []
    for rel in sorted(by_rel):
        members = by_rel[rel]
        for r in members:
            options = [d for d in members if distinct_answers(facts[r], facts[d])
                       and not forms_in_text(_answers(facts[d]), facts[r].get("subject", ""))]
            if options:
                pairs.append((r, rng.choice(options)))
    if n_max is not None and len(pairs) > n_max:
        pairs = sorted(random.Random(seed + 1).sample(pairs, n_max))
    return pairs


def answer_in_subject(fact: dict) -> bool:
    """True when the fact's answer appears in its subject as whole words, any case (a car model named after its maker). The
    recipient can then read its own answer off the subject's other tokens whatever key is written at the last one, so
    the swap cannot show what the key carries. Mend 2 (1 Dec 2026) leaves such facts out of every fit, validation and
    test. Since mend 3, any accepted form of the answer counts."""
    return forms_in_text(_answers(fact), fact["subject"])


def subject_tokens(fact: dict, count) -> int:
    """How many tokens the subject takes, by `count` (a text -> its number of tokens, with no special tokens): the
    subject with a leading space when the template puts a space before it, else the subject alone (the rule of the floor
    breakdown of 1 Dec). Mend 2 grades only swaps whose two subjects take at most config facts.max_subject_tokens."""
    head = fact["prefix"][: len(fact["prefix"]) - len(fact["subject"])]
    return count((" " if head.endswith(" ") else "") + fact["subject"])


def layer_grid(n_layers: int, *, first: int, step: int, max_frac: float) -> list[int]:
    """Swap layers, numbered 1..L (layer l is the output of the model's l-th block): every layer up to `first`, then
    every `step`-th layer up to max_frac of the depth."""
    top = int(math.floor(max_frac * n_layers))
    grid = list(range(1, first + 1)) + list(range(first + step, top + 1, step))
    return [layer for layer in grid if layer <= top]


# ------------------------------------------------------------------------------------------------------------ maps


def fit_map(xa: "torch.Tensor", xb: "torch.Tensor") -> dict:
    """The post's map from donor keys `xa` (n x dA) to recipient keys `xb` (n x dB), rows paired by fact:
    z_B = mu_B + s R (z_A - mu_A), with R = U V^T from the thin SVD of the cross-covariance (centred xb)^T (centred xa)
    (a rotation, or a semi-orthogonal map when the widths differ) and s = ||centred xb||_F / ||centred xa||_F. In
    float32 on the tensors' device."""
    import torch

    xa, xb = xa.float(), xb.float()
    mu_a, mu_b = xa.mean(0), xb.mean(0)
    ca, cb = xa - mu_a, xb - mu_b
    u, _, vh = torch.linalg.svd(cb.T @ ca, full_matrices=False)
    rot = u @ vh  # dB x dA
    s = (cb.norm() / ca.norm()).item()
    return {"mu_a": mu_a, "mu_b": mu_b, "R": rot, "s": s}


def apply_map(m: dict, za: "torch.Tensor") -> "torch.Tensor":
    """Donor keys (k x dA) into the recipient's space (k x dB)."""
    import torch

    return m["mu_b"] + m["s"] * (za.float() - m["mu_a"]) @ m["R"].T


def random_map(m: dict, seed: int) -> dict:
    """Control: the same means and scale, a random semi-orthogonal R of the same shape (QR of a Gaussian matrix)."""
    import torch

    db, da = m["R"].shape
    g = torch.Generator().manual_seed(seed)
    big, small = max(db, da), min(db, da)
    q, r = torch.linalg.qr(torch.randn(big, small, generator=g))
    q = q * torch.sign(torch.diagonal(r))  # a uniform draw, not one biased by QR's sign convention
    rot = q if db >= da else q.T
    return {**m, "R": rot.to(m["R"].device, m["R"].dtype)}


def shuffled_map(xa: "torch.Tensor", xb: "torch.Tensor", seed: int) -> dict:
    """Control: the same fit with the donor's rows shuffled (a seeded random permutation, so about one row is
    expected to keep its own subject; immaterial at hundreds of rows)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(xa.shape[0], generator=g)
    return fit_map(xa[perm.to(xa.device)], xb)


def orth_error(rot: "torch.Tensor") -> float:
    """How far a fitted R is from semi-orthogonal: the largest entry of |R R^T - I| (R of shape dB x dA with dB <= dA)
    or of |R^T R - I| (dB > dA). An inaccurate GPU SVD on a large matrix would show here."""
    import torch

    r = rot.float()
    g = r @ r.T if r.shape[0] <= r.shape[1] else r.T @ r
    return float((g - torch.eye(g.shape[0], device=g.device)).abs().max())


def mutual_knn(xa: "torch.Tensor", xb: "torch.Tensor", k: int) -> float:
    """Mutual k-NN (Huh et al. 2024): for each row, the share of its k nearest neighbours by cosine (itself excluded) in
    xa that are also among its k nearest in xb, averaged over rows. With n rows, k is cut to n - 1; under 2 rows, nan."""
    import torch

    n = xa.shape[0]
    if n < 2:
        return float("nan")
    k = min(k, n - 1)

    def knn(x):
        x = torch.nn.functional.normalize(x.float(), dim=1)
        s = x @ x.T
        s.fill_diagonal_(-float("inf"))
        return s.topk(k, dim=1).indices
    na, nb = knn(xa), knn(xb)
    hits = (na.unsqueeze(2) == nb.unsqueeze(1)).any(dim=2).float().sum()
    return (hits / (n * k)).item()


# ------------------------------------------------------------------------------------------------------------ scores

ARTICLES = ("a ", "an ", "the ")


def _strip_article(s: str) -> str:
    s = s.lstrip()
    low = s.lower()
    for a in ARTICLES:
        if low.startswith(a):
            return s[len(a):].lstrip()
    return s


def answer_matches(text: str, answer: str) -> bool:
    """A continuation counts when, leading whitespace and one leading article (a, an, the; any case) stripped from both,
    it starts with the answer (the rest case as written): "The occupation of X is" -> " a politician" matches
    "politician"."""
    a = _strip_article(answer)
    return bool(a) and _strip_article(text).startswith(a)


def matches_any(text: str, answers: list[str], *, min_len: int = 2) -> bool:
    """Mend 3's match, for recall and for swaps alike: leading whitespace and one leading article stripped from both and
    case ignored, the continuation starts with one of the accepted forms (forms shorter than min_len characters are
    ignored), and the form ends there or is followed by a character that is not a letter or digit ("US" does not
    match "USSR")."""
    t = _strip_article(text).lower()
    for a in answers:
        a = _strip_article(a).lower()
        if len(a) >= min_len and t.startswith(a) and (len(t) == len(a) or not t[len(a)].isalnum()):
            return True
    return False


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson 95% interval for k of n, as proportions."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def mcnemar_p(b: int, c: int) -> float:
    """The exact two-sided McNemar test for two reads of the same swaps: b swaps hit under the first read only, c under
    the second only. Under no difference each such swap is a fair coin; the p-value is twice the binomial tail of the
    smaller count, at most 1."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2.0 * tail)


def fit_size_named(alt_pct: float, rotated_pct: float, alt_only: int, rotated_only: int, *, min_points: float,
                   alpha: float) -> bool:
    """The reading rule fixed before the graded run (after the second cold read, 1 Dec 2026): a pair's miss is put down
    to the fit's size only when the map fit on more facts reads at least min_points above the graded rotated number on
    the same swaps, and the exact McNemar test on the swaps the two reads split gives p below alpha."""
    return alt_pct - rotated_pct >= min_points and alt_only > rotated_only and mcnemar_p(alt_only, rotated_only) < alpha


def participation_ratio(x: "torch.Tensor") -> float:
    """Effective rank of centred rows: (sum of squared singular values)^2 / sum of their fourth powers."""
    import torch

    s = torch.linalg.svdvals(x.float() - x.float().mean(0))
    s2 = s ** 2
    return (s2.sum() ** 2 / (s2 ** 2).sum()).item()


def grade_pair(result: dict, target: dict, bands: dict) -> dict:
    """One pair against its published numbers. result: test accuracies in percent (rotated, self_swap, and the two
    controls); target: {rotated, self_swap}. Three items, each 'match', 'near' or 'fail':
      controls   the larger control at most bands.controls.match (near: at most .near);
      retention  rotated / self_swap inside bands.retention.match (near: inside .near);
      rotated    within bands.rotated.match points of the target (near: within .near).
    The pair is 'match' if all three match, 'fail' if any fails, 'near' otherwise."""
    ctrl = max(result["random"], result["shuffled"])
    ret = result["rotated"] / result["self_swap"] if result["self_swap"] > 0 else float("nan")
    diff = result["rotated"] - target["rotated"]
    b = bands
    items = {
        "controls": "match" if ctrl <= b["controls"]["match"] else "near" if ctrl <= b["controls"]["near"] else "fail",
        "retention": ("match" if b["retention"]["match"][0] <= ret <= b["retention"]["match"][1] else
                      "near" if b["retention"]["near"][0] <= ret <= b["retention"]["near"][1] else "fail"),
        "rotated": ("match" if abs(diff) <= b["rotated"]["match"] + 1e-9 else
                    "near" if abs(diff) <= b["rotated"]["near"] + 1e-9 else "fail"),
    }
    if math.isnan(ret):
        items["retention"] = "fail"
    grade = "fail" if "fail" in items.values() else "match" if all(v == "match" for v in items.values()) else "near"
    return {"grade": grade, "items": items, "control_max": ctrl, "retention": ret, "rotated_minus_target": diff}


def grade_all(pair_grades: dict[str, dict], *, n_pairs: int, min_match: int) -> dict:
    """K8 as a whole: 'pass' if every pair is graded, none fails and at least min_match match; 'fail' if any pair
    fails; 'near' if none fails but fewer match; 'incomplete' if a pair is missing and none has failed."""
    grades = [g["grade"] for g in pair_grades.values()]
    counts = {k: grades.count(k) for k in ("match", "near", "fail")}
    if counts["fail"]:
        outcome = "fail"
    elif len(grades) < n_pairs:
        outcome = "incomplete"
    elif counts["match"] >= min_match:
        outcome = "pass"
    else:
        outcome = "near"
    return {"outcome": outcome, "counts": counts}


# ------------------------------------------------------------------------------------------------------------ design


def usable_ceilings(pairs: list[dict], bands: dict, retention: float) -> dict[str, float]:
    """Mend 2's usable ceiling per recipient model, in percent: with the post's median retention, a faithful recipe can
    land inside the rotated band only if the recipient's self-swap ceiling is at least (the post's rotated number less
    the band) / retention; a model that receives in several pairs takes the largest."""
    out: dict[str, float] = {}
    for p in pairs:
        need = (p["rotated"] - bands["rotated"]["match"]) / retention
        out[p["recipient"]] = max(out.get(p["recipient"], 0.0), need)
    return out


def design_key(d: dict) -> str:
    return f"{d['source']}/{d['lengths']}"


def choose_design(order: list[dict], swaps: dict[str, dict[str, int]], ceilings: dict[str, dict[str, float]],
                  need: dict[str, float], min_swaps: int) -> dict:
    """Mend 3's rule, fixed before the floors it reads: the first design in `order` (each {source, lengths}) whose
    graded test swaps reach min_swaps for every pair (swaps[key][pair]) and whose floor ceiling reaches the usable
    ceiling for every recipient (ceilings[key][model] >= need[model]). Returns {design: the first such, or None; why:
    per design, the pairs short of swaps and the models short of ceiling}."""
    why = {}
    chosen = None
    for d in order:
        k = design_key(d)
        few = sorted(p for p, n in swaps[k].items() if n < min_swaps)
        low = sorted(m for m, c in need.items() if ceilings[k].get(m, 0.0) < c)
        why[k] = {"pairs_short_of_swaps": few, "models_short_of_ceiling": low}
        if chosen is None and not few and not low:
            chosen = d
    return {"design": chosen, "why": why}
