"""K8-kinds, the pure parts: does the map of calibration K8 (Plato's Key in the lab's hands) carry people and works
when the kinds of fact are weighted alike in its fit, or when the kind was never in its fit? README.md has the
question, the design and the rules; config.yaml every setting. K8's own pure parts (calibration/k8_platos_key/k8.py,
graded and frozen) are imported, never edited; app.py runs these functions on Modal. Claude (Opus 5.5) wrote this
file, 1 Dec 2026.

What is here, all free of models and GPUs except the two torch functions (tests/test_k8_kinds.py checks each):
  kinds    which kind a relation's facts belong to (places, works, people, other: by what the subject is), and the
           fold a subject falls in;
  maps     K8's map with a weight per row (equal total weight for each kind), and the share of a key's energy that
           lies in the span of the keys a map was fit on;
  reads    a pair's reads by group (hits, Wilson intervals, retention with a bootstrap interval, the larger control),
           the outcome of each fit against K8's retention lines, the line's reading, the paired comparisons and the
           span reading, each by the rule config.yaml fixes.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter

import k8 as K  # calibration/k8_platos_key/k8.py: Wilson intervals and the exact McNemar test

GROUPS = ("places", "primary", "works", "people")

# ------------------------------------------------------------------------------------------------------------ kinds


def kind_of(relation: str, kinds: dict[str, list[str]]) -> str:
    """The kind of a relation's facts (config kinds; PopQA relation names, with or without K8's 'pq:' prefix). A
    relation in no kind is an error: every relation is placed before anything is read."""
    name = relation[3:] if relation.startswith("pq:") else relation
    found = [k for k, rels in kinds.items() if name in rels]
    if len(found) != 1:
        raise KeyError(f"relation {relation!r} is in {len(found)} kinds, not one")
    return found[0]


def in_group(kind: str, group: str) -> bool:
    """places; primary (every kind but places: people and works, and 'other' if any); works; people."""
    if group == "places":
        return kind == "places"
    if group == "primary":
        return kind != "places"
    if group in ("works", "people"):
        return kind == group
    raise KeyError(group)


def fold_of(subject: str, n_folds: int, salt: str) -> int:
    """The fold of a subject, from the sha256 of 'salt:subject' (independent of K8's split, which uses the subject
    alone), so a subject sits in one fold for every pair."""
    return int(hashlib.sha256(f"{salt}:{subject}".encode("utf-8")).hexdigest()[:12], 16) % n_folds


def kind_weights(kinds_of_rows: list[str]) -> list[float]:
    """A weight per row giving every kind present the same total weight, summing to 1: a row of kind k gets
    1 / (number of kinds present x rows of kind k)."""
    n = Counter(kinds_of_rows)
    return [1.0 / (len(n) * n[k]) for k in kinds_of_rows]


# ------------------------------------------------------------------------------------------------------------ maps


def fit_map_weighted(xa: "torch.Tensor", xb: "torch.Tensor", w) -> dict:
    """K8's map (k8.fit_map) as a weighted least-squares fit: with weights w (normalised to sum 1), the weighted means
    mu_a and mu_b, R = U V^T from the thin SVD of sum_i w_i (xb_i - mu_b)(xa_i - mu_a)^T, and
    s = sqrt(sum_i w_i ||xb_i - mu_b||^2 / sum_i w_i ||xa_i - mu_a||^2). Equal weights give k8.fit_map's map (exactly
    where the cross-covariance has full rank; with fewer rows than dimensions, R is fixed by the data only on the
    rows' span and both fits take whatever completion the SVD returns). In float32 on the tensors' device."""
    import torch

    xa, xb = xa.float(), xb.float()
    w = torch.as_tensor(w, dtype=torch.float32, device=xa.device)
    w = w / w.sum()
    mu_a, mu_b = (w[:, None] * xa).sum(0), (w[:, None] * xb).sum(0)
    ca, cb = xa - mu_a, xb - mu_b
    u, _, vh = torch.linalg.svd((cb * w[:, None]).T @ ca, full_matrices=False)
    rot = u @ vh
    s = math.sqrt(float((w * (cb ** 2).sum(1)).sum()) / float((w * (ca ** 2).sum(1)).sum()))
    return {"mu_a": mu_a, "mu_b": mu_b, "R": rot, "s": s}


def span_share(x_train: "torch.Tensor", z: "torch.Tensor", rel_tol: float = 1e-4) -> tuple["torch.Tensor", int]:
    """For each row of z, the share of its energy about the training rows' mean that lies in the span of the centred
    training rows (the subspace on which the data fix a map's R), and that span's numerical rank (singular values
    above rel_tol times the largest). Returns (shares, rank); a row equal to the mean has share 0."""
    import torch

    x = x_train.float()
    mu = x.mean(0)
    _, s, vh = torch.linalg.svd(x - mu, full_matrices=False)
    r = int((s > s[0] * rel_tol).sum())
    zc = z.float().to(x.device) - mu
    proj = zc @ vh[:r].T
    den = (zc ** 2).sum(1)
    return torch.where(den > 0, (proj ** 2).sum(1) / den.clamp_min(1e-30), torch.zeros_like(den)), r


# ------------------------------------------------------------------------------------------------------------ reads


def _pct(k: int, n: int) -> dict:
    lo, hi = K.wilson(k, n)
    return {"k": k, "n": n, "pct": 100.0 * k / n if n else float("nan"), "ci": [100 * lo, 100 * hi]}


def ratio_ci(num: list[bool], den: list[bool], *, n_boot: int, seed: int) -> list[float]:
    """A percentile 95% interval for sum(num) / sum(den) over the same swaps, resampling swaps with replacement
    (seeded); a resample with no den hit is skipped."""
    n = len(num)
    if n == 0:
        return [float("nan"), float("nan")]
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        d = sum(den[i] for i in idx)
        if d:
            vals.append(sum(num[i] for i in idx) / d)
    if not vals:
        return [float("nan"), float("nan")]
    vals.sort()
    return [vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]]


def read_pair(rows: list[dict], *, fits: list[str], reads: list[str], min_self: int, n_boot: int, seed: int) -> dict:
    """One pair's reads by group. rows: one per swap, {kind, relation, hits: {read: bool}} where reads are the fits
    (natural, balanced, held_out) and self_swap, random, shuffled, noop. Per group: each read's hits with a Wilson
    interval; each fit's retention (its hits over the self-swap's, on the same swaps) with a bootstrap interval; the
    larger control (random or shuffled, percent); readable (self-swap hits at least min_self)."""
    out = {}
    for g in GROUPS:
        sub = [r for r in rows if in_group(r["kind"], g)]
        hits = {x: [bool(r["hits"][x]) for r in sub] for x in reads}
        self_k = sum(hits["self_swap"])
        out[g] = {"n": len(sub), "reads": {x: _pct(sum(h), len(h)) for x, h in hits.items()},
                  "retention": {f: (sum(hits[f]) / self_k if self_k else float("nan")) for f in fits},
                  "retention_ci": {f: ratio_ci(hits[f], hits["self_swap"], n_boot=n_boot, seed=seed) for f in fits},
                  "control_max": max(_pct(sum(hits["random"]), len(sub))["pct"] if sub else float("nan"),
                                     _pct(sum(hits["shuffled"]), len(sub))["pct"] if sub else float("nan")),
                  "readable": self_k >= min_self}
    return out


def outcome(rets: list[float], readable: list[bool], *, match: float, near: float, min_pairs: int) -> str:
    """One fit's outcome on a group over the pairs, against K8's retention lines: 'not read' if fewer than min_pairs
    pairs are readable; 'carries at match' if at least min_pairs readable pairs reach `match`; 'carries at near' if at
    least min_pairs reach `near`; 'does not carry' if at least min_pairs fall under `near`; 'split' otherwise."""
    ok = [r for r, rd in zip(rets, readable) if rd and not math.isnan(r)]
    if len(ok) < min_pairs:
        return "not read"
    if sum(r >= match for r in ok) >= min_pairs:
        return "carries at match"
    if sum(r >= near for r in ok) >= min_pairs:
        return "carries at near"
    if sum(r < near for r in ok) >= min_pairs:
        return "does not carry"
    return "split"


CARRIES = ("carries at match", "carries at near")
LEVEL = {"carries at match": 3, "carries at near": 2, "split": 1, "does not carry": 0, "not read": -1}


def line_reading(outcomes: dict[str, str]) -> dict:
    """The line's reading from the three fits' outcomes on the primary group, by the rule fixed beforehand:
      held_out     the held-out fit carries (a map carries a kind it never saw);
      kind_in_fit  else the balanced or the natural fit carries (the kind must be in the fit);
      none         else every fit does not carry;
      unsettled    else (a fit is split or not read, and none carries).
    The fit later steps use, when one carries: balanced if its outcome is at least the natural fit's level (match >
    near > split > does not carry > not read), else natural."""
    if outcomes["held_out"] in CARRIES or outcomes["balanced"] in CARRIES or outcomes["natural"] in CARRIES:
        later = "balanced" if LEVEL[outcomes["balanced"]] >= LEVEL[outcomes["natural"]] else "natural"
        return {"reading": "held_out" if outcomes["held_out"] in CARRIES else "kind_in_fit", "later_fit": later}
    if all(outcomes[f] == "does not carry" for f in FITS):
        return {"reading": "none", "later_fit": None}
    return {"reading": "unsettled", "later_fit": None}


def compare(a: list[bool], b: list[bool]) -> dict:
    """Two reads of the same swaps: hits under a only, under b only, and the exact McNemar p."""
    a_only = sum(x and not y for x, y in zip(a, b))
    b_only = sum(y and not x for x, y in zip(a, b))
    return {"a_only": a_only, "b_only": b_only, "p": K.mcnemar_p(a_only, b_only)}


def better(per_pair: list[dict], self_hits: list[int], *, min_pairs: int, min_share: float, alpha: float) -> dict:
    """Whether read a beats read b over the pairs (per_pair: compare() per pair, a against b): a has more hits in at
    least min_pairs pairs, and summed over the pairs a's extra hits are at least min_share of the summed self-swap
    hits with the exact McNemar p on the summed counts below alpha (the pairs share facts, so this p is optimistic;
    the count of pairs is the guard)."""
    wins = sum(c["a_only"] > c["b_only"] for c in per_pair)
    a_only, b_only = sum(c["a_only"] for c in per_pair), sum(c["b_only"] for c in per_pair)
    share = (a_only - b_only) / sum(self_hits) if sum(self_hits) else float("nan")
    p = K.mcnemar_p(a_only, b_only)
    return {"pairs_ahead": wins, "a_only": a_only, "b_only": b_only, "share_of_self": share, "p": p,
            "holds": wins >= min_pairs and share >= min_share and a_only > b_only and p < alpha}


def span_reading(per_pair: list[dict], *, min_pairs: int) -> dict:
    """The span account's three predictions over the pairs. per_pair: {places_nat, primary_nat, primary_held,
    hit_nat, miss_nat}: the mean share under the natural fold fits of places' and the primary group's donors, the
    primary donors' mean share under the held-out fits, and, among primary swaps whose self-swap hit, the mean share
    of the natural fit's hits and of its misses (None when either is empty).
      s1  primary < places under the natural fits;
      s2  held-out < natural for the primary donors;
      s3  hits > misses.
    'supports' if s1 and s3 each hold in at least min_pairs pairs; 'against' if s1 fails in at least min_pairs pairs;
    'unclear' otherwise."""
    def both(p, a, b):
        return p.get(a) is not None and p.get(b) is not None

    s1 = sum(both(p, "primary_nat", "places_nat") and p["primary_nat"] < p["places_nat"] for p in per_pair)
    s1_fails = sum(both(p, "primary_nat", "places_nat") and p["primary_nat"] >= p["places_nat"] for p in per_pair)
    s2 = sum(both(p, "primary_held", "primary_nat") and p["primary_held"] < p["primary_nat"] for p in per_pair)
    s3 = sum(both(p, "hit_nat", "miss_nat") and p["hit_nat"] > p["miss_nat"] for p in per_pair)
    if s1 >= min_pairs and s3 >= min_pairs:
        r = "supports"
    elif s1_fails >= min_pairs:
        r = "against"
    else:
        r = "unclear"
    return {"s1_pairs": s1, "s2_pairs": s2, "s3_pairs": s3, "reading": r}


def mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else None


# ------------------------------------------------------------------------------------------------------------ verdict

FITS = ("natural", "balanced", "held_out")
READS = ("natural", "balanced", "held_out", "self_swap", "random", "shuffled", "noop")


def _span_of_pair(rows: list[dict]) -> dict:
    prim = [r for r in rows if in_group(r["kind"], "primary")]
    carried = [r for r in prim if r["hits"]["self_swap"]]
    hit = [r["span"]["natural"] for r in carried if r["hits"]["natural"]]
    miss = [r["span"]["natural"] for r in carried if not r["hits"]["natural"]]
    return {"places_nat": mean([r["span"]["natural"] for r in rows if in_group(r["kind"], "places")]),
            "primary_nat": mean([r["span"]["natural"] for r in prim]),
            "primary_held": mean([r["span"]["held_out"] for r in prim]),
            "hit_nat": mean(hit), "miss_nat": mean(miss), "n_hit": len(hit), "n_miss": len(miss)}


def _by_relation(rows: list[dict]) -> dict:
    out = {}
    for rel in sorted({r["relation"] for r in rows}):
        sub = [r for r in rows if r["relation"] == rel]
        out[rel] = {"kind": sub[0]["kind"], "n": len(sub),
                    **{x: sum(bool(r["hits"][x]) for r in sub) for x in READS}}
    return out


def assess(kc: dict, records: dict[str, dict | None]) -> dict:
    """The check's verdict from its pair records (name 'donor->recipient' -> what app.kinds_pair returned, or None
    when missing), by config kc's rules. A record is used only if its own donor, recipient and layers are the
    config's; a missing record makes the verdict 'incomplete', never a silent pass (K8's grade check, minor items 1
    and 2). Status: 'invalid' (a no-op, anchor, input or record check failed), 'incomplete', 'chance_limited' (the
    pooled larger control on the primary group passes rules.chance_max) or 'read'; only 'read' gives the line's
    reading."""
    rules, val = kc["rules"], kc["validity"]
    bs = rules["bootstrap"]
    pairs, why, missing = {}, [], []
    for t in kc["pairs"]:
        name = f"{t['donor']}->{t['recipient']}"
        p = records.get(name)
        if p is None:
            missing.append(name)
            continue
        own = [p.get("donor"), p.get("recipient"), p.get("la"), p.get("lb")]
        if own != [t["donor"], t["recipient"], t["la"], t["lb"]] or p.get("n_limit"):
            why.append(f"{name}: the record is of {own} (n_limit {p.get('n_limit')})")
            continue
        rows = p["rows"]
        noop = sum(bool(r["hits"]["noop"]) for r in rows) / len(rows) if rows else 0.0
        k8_k, k8_n = t["k8_rotated"]
        tol = max(val["anchor_tolerance"]["hits"], math.floor(val["anchor_tolerance"]["share"] * k8_n))
        anchor_ok = p["anchor"]["n"] == k8_n and abs(p["anchor"]["k"] - k8_k) <= tol
        inp = p.get("inputs", {})
        inputs_ok = inp.get("facts_sha256") == kc["base"]["facts_sha256"] and all(
            inp.get("keys_sha256", {}).get(m) == kc["base"]["keys_sha256"][m] for m in (t["donor"], t["recipient"]))
        if noop < val["noop_min"]:
            why.append(f"{name}: no-op {noop:.4f} under {val['noop_min']}")
        if not anchor_ok:
            why.append(f"{name}: anchor {p['anchor']['k']}/{p['anchor']['n']} against K8's {k8_k}/{k8_n} "
                       f"(tolerance {tol})")
        if not inputs_ok:
            why.append(f"{name}: a facts or keys file differs from K8's")
        groups = read_pair(rows, fits=list(FITS), reads=list(READS), min_self=rules["min_self_hits"],
                           n_boot=bs["n"], seed=bs["seed"])
        prim = [r for r in rows if in_group(r["kind"], "primary")]
        col = {x: [bool(r["hits"][x]) for r in prim] for x in READS}
        pairs[name] = {"groups": groups, "noop_all": noop, "swaps": len(rows),
                       "anchor": {**p["anchor"], "k8": [k8_k, k8_n], "tolerance": tol, "ok": anchor_ok},
                       "inputs_ok": inputs_ok,
                       "compare_primary": {"balanced_vs_natural": compare(col["balanced"], col["natural"]),
                                           "natural_vs_held_out": compare(col["natural"], col["held_out"])},
                       "span": _span_of_pair(rows), "by_relation": _by_relation(rows), "counts": p.get("counts"),
                       "folds": p.get("folds"), "held_out_fits": p.get("held_out"), "gpu": p.get("gpu"),
                       "seconds": p.get("seconds")}
    names = list(pairs)
    mp = rules["min_pairs"]
    outcomes = {g: {f: outcome([pairs[n]["groups"][g]["retention"][f] for n in names],
                               [pairs[n]["groups"][g]["readable"] for n in names],
                               match=rules["retention"]["match"], near=rules["retention"]["near"], min_pairs=mp)
                    for f in FITS} for g in GROUPS}
    n_prim = sum(pairs[n]["groups"]["primary"]["n"] for n in names)
    pooled = {c: (100.0 * sum(pairs[n]["groups"]["primary"]["reads"][c]["k"] for n in names) / n_prim
                  if n_prim else float("nan")) for c in ("random", "shuffled")}
    chance = {"pooled_primary": pooled, "max": max(pooled.values()), "line": rules["chance_max"],
              "ok": max(pooled.values()) <= rules["chance_max"]}
    if why:
        status = "invalid"
    elif missing:
        status = "incomplete"
    elif not chance["ok"]:
        status = "chance_limited"
    else:
        status = "read"
    line = line_reading(outcomes["primary"]) if status == "read" else None
    meanings = kc["decision"]["meaning"]
    meaning = meanings[line["reading"]] if line else meanings.get(status, "incomplete: a pair record is missing")
    self_hits = [pairs[n]["groups"]["primary"]["reads"]["self_swap"]["k"] for n in names]
    bt = rules["better"]
    comparisons = {
        "balance_helps": better([pairs[n]["compare_primary"]["balanced_vs_natural"] for n in names], self_hits,
                                min_pairs=bt["min_pairs"], min_share=bt["min_share"], alpha=bt["alpha"]),
        "kind_in_fit_helps": better([pairs[n]["compare_primary"]["natural_vs_held_out"] for n in names], self_hits,
                                    min_pairs=bt["min_pairs"], min_share=bt["min_share"], alpha=bt["alpha"])}
    span = span_reading([pairs[n]["span"] for n in names], min_pairs=mp) if names else None
    return {"status": status, "why": why, "missing": missing, "outcomes": outcomes, "line": line,
            "meaning": meaning, "chance": chance, "comparisons": comparisons, "span": span, "pairs": pairs}
