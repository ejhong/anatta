"""K8-kinds, the pure parts: does the map of calibration K8 (Plato's Key in the lab's hands) carry people and works
when the kinds of fact are weighted alike in its fit, or when the kind was never in its fit? README.md has the
question, the design and the rules; config.yaml every setting. K8's own pure parts (calibration/k8_platos_key/k8.py,
graded and frozen) are imported, never edited; app.py runs these functions on Modal. Claude (Opus 5.5) wrote this
file, 1 Dec 2026.

What is here, all free of models and GPUs except the two torch functions (tests/test_k8_kinds.py checks each):
  kinds    which kind a relation's facts belong to (places, works, people, other: by what the subject is), the fold a
           subject falls in, every set a pair fits on or reads (build_sets) and the out-of-sample check on them;
  maps     K8's map with a weight per row (equal total weight for each kind), and the share of a key's energy that
           lies in the span of the keys a map was fit on;
  reads    a pair's validity, its reads by group (hits, Wilson intervals, retention with a bootstrap interval, each
           fit's own control), the outcome of each fit against K8's retention lines, the line's reading, the paired
           comparisons and the span reading, each by the rule config.yaml fixes.
Amended after the Opus cold read of 1 Dec 2026 (lab/ledger/checks/2026-12-01-k8-kinds-registration-opus-check.md),
before any pair was read: the sets moved here with a test; each fit's chance read in its own frame; the GPU type and
the self-swap on the anchor's swaps checked; nothing but the status printed when a run cannot be read; the later fit
chosen only among fits that carry; the span rule given a way to fail on s3.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter

import k8 as K  # calibration/k8_platos_key/k8.py: Wilson intervals and the exact McNemar test

GROUPS = ("places", "primary", "works", "people")
FITS = ("natural", "balanced", "held_out")  # the fits whose outcomes decide the line's reading
DESCRIBED = ("held_centred",)  # read and shown, never deciding: the held-out fit centred on its kind's own facts
CONTROLS = ("random", "shuffled", "random_balanced", "random_held", "random_held_centred")
MAPPED = FITS + DESCRIBED + CONTROLS  # every read through a map: one pass of generation each
READS = MAPPED + ("self_swap", "noop")
# Each fit's own controls (after the cold read: chance is read in each fit's frame, its means and scale, not only the
# natural fit's): a random rotation with the fit's means and scale (k8.random_map, K8's control seed), and for the
# natural fit also K8's fit on shuffled rows.
CONTROL_OF = {"natural": ("random", "shuffled"), "balanced": ("random_balanced",), "held_out": ("random_held",),
              "held_centred": ("random_held_centred",)}


def gpu_type(pin: str) -> str:
    """The GPU type of a pin ('H100!' asks Modal for an H100 and never an H200 in its place)."""
    return pin.rstrip("!")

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


def build_sets(facts: list[dict], kept: list[int], split: dict[int, str], kinds: dict[str, list[str]], *,
               n_folds: int, salt: str, swap_seed: int) -> dict:
    """Every set the check reads or fits on, for one pair (moved here from app.py after the cold read, so that it is
    tested). From K8's kept facts (`kept`, with K8's split of each), less K8's validation split:
      fold        each fact's fold (by subject);
      kind        each fact's kind;
      swaps       (recipient, donor, fold), made by k8.make_swaps within each fold;
      fold_train  per fold, the facts of the other folds (the natural and balanced fits and their controls);
      held_train  per kind, every fact not of that kind, less any fact whose subject is also a subject of that kind
                  (a subject under two templates with nothing before the slot has one key);
      held_shared per kind, how many facts that last rule left out;
      centre      per (kind, fold), the kind's facts in the other folds (the means the centred held-out read uses)."""
    nonval = [i for i in kept if split[i] != "val"]
    fold = {i: fold_of(facts[i]["subject"], n_folds, salt) for i in nonval}
    kind = {i: kind_of(facts[i]["relation"], kinds) for i in nonval}
    swaps = []
    for f in range(n_folds):
        ids = [i for i in nonval if fold[i] == f]
        swaps += [(r, d, f) for r, d in K.make_swaps(facts, ids, seed=swap_seed + f, n_max=None)]
    held_train, held_shared, centre = {}, {}, {}
    for k in sorted(set(kind.values())):
        subjects = {facts[i]["subject"] for i in nonval if kind[i] == k}
        held_shared[k] = sum(1 for i in nonval if kind[i] != k and facts[i]["subject"] in subjects)
        held_train[k] = [i for i in nonval if kind[i] != k and facts[i]["subject"] not in subjects]
        for f in range(n_folds):
            centre[(k, f)] = [i for i in nonval if kind[i] == k and fold[i] != f]
    return {"nonval": nonval, "fold": fold, "kind": kind, "swaps": swaps,
            "fold_train": {f: [i for i in nonval if fold[i] != f] for f in range(n_folds)},
            "held_train": held_train, "held_shared": held_shared, "centre": centre}


def out_of_sample_faults(facts: list[dict], sets: dict) -> list[str]:
    """Every way a swap could be read under a fit that saw it: a fact swapped with itself, or outside its fold, or a
    training fact (or a fact in the centred read's means) that shares a subject with either fact of the swap. app.py
    stops on any fault; the tests check none arises."""
    def subjects(ids):
        return {facts[i]["subject"] for i in ids}

    fold_s = {f: subjects(v) for f, v in sets["fold_train"].items()}
    held_s = {k: subjects(v) for k, v in sets["held_train"].items()}
    centre_s = {kf: subjects(v) for kf, v in sets["centre"].items()}
    faults = []
    for r, d, f in sets["swaps"]:
        s = {facts[r]["subject"], facts[d]["subject"]}
        k = sets["kind"][d]
        if r == d or sets["fold"][r] != f or sets["fold"][d] != f or sets["kind"][r] != k:
            faults.append(f"swap {r},{d}: itself, outside fold {f}, or across kinds")
        for name, seen in (("fold fit", fold_s[f]), ("held-out fit", held_s[k]), ("centre", centre_s[(k, f)])):
            if s & seen:
                faults.append(f"swap {r},{d}: its subject is in the {name}")
    return faults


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
    """One pair's reads by group. rows: one per swap, {kind, relation, hits: {read: bool}} over `reads` (the fits,
    the described centred read, self_swap, the controls, noop). Per group: each read's hits with a Wilson interval;
    each fit's retention (its hits over the self-swap's, on the same swaps) with a bootstrap interval; each fit's
    control (the larger of its own controls, CONTROL_OF, percent); readable (self-swap hits at least min_self)."""
    out = {}
    for g in GROUPS:
        sub = [r for r in rows if in_group(r["kind"], g)]
        hits = {x: [bool(r["hits"][x]) for r in sub] for x in reads}
        self_k = sum(hits["self_swap"])
        pct = {x: _pct(sum(h), len(h)) for x, h in hits.items()}
        out[g] = {"n": len(sub), "reads": pct,
                  "retention": {f: (sum(hits[f]) / self_k if self_k else float("nan")) for f in fits},
                  "retention_ci": {f: ratio_ci(hits[f], hits["self_swap"], n_boot=n_boot, seed=seed) for f in fits},
                  "control": {f: (max(pct[c]["pct"] for c in CONTROL_OF[f]) if sub else float("nan")) for f in fits},
                  "readable": self_k >= min_self}
    return out


def outcome(rets: list[float], readable: list[bool], *, match: float, near: float, min_pairs: int,
            chance_ok: bool = True) -> str:
    """One fit's outcome on a group over the pairs, against K8's retention lines: 'chance limited' if its pooled
    control passes the chance line (chance_ok false; after the cold read, each fit by its own control); 'not read'
    if fewer than min_pairs pairs are readable; 'carries at match' if at least min_pairs readable pairs reach
    `match`; 'carries at near' if at least min_pairs reach `near`; 'does not carry' if at least min_pairs fall under
    `near`; 'split' otherwise."""
    if not chance_ok:
        return "chance limited"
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
LEVEL = {"carries at match": 3, "carries at near": 2, "split": 1, "does not carry": 0, "not read": -1,
         "chance limited": -1}


def line_reading(outcomes: dict[str, str]) -> dict:
    """The line's reading from the three fits' outcomes on the primary group, by the rule fixed before any read
    (amended after the cold read):
      held_out     the held-out fit carries, and so does the balanced or the natural fit;
      kind_in_fit  the balanced or the natural fit carries, and the held-out fit does not;
      none         every fit does not carry;
      unsettled    anything else: a fit split, not read or chance limited with none carrying, or only the held-out
                   fit carrying (a fit that never saw the kind beating fits that hold it is itself a warning).
    The fit later steps use, chosen only among the balanced and natural fits that carry: balanced if it carries and
    its outcome is at least the natural fit's level, else natural."""
    inside = [f for f in ("balanced", "natural") if outcomes[f] in CARRIES]
    if inside:
        later = "balanced" if "balanced" in inside and LEVEL[outcomes["balanced"]] >= LEVEL[outcomes["natural"]] \
            else "natural"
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
      s2  held-out < natural for the primary donors (described: the held-out fits leave the kind out, so it is
          expected);
      s3  hits > misses.
    'supports' if s1 and s3 each hold in at least min_pairs pairs; 'against' if s1 or s3 fails (the opposite order
    holds) in at least min_pairs pairs (after the cold read: s1 is nearly given by the mix of kinds, so s3 must be able
    to fail it); 'unclear' otherwise. With s1 given, s3 alone would reach 4 of 5 pairs by chance about 19% of the time
    (6 in 32), more since the pairs share facts: 'supports' is a weak reading."""
    def both(p, a, b):
        return p.get(a) is not None and p.get(b) is not None

    s1 = sum(both(p, "primary_nat", "places_nat") and p["primary_nat"] < p["places_nat"] for p in per_pair)
    s1_fails = sum(both(p, "primary_nat", "places_nat") and p["primary_nat"] >= p["places_nat"] for p in per_pair)
    s2 = sum(both(p, "primary_held", "primary_nat") and p["primary_held"] < p["primary_nat"] for p in per_pair)
    s3 = sum(both(p, "hit_nat", "miss_nat") and p["hit_nat"] > p["miss_nat"] for p in per_pair)
    s3_fails = sum(both(p, "hit_nat", "miss_nat") and p["hit_nat"] <= p["miss_nat"] for p in per_pair)
    if s1 >= min_pairs and s3 >= min_pairs:
        r = "supports"
    elif s1_fails >= min_pairs or s3_fails >= min_pairs:
        r = "against"
    else:
        r = "unclear"
    return {"s1_pairs": s1, "s2_pairs": s2, "s3_pairs": s3, "s1_fails": s1_fails, "s3_fails": s3_fails,
            "reading": r}


def mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else None


# ------------------------------------------------------------------------------------------------------------ verdict


def anchor_tolerance(validity: dict, n: int) -> int:
    """max(hits, floor(share x swaps)): the anchor's tolerance on K8's graded test swaps."""
    return max(validity["anchor_tolerance"]["hits"], math.floor(validity["anchor_tolerance"]["share"] * n))


def pair_validity(kc: dict, t: dict, p: dict) -> list[str]:
    """Why one pair's record cannot be read (empty when it can), by config validity. The record must be of the
    config's pair and layers, and not the smoke's; the no-op at least noop_min on all its swaps; the anchor (K8's
    graded map on K8's graded test swaps) within the tolerance of K8's rotated hits, and the self-swap on the same
    swaps within the same of K8's self-swap hits (after the cold read: it uses no map, so it tells a fault in the hook
    or the selection from a map's rounding); the facts and keys files equal to K8's; and the GPU of the type K8 graded
    the pair on (after the cold read: with fewer facts than dimensions, R off the facts' span is set by rounding,
    which differs between GPU types)."""
    name = f"{t['donor']}->{t['recipient']}"
    own = [p.get("donor"), p.get("recipient"), p.get("la"), p.get("lb")]
    if own != [t["donor"], t["recipient"], t["la"], t["lb"]] or p.get("n_limit"):
        return [f"{name}: the record is of {own} (n_limit {p.get('n_limit')})"]
    val, why = kc["validity"], []
    rows = p.get("rows") or []
    noop = sum(bool(r["hits"]["noop"]) for r in rows) / len(rows) if rows else 0.0
    if noop < val["noop_min"]:
        why.append(f"{name}: no-op {noop:.4f} under {val['noop_min']}")
    a = p.get("anchor") or {}
    (k8_k, k8_n), (k8_s, _) = t["k8_rotated"], t["k8_self_swap"]
    tol = anchor_tolerance(val, k8_n)
    if a.get("n") != k8_n or a.get("k") is None or abs(a["k"] - k8_k) > tol:
        why.append(f"{name}: anchor {a.get('k')}/{a.get('n')} against K8's {k8_k}/{k8_n} (tolerance {tol})")
    if a.get("self_k") is None or abs(a["self_k"] - k8_s) > tol:
        why.append(f"{name}: self-swap on the anchor's swaps {a.get('self_k')}/{a.get('n')} against K8's "
                   f"{k8_s}/{k8_n} (tolerance {tol})")
    inp = p.get("inputs") or {}
    if inp.get("facts_sha256") != kc["base"]["facts_sha256"] or any(
            (inp.get("keys_sha256") or {}).get(m) != kc["base"]["keys_sha256"][m] for m in (t["donor"], t["recipient"])):
        why.append(f"{name}: a facts or keys file differs from K8's")
    if gpu_type(t["gpu"]).upper() not in str(p.get("gpu", "")).upper():
        why.append(f"{name}: ran on {p.get('gpu')}, not on the {gpu_type(t['gpu'])} K8 graded it on")
    return why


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


COMPARISONS = {"balance_helps": ("balanced", "natural"), "kind_in_fit_helps": ("natural", "held_out"),
               "centre_helps": ("held_centred", "held_out")}  # the last described only


def assess(kc: dict, records: dict[str, dict | None]) -> dict:
    """The check's verdict from its pair records (name 'donor->recipient' -> what app.kinds_pair returned, or None
    when missing), by config kc's rules.
      invalid     a record fails pair_validity;
      incomplete  else a record is missing (a call failed), never a silent pass (K8's grade check, minor items 1, 2);
      read        else: each fit's outcome on every group, the line's reading from the primary group, the
                  comparisons and the span reading.
    When the status is not 'read', only the status, why, the missing pairs and each record's validity are returned
    (after the cold read: no outcome is seen before a failed pair is run again). A fit whose own control (the larger
    of CONTROL_OF[fit], pooled over the pairs on the group) passes rules.chance_max is 'chance limited' on that group
    (after the cold read; it replaces the run-wide 'chance_limited' status)."""
    rules = kc["rules"]
    meanings = kc["decision"]["meaning"]
    why, missing, validity, recs = [], [], {}, {}
    for t in kc["pairs"]:
        name = f"{t['donor']}->{t['recipient']}"
        p = records.get(name)
        if p is None:
            missing.append(name)
            continue
        w = pair_validity(kc, t, p)
        why += w
        recs[name] = p
        validity[name] = {"ok": not w, "gpu": p.get("gpu"), "seconds": p.get("seconds"),
                          "anchor": {x: (p.get("anchor") or {}).get(x) for x in ("k", "self_k", "n")},
                          "k8": {"rotated": t["k8_rotated"], "self_swap": t["k8_self_swap"]},
                          "tolerance": anchor_tolerance(kc["validity"], t["k8_rotated"][1])}
    if why or missing:
        status = "invalid" if why else "incomplete"
        return {"status": status, "why": why, "missing": missing, "validity": validity, "meaning": meanings[status]}

    bs, mp = rules["bootstrap"], rules["min_pairs"]
    fits = list(FITS + DESCRIBED)
    pairs = {}
    for name, p in recs.items():
        rows = p["rows"]
        groups = read_pair(rows, fits=fits, reads=list(READS), min_self=rules["min_self_hits"], n_boot=bs["n"],
                           seed=bs["seed"])
        prim = [r for r in rows if in_group(r["kind"], "primary")]
        col = {x: [bool(r["hits"][x]) for r in prim] for x in READS}
        pairs[name] = {"groups": groups, "swaps": len(rows),
                       "noop_all": sum(bool(r["hits"]["noop"]) for r in rows) / len(rows),
                       "compare_primary": {c: compare(col[a], col[b]) for c, (a, b) in COMPARISONS.items()},
                       "span": _span_of_pair(rows), "by_relation": _by_relation(rows), "counts": p.get("counts"),
                       "folds": p.get("folds"), "held_out_fits": p.get("held_out"), "anchor": p.get("anchor")}
    names = list(pairs)
    chance = {}
    for g in GROUPS:
        n_g = sum(pairs[n]["groups"][g]["n"] for n in names)
        pooled = {c: (100.0 * sum(pairs[n]["groups"][g]["reads"][c]["k"] for n in names) / n_g if n_g
                      else float("nan")) for c in CONTROLS}
        chance[g] = {"pooled": pooled, "line": rules["chance_max"],
                     "fit": {f: {"control": max(pooled[c] for c in CONTROL_OF[f]),
                                 # a group with no swaps (nan) is left to 'not read'
                                 "ok": not max(pooled[c] for c in CONTROL_OF[f]) > rules["chance_max"]}
                             for f in fits}}
    outcomes = {g: {f: outcome([pairs[n]["groups"][g]["retention"][f] for n in names],
                               [pairs[n]["groups"][g]["readable"] for n in names],
                               match=rules["retention"]["match"], near=rules["retention"]["near"], min_pairs=mp,
                               chance_ok=chance[g]["fit"][f]["ok"])
                    for f in fits} for g in GROUPS}
    line = line_reading(outcomes["primary"])
    self_hits = [pairs[n]["groups"]["primary"]["reads"]["self_swap"]["k"] for n in names]
    bt = rules["better"]
    comparisons = {c: better([pairs[n]["compare_primary"][c] for n in names], self_hits, min_pairs=bt["min_pairs"],
                             min_share=bt["min_share"], alpha=bt["alpha"]) for c in COMPARISONS}
    span = span_reading([pairs[n]["span"] for n in names], min_pairs=mp)
    return {"status": "read", "why": [], "missing": [], "validity": validity, "outcomes": outcomes, "line": line,
            "meaning": meanings[line["reading"]], "chance": chance, "comparisons": comparisons, "span": span,
            "pairs": pairs}
