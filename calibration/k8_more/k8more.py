"""K8-more, the pure parts: does the map of calibration K8 (Plato's Key in the lab's hands) carry people and works when
its fit holds every fact both models recall in K8's stored keys, not PopQA's alone? README.md has the question, the
design and the rules; config.yaml every setting. K8's pure parts (calibration/k8_platos_key/k8.py) and K8-kinds'
(calibration/k8_kinds/kinds.py), both graded and frozen, are imported, never edited; app.py runs these functions on
Modal. Claude (Opus 5.5) wrote this file, 1 Dec 2026.

What is here, all free of models and GPUs (tests/test_k8_more.py checks each):
  sets   the facts the bigger fit adds in each fold (every stored fact both models recall that K8-kinds' sets leave
         out, less any whose subject, by norm, is the subject of a fact in the fold being read), the
         out-of-sample check on them, the kind of any fact (K8-kinds' table for PopQA's relations; this check's for
         CounterFact's, descriptive only), the dose by kind and source, and the sha256 of a swap list;
  reads  a pair's validity against K8-kinds' record of the same swaps, its reads by group, each fit's outcome against
         K8's retention lines (kinds.outcome), the reading and the wording of its combination, the comparison, the
         span description and the verdict.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections import Counter

import k8 as K  # calibration/k8_platos_key/k8.py: Wilson intervals, the exact McNemar test
import kinds as KK  # calibration/k8_kinds/kinds.py: groups, folds' sets, outcomes, comparisons

GROUPS = KK.GROUPS  # places, primary (every kind but places), works, people
FITS = ("more",)  # the fit whose outcome decides the reading
DESCRIBED = ("natural",)  # read and shown: K8-kinds' natural fit, the anchor and the comparison
CONTROLS = ("random", "random_more")
MAPPED = ("natural", "more") + CONTROLS  # every read through a map: one pass of generation each
READS = MAPPED + ("self_swap", "noop")
CONTROL_OF = {"natural": ("random",), "more": ("random_more",)}  # each fit's chance, in its own means and scale
COMPARISONS = {"more_helps": ("more", "natural")}
READING_OF = {"carries at match": "mended", "carries at near": "mended", "does not carry": "not_mended"}
AGREE = ("natural", "self_swap", "random")  # reads that must agree with K8-kinds' record swap by swap (validity)
COMBINATIONS = ("mended", "not_mended_helps", "not_mended_flat", "split_by_width", "split_other", "chance_limited",
                "not_read")

# ------------------------------------------------------------------------------------------------------------ sets


def norm(subject: str) -> str:
    """A subject as the bigger fit's exclusion compares it (config facts.normalise): Unicode compatibility forms and
    accents set aside (NFKD, combining marks dropped), case folded, every run of characters that are not letters or
    digits as one space, and a leading 'the' dropped. Amended after the Opus cold read, before any read: case and
    spacing alone let a subject's NFC/NFD twin, or one differing by an accent, punctuation or 'the', into the bigger
    fit of the fold that reads it. Stricter is safer here: it can only leave more facts out of the bigger fit."""
    s = "".join(c for c in unicodedata.normalize("NFKD", subject) if not unicodedata.combining(c)).casefold()
    s = " ".join("".join(c if c.isalnum() else " " for c in s).split())
    return s[4:] if s.startswith("the ") else s


def swaps_sha256(swaps) -> str:
    """The sha256 of a swap list of (recipient, donor, fold), in its order (config pairs.swaps_sha256)."""
    rows = [[int(r), int(d), int(f)] for r, d, f in swaps]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def kind_of_any(relation: str, kinds: dict[str, list[str]], cf_kinds: dict[str, list[str]]) -> str:
    """The kind of any stored fact: PopQA's relations ('pq:...') by K8-kinds' table (kinds.kind_of), CounterFact's
    (Wikidata ids) by this check's (config cf_kinds, descriptive only). A relation in no kind, or in two, is an error."""
    if relation.startswith("pq:"):
        return KK.kind_of(relation, kinds)
    found = [k for k, rels in cf_kinds.items() if relation in rels]
    if len(found) != 1:
        raise KeyError(f"relation {relation!r} is in {len(found)} of cf_kinds, not one")
    return found[0]


def build_more(facts: list[dict], both: list[int], sets: dict, *, n_folds: int) -> dict:
    """The bigger fit's facts for one pair. `both`: every fact both models recall in K8's stored keys (app._select's
    'both'); `sets`: kinds.build_sets' sets for the pair. Returns
      pool        the facts in `both` that K8-kinds' sets leave out (CounterFact's, and PopQA's set aside: K8's
                  validation split and those with an answer inside the subject);
      extra       per fold f, the pool less any fact whose subject (norm) is the subject of a fact in fold f (every
                  swap read in fold f is made among them);
      dropped     per fold, how many the last rule left out;
      more_train  per fold, the natural fit's facts (sets['fold_train'][f]) and then extra[f]."""
    inside = set(sets["nonval"])
    pool = [i for i in both if i not in inside]
    extra, dropped, more_train = {}, {}, {}
    for f in range(n_folds):
        read_s = {norm(facts[i]["subject"]) for i in sets["nonval"] if sets["fold"][i] == f}
        extra[f] = [i for i in pool if norm(facts[i]["subject"]) not in read_s]
        dropped[f] = len(pool) - len(extra[f])
        more_train[f] = list(sets["fold_train"][f]) + extra[f]
    return {"pool": pool, "extra": extra, "dropped": dropped, "more_train": more_train}


def more_faults(facts: list[dict], sets: dict, more: dict) -> list[str]:
    """Every way a swap could be read under a bigger fit that saw it, beyond what kinds.out_of_sample_faults checks for
    the natural fit's facts (which the bigger fit holds as K8-kinds made them): an added fact whose subject (norm) is
    the subject of either fact of a swap in that fold; a bigger fit that does not hold its fold's natural facts; a
    fact twice in a bigger fit. app.py stops on any fault; the tests check none arises and that planted ones are
    found."""
    faults = []
    added = {f: {norm(facts[i]["subject"]) for i in v} for f, v in more["extra"].items()}
    for r, d, f in sets["swaps"]:
        if {norm(facts[r]["subject"]), norm(facts[d]["subject"])} & added[f]:
            faults.append(f"swap {r},{d}: its subject is among the facts the bigger fit of fold {f} adds")
    for f, tr in sets["fold_train"].items():
        mt = more["more_train"][f]
        if not set(tr) <= set(mt):
            faults.append(f"fold {f}: the bigger fit leaves out natural facts")
        if len(set(mt)) != len(mt):
            faults.append(f"fold {f}: a fact is twice in the bigger fit")
        if set(more["extra"][f]) & set(sets["nonval"]):
            faults.append(f"fold {f}: the bigger fit adds a fact of K8-kinds' sets")
    return faults


def case_only_shared(facts: list[dict], sets: dict) -> int:
    """Swaps whose subject, case and spacing aside, is the subject of a fact in the natural fit of their fold (K8-kinds
    cut folds by the exact subject; counted, described: the natural and the bigger fit hold them alike)."""
    seen = {f: {norm(facts[i]["subject"]) for i in v} for f, v in sets["fold_train"].items()}
    return sum(1 for r, d, f in sets["swaps"]
               if {norm(facts[r]["subject"]), norm(facts[d]["subject"])} & seen[f])


def dose(facts: list[dict], ids: list[int], kinds: dict, cf_kinds: dict) -> dict:
    """A set of facts by kind and by source (counterfact or popqa), for the description of what a fit holds."""
    return {"n": len(ids),
            "by_kind": dict(sorted(Counter(kind_of_any(facts[i]["relation"], kinds, cf_kinds) for i in ids).items())),
            "by_source": dict(sorted(Counter(facts[i].get("source", "counterfact") for i in ids).items()))}


# ------------------------------------------------------------------------------------------------------------ reads


def _pct(k: int, n: int) -> dict:
    lo, hi = K.wilson(k, n)
    return {"k": k, "n": n, "pct": 100.0 * k / n if n else float("nan"), "ci": [100 * lo, 100 * hi]}


def read_pair(rows: list[dict], *, min_self: int, n_boot: int, seed: int) -> dict:
    """One pair's reads by group (kinds.read_pair's reckoning, with this check's reads and controls). rows: one per
    swap, {kind, relation, hits: {read: bool}} over READS. Per group: each read's hits with a Wilson interval; each
    fit's retention (its hits over the self-swap's on the same swaps) with a bootstrap interval; each fit's control
    (CONTROL_OF, percent); readable (self-swap hits at least min_self)."""
    out = {}
    fits = FITS + DESCRIBED
    for g in GROUPS:
        sub = [r for r in rows if KK.in_group(r["kind"], g)]
        hits = {x: [bool(r["hits"][x]) for r in sub] for x in READS}
        self_k = sum(hits["self_swap"])
        pct = {x: _pct(sum(h), len(h)) for x, h in hits.items()}
        out[g] = {"n": len(sub), "reads": pct,
                  "retention": {f: (sum(hits[f]) / self_k if self_k else float("nan")) for f in fits},
                  "retention_ci": {f: KK.ratio_ci(hits[f], hits["self_swap"], n_boot=n_boot, seed=seed) for f in fits},
                  "control": {f: (max(pct[c]["pct"] for c in CONTROL_OF[f]) if sub else float("nan")) for f in fits},
                  "readable": self_k >= min_self}
    return out


def reading(outcome_more: str) -> str:
    """The reading from the bigger fit's outcome on the primary group (config decision.reading): mended if it carries
    (at match or near), not_mended if it does not carry, unsettled otherwise (split, not read, chance limited)."""
    return READING_OF.get(outcome_more, "unsettled")


def span_of_pair(rows: list[dict]) -> dict:
    """Described: the mean share of the donor keys' energy in each fit's span, for places and the primary group; and,
    among primary swaps whose self-swap hit, the bigger fit's span share for its hits and its misses."""
    prim = [r for r in rows if KK.in_group(r["kind"], "primary")]
    places = [r for r in rows if KK.in_group(r["kind"], "places")]
    carried = [r for r in prim if r["hits"]["self_swap"]]
    return {"places_nat": KK.mean([r["span"]["natural"] for r in places]),
            "places_more": KK.mean([r["span"]["more"] for r in places]),
            "primary_nat": KK.mean([r["span"]["natural"] for r in prim]),
            "primary_more": KK.mean([r["span"]["more"] for r in prim]),
            "hit_more": KK.mean([r["span"]["more"] for r in carried if r["hits"]["more"]]),
            "miss_more": KK.mean([r["span"]["more"] for r in carried if not r["hits"]["more"]])}


CROSS_TOLS = (1e-2, 1e-4, 1e-6)
NOISE_FACTOR = 10.0  # 'numerically fixed': the bigger fit's weakest direction this many times the rounding level


def cross_rank(xa: "torch.Tensor", xb: "torch.Tensor") -> dict:
    """Described: a fit's cross-covariance (centred xb)^T (centred xa). Its numerical rank at each relative tolerance
    in CROSS_TOLS; its smallest singular value over its largest (min_ratio); the fit's distinct rows (keys repeat: a
    subject under several relations with nothing before it in the prompt has one key); and noise_ratio, its singular
    value at index distinct - 1 over its largest, when there is one: centred, `distinct` rows span at most distinct - 1
    directions, so from that index on every singular value is rounding alone, and this is the largest of them.
    Amended after the smoke and again after the Opus cold read, before any read: on the cross-covariance (whose
    singular values are on the square of the keys' scale) one tolerance of 1e-4 counted 1,445 of 1,536 directions for
    Qwen2.5-1.5B into itself where its keys span all 1,536, and 1e-6 sits near float32's rounding, so whether the
    bigger fit fixes every direction is judged against the natural fit's own rounding (numerically_fixed)."""
    import torch

    xa, xb = xa.float(), xb.float()
    distinct = int(torch.unique(torch.cat([xa, xb], 1), dim=0).shape[0])
    sv = torch.linalg.svdvals((xb - xb.mean(0)).T @ (xa - xa.mean(0)))
    top = float(sv[0])
    out = {f"{t:.0e}": int((sv > sv[0] * t).sum()) for t in CROSS_TOLS}
    out["min_ratio"] = float(sv[-1] / sv[0]) if top > 0 else 0.0
    out["distinct"] = distinct
    out["noise_ratio"] = float(sv[distinct - 1] / sv[0]) if top > 0 and 0 < distinct <= len(sv) else None
    return out


def numerically_fixed(folds: list[dict] | None, widths: dict | None) -> bool | None:
    """Described, never deciding: whether a pair's bigger fit fixes the rotation in every direction, to the precision
    of the arithmetic, in every fold: its distinct rows outnumber the smaller width by more than one, and its smallest
    singular value over its largest is at least NOISE_FACTOR times the natural fit's noise_ratio in the same fold (the
    natural fit, with fewer distinct rows than the width, shows the rounding level of the same computation). None when a
    fold lacks what this needs. Numerically fixed is not well estimated: with facts 1.2 to 1.3 times the width, the
    weakest directions rest on few facts and mostly on noise."""
    if not folds or not widths:
        return None
    w = min(widths.values())
    for f in folds:
        c = f.get("cross_rank") or {}
        m, n = c.get("more") or {}, c.get("natural") or {}
        if m.get("distinct") is None or m.get("min_ratio") is None or n.get("noise_ratio") is None:
            return None
        if not (m["distinct"] - 1 >= w and m["min_ratio"] >= NOISE_FACTOR * n["noise_ratio"]):
            return False
    return True


def compare_groups(rows: list[dict]) -> dict:
    """Described: the bigger fit against the natural fit on the same swaps, group by group (kinds.compare: hits under
    the bigger fit only, under the natural only, the exact McNemar p). On places it shows whether the bigger fit's means
    and scale, moved by facts mostly of other kinds, cost what the natural fit carries."""
    out = {}
    for g in GROUPS:
        sub = [r for r in rows if KK.in_group(r["kind"], g)]
        out[g] = KK.compare([bool(r["hits"]["more"]) for r in sub], [bool(r["hits"]["natural"]) for r in sub])
    return out


def span_prediction(groups: dict, cmp_groups: dict, small_model: bool) -> dict:
    """Described, never deciding (config decision.span_prediction), for one pair: p1, people's retention gains more
    from the bigger fit than works' (asked where people are readable; shown with people's control under the bigger
    fit, since in K8-kinds people's controls ran 6 to 8% in the two pairs where people are readable, and those two pairs
    share every swap, so p1 is in effect one comparison); p2, in a pair with Qwen2.5-1.5B, works' gain holds on the
    works swaps (more hits under the bigger fit than the natural one, exact McNemar p under 0.05)."""
    def gain(g):
        r = groups[g]["retention"]
        return r["more"] - r["natural"]

    cmp = cmp_groups["works"]
    out = {"people_gain": gain("people"), "works_gain": gain("works"), "people_readable": groups["people"]["readable"],
           "people_control_more": groups["people"]["control"]["more"], "works_compare": cmp}
    out["p1"] = (out["people_gain"] > out["works_gain"]) if out["people_readable"] else None
    out["p2"] = (cmp["a_only"] > cmp["b_only"] and cmp["p"] < 0.05) if small_model else None
    return out


def combination(outcome_more: str, helps: bool, reach: dict[str, bool | None]) -> str:
    """Which wording the reading takes (config decision.combinations), fixed after the Opus cold read and before any
    read; the reading itself is unchanged. outcome_more: the bigger fit's outcome on the primary group; helps: whether
    more_helps holds; reach: per pair ('donor->recipient'), whether the bigger fit's retention on the primary group
    reaches the near line (None when the pair is not readable there).
      mended            it carries (at match or near);
      not_mended_helps  it does not carry, and it beats the natural fit (more_helps holds);
      not_mended_flat   it does not carry, and it does not beat the natural fit;
      split_by_width    split, with every pair holding Qwen2.5-1.5B (where the bigger fit outnumbers the smaller
                        width) at the near line or over, and every other pair under it;
      split_other       any other split;
      chance_limited, not_read  the outcome of those names."""
    if outcome_more in KK.CARRIES:
        return "mended"
    if outcome_more == "does not carry":
        return "not_mended_helps" if helps else "not_mended_flat"
    if outcome_more == "split":
        small = [v for n, v in reach.items() if "qwen1.5b" in n.split("->")]
        wide = [v for n, v in reach.items() if "qwen1.5b" not in n.split("->")]
        if small and wide and all(v is True for v in small) and all(v is False for v in wide):
            return "split_by_width"
        return "split_other"
    return "chance_limited" if outcome_more == "chance limited" else "not_read"


def by_relation(rows: list[dict]) -> dict:
    out = {}
    for rel in sorted({r["relation"] for r in rows}):
        sub = [r for r in rows if r["relation"] == rel]
        out[rel] = {"kind": sub[0]["kind"], "n": len(sub), **{x: sum(bool(r["hits"][x]) for r in sub) for x in READS}}
    return out


# ------------------------------------------------------------------------------------------------------------ verdict


def anchor_tolerance(validity: dict, n: int) -> int:
    """max(hits, floor(share x swaps)) on the pair's swaps (config validity.anchor_tolerance)."""
    return max(validity["anchor_tolerance"]["hits"], math.floor(validity["anchor_tolerance"]["share"] * n))


def shipped_expected(kc: dict, own: dict | None) -> dict:
    """The sha256 each file the image ships must have (config validity.shipped): K8's and K8-kinds' modules and configs
    as base records them, and this check's k8more.py and config.yaml as they are on the laptop when the card is made
    (own; None leaves those two unchecked, as in the tests of other parts)."""
    b = kc["base"]
    exp = {"k8.py": b["k8_code_sha256"]["k8.py"], "kinds.py": b["kinds_code_sha256"]["kinds.py"],
           "k8_config.yaml": b["k8_config_sha256"], "kinds_config.yaml": b["kinds_config_sha256"]}
    return exp | dict(own or {})


def pair_validity(kc: dict, t: dict, p: dict, own: dict | None = None) -> list[str]:
    """Why one pair's record cannot be read (empty when it can), by config validity: the record of the config's pair
    and layers, not the smoke's; the no-op at least noop_min on all its swaps; the swap list K8-kinds' (the record's
    sha256, the sha256 recomputed from its rows, and the length); the natural fit's hits and the self-swap's on all the
    swaps within the tolerance of K8-kinds' record of the same swaps (the anchor); the natural fit's, the self-swap's
    and the random control's reads agreeing with K8-kinds' record swap by swap on at least agreement.min of the swaps
    (record['agreement'], which the card attaches); the files the image shipped as expected (shipped_expected); the
    facts and keys files K8's; the GPU of the type given; no out-of-sample fault. The recomputed sha256, the agreement
    and the shipped files were added after the Opus cold read, before any read."""
    name = f"{t['donor']}->{t['recipient']}"
    which = [p.get("donor"), p.get("recipient"), p.get("la"), p.get("lb")]
    if which != [t["donor"], t["recipient"], t["la"], t["lb"]] or p.get("n_limit"):
        return [f"{name}: the record is of {which} (n_limit {p.get('n_limit')})"]
    val, why = kc["validity"], []
    rows = p.get("rows") or []
    noop = sum(bool(r["hits"]["noop"]) for r in rows) / len(rows) if rows else 0.0
    if noop < val["noop_min"]:
        why.append(f"{name}: no-op {noop:.4f} under {val['noop_min']}")
    if (p.get("swaps_sha256") != t["swaps_sha256"] or len(rows) != t["swaps"]
            or swaps_sha256([(r["r"], r["d"], r["fold"]) for r in rows]) != t["swaps_sha256"]):
        why.append(f"{name}: the swaps are not K8-kinds' ({len(rows)} swaps)")
    ag = p.get("agreement") or {}
    if not ag.get("same_swaps"):
        why.append(f"{name}: no record of K8-kinds' on the same swaps to agree with")
    else:
        for x in val["agreement"]["reads"]:
            share = ag[f"{x}_same"] / ag["n"] if ag.get("n") else 0.0
            if share < val["agreement"]["min"]:
                why.append(f"{name}: {x} agrees with K8-kinds' record on {share:.3f} of the swaps, under "
                           f"{val['agreement']['min']}")
    shipped = p.get("shipped") or {}
    for f, h in shipped_expected(kc, own).items():
        if shipped.get(f) != h:
            why.append(f"{name}: the image shipped a {f} other than the one expected")
    tol = anchor_tolerance(val, t["swaps"])
    for read, key in (("natural", "kinds_natural"), ("self_swap", "kinds_self_swap")):
        k = sum(bool(r["hits"][read]) for r in rows)
        if abs(k - t[key][0]) > tol:
            why.append(f"{name}: {read} {k}/{len(rows)} against K8-kinds' {t[key][0]}/{t[key][1]} (tolerance {tol})")
    inp = p.get("inputs") or {}
    if inp.get("facts_sha256") != kc["base"]["facts_sha256"] or any(
            (inp.get("keys_sha256") or {}).get(m) != kc["base"]["keys_sha256"][m] for m in (t["donor"], t["recipient"])):
        why.append(f"{name}: a facts or keys file differs from K8's")
    if KK.gpu_type(t["gpu"]).upper() not in str(p.get("gpu", "")).upper():
        why.append(f"{name}: ran on {p.get('gpu')}, not on the {KK.gpu_type(t['gpu'])} K8 graded it on")
    if p.get("faults"):
        why.append(f"{name}: {len(p['faults'])} out-of-sample faults")
    return why


def assess(kc: dict, records: dict[str, dict | None], own: dict | None = None) -> dict:
    """The check's verdict from its pair records (name 'donor->recipient' -> what app.more_pair returned, with the
    card's 'agreement' attached, or None when missing), by config kc's rules; own: this check's k8more.py and
    config.yaml sha256 on the laptop, which the shipped files must equal (pair_validity).
      invalid     a record fails pair_validity;
      incomplete  else a record is missing (a call failed), never a silent pass;
      read        else: each fit's outcome on every group, the reading from the bigger fit's outcome on the primary
                  group, the comparison, and the described span, dose and agreement.
    When the status is not 'read', only the status, why, the missing pairs and each record's validity are returned (no
    outcome is seen before a failed pair is run again). A fit whose own control (CONTROL_OF, pooled over the pairs on
    the group) passes rules.chance_max is 'chance limited' on that group."""
    rules = kc["rules"]
    meanings = kc["decision"]["meaning"]
    why, missing, validity, recs = [], [], {}, {}
    for t in kc["pairs"]:
        name = f"{t['donor']}->{t['recipient']}"
        p = records.get(name)
        if p is None:
            missing.append(name)
            continue
        w = pair_validity(kc, t, p, own)
        why += w
        recs[name] = p
        rows = p.get("rows") or []
        validity[name] = {"ok": not w, "gpu": p.get("gpu"), "seconds": p.get("seconds"),
                          "natural": sum(bool(r["hits"]["natural"]) for r in rows),
                          "self_swap": sum(bool(r["hits"]["self_swap"]) for r in rows), "swaps": len(rows),
                          "kinds": {"natural": t["kinds_natural"], "self_swap": t["kinds_self_swap"]},
                          "tolerance": anchor_tolerance(kc["validity"], t["swaps"])}
    if why or missing:
        status = "invalid" if why else "incomplete"
        return {"status": status, "why": why, "missing": missing, "validity": validity, "meaning": meanings[status]}

    bs, mp = rules["bootstrap"], rules["min_pairs"]
    fits = list(FITS + DESCRIBED)
    pairs = {}
    for name, p in recs.items():
        rows = p["rows"]
        prim = [r for r in rows if KK.in_group(r["kind"], "primary")]
        col = {x: [bool(r["hits"][x]) for r in prim] for x in READS}
        pairs[name] = {"groups": read_pair(rows, min_self=rules["min_self_hits"], n_boot=bs["n"], seed=bs["seed"]),
                       "swaps": len(rows), "noop_all": sum(bool(r["hits"]["noop"]) for r in rows) / len(rows),
                       "compare_primary": {c: KK.compare(col[a], col[b]) for c, (a, b) in COMPARISONS.items()},
                       "span": span_of_pair(rows), "by_relation": by_relation(rows), "counts": p.get("counts"),
                       "folds": p.get("folds"), "widths": p.get("widths"),
                       "agreement": p.get("agreement")}
        groups = pairs[name]["groups"]
        pairs[name]["compare_groups"] = compare_groups(rows)
        pairs[name]["span_prediction"] = span_prediction(groups, pairs[name]["compare_groups"],
                                                         "qwen1.5b" in (p["donor"], p["recipient"]))
        pairs[name]["numerically_fixed"] = numerically_fixed(p.get("folds"), p.get("widths"))
    names = list(pairs)
    chance = {}
    for g in GROUPS:
        n_g = sum(pairs[n]["groups"][g]["n"] for n in names)
        pooled = {c: (100.0 * sum(pairs[n]["groups"][g]["reads"][c]["k"] for n in names) / n_g if n_g
                      else float("nan")) for c in CONTROLS}
        chance[g] = {"pooled": pooled, "line": rules["chance_max"],
                     "fit": {f: {"control": max(pooled[c] for c in CONTROL_OF[f]),
                                 "ok": not max(pooled[c] for c in CONTROL_OF[f]) > rules["chance_max"]}
                             for f in fits}}
    outcomes = {g: {f: KK.outcome([pairs[n]["groups"][g]["retention"][f] for n in names],
                                  [pairs[n]["groups"][g]["readable"] for n in names],
                                  match=rules["retention"]["match"], near=rules["retention"]["near"], min_pairs=mp,
                                  chance_ok=chance[g]["fit"][f]["ok"])
                    for f in fits} for g in GROUPS}
    r = reading(outcomes["primary"]["more"])
    self_hits = [pairs[n]["groups"]["primary"]["reads"]["self_swap"]["k"] for n in names]
    bt = rules["better"]
    comparisons = {c: KK.better([pairs[n]["compare_primary"][c] for n in names], self_hits, min_pairs=bt["min_pairs"],
                                min_share=bt["min_share"], alpha=bt["alpha"]) for c in COMPARISONS}
    sp = [pairs[n]["span_prediction"] for n in names]
    prediction = {"p1_holds": sum(x["p1"] is True for x in sp), "p1_asked": sum(x["p1"] is not None for x in sp),
                  "p2_holds": sum(x["p2"] is True for x in sp), "p2_asked": sum(x["p2"] is not None for x in sp),
                  "numerically_fixed": [n for n in names if pairs[n]["numerically_fixed"]]}
    near = rules["retention"]["near"]
    reach = {n: (pairs[n]["groups"]["primary"]["retention"]["more"] >= near
                 if pairs[n]["groups"]["primary"]["readable"] else None) for n in names}
    combo = combination(outcomes["primary"]["more"], comparisons["more_helps"]["holds"], reach)
    return {"status": "read", "why": [], "missing": [], "validity": validity, "outcomes": outcomes,
            "reading": r, "meaning": meanings[r], "combination": combo,
            "wording": kc["decision"]["combinations"][combo], "reach": reach, "chance": chance,
            "comparisons": comparisons, "span_prediction": prediction, "pairs": pairs}
