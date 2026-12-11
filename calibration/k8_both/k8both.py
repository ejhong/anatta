"""K8-both, the pure parts: does a shared map carry people and works under a fuller swap (Plato's Imprint's: the
recipient's earlier subject tokens hidden, the key written over a band of layers), or when the map is found with no
paired facts (Yujia Zheng's Identifiable Key)? README.md has the question, the design and the rules; config.yaml every
setting. K8's pure parts (calibration/k8_platos_key/k8.py), K8-kinds' (calibration/k8_kinds/kinds.py) and K8-more's
(calibration/k8_more/k8more.py), all graded and frozen, are imported, never edited; app.py runs these functions on
Modal. Claude (Opus 5.5) wrote this file, 10 Dec 2026.

What is here, all free of models and GPUs (tests/test_k8_both.py checks each):
  layers  Imprint's band of layers (as its run_h59.py counts them), a band written every few layers, the donor layer
          at the same proportional depth, the subject's tokens from a tokenizer's character offsets, and the tokens
          the fuller swap hides;
  floor   the rule that picks each recipient model's band and stride from its floor, and the floor's own lines;
  names   the phrases names are read after (iKey's rule on K8's templates), and the names kept;
  reads   a pair's reads by swap and group, each map's outcome against K8's retention lines (kinds.outcome), the
          reading, the comparisons, each record's validity and the verdict.
"""

from __future__ import annotations

import math
import zlib

import k8 as K  # calibration/k8_platos_key/k8.py: Wilson intervals, the exact McNemar test
import kinds as KK  # calibration/k8_kinds/kinds.py: groups, outcomes, comparisons
import k8more as KM  # calibration/k8_more/k8more.py: the subject norm, the swap list's sha256

GROUPS = KK.GROUPS  # places, primary (every kind but places), works, people
SWAPS = ("single", "fuller")
MAPS = ("more", "held_out", "ikey")  # the maps whose outcomes decide the reading
CONTROL_OF = {"more": "random_more", "held_out": "random_held", "ikey": "random_ikey"}  # each map's own chance
CONTROLS = tuple(CONTROL_OF.values())
READS = {"single": ("natural",) + MAPS + CONTROLS + ("self_swap", "noop"),
         "fuller": MAPS + CONTROLS + ("self_swap", "noop")}
# Under the single swap these reads are K8-kinds' or K8-more's own, on the same swaps, GPU type and code: each must
# give their record back swap by swap (validity). "kinds": K8-kinds' pair file; "more": K8-more's.
AGREE = {"natural": ("kinds", "natural"), "held_out": ("kinds", "held_out"), "self_swap": ("kinds", "self_swap"),
         "random_held": ("kinds", "random_held"), "more": ("more", "more"), "random_more": ("more", "random_more")}
ANCHORS = ("natural", "held_out", "self_swap", "more")  # hits within the tolerance of config pairs.anchors
KNOWN = ("single", "more")  # K8-more's own read, graded split before this check (results/cards/k8-more.json)
CONTROL_MAPS = ("more", "ikey")  # the instruments whose places outcome is a positive control (positive_controls)
COMPARISONS = {**{f"swap_helps_{m}": (("fuller", m), ("single", m)) for m in MAPS},
               **{f"ikey_vs_more_{s}": ((s, "ikey"), (s, "more")) for s in SWAPS}}


def hit_key(swap: str, read: str) -> str:
    """A row's hits are keyed 'swap/read' (e.g. 'fuller/ikey')."""
    return f"{swap}/{read}"


# ------------------------------------------------------------------------------------------------------------ layers


def band_layers(n_layers: int, band) -> list[int]:
    """Imprint's band (a, b), as fractions of (blocks - 1) on blocks counted from 0 (run_h59.py: range(round((L - 1) a),
    round((L - 1) b) + 1), Python's rounding), as this lab's layers: layer l is the output of block l counted from 1."""
    a, b = band
    lo, hi = round((n_layers - 1) * a), round((n_layers - 1) * b)
    if not 0 <= lo <= hi <= n_layers - 1:
        raise ValueError(f"band {band} on {n_layers} blocks")
    return [blk + 1 for blk in range(lo, hi + 1)]


def stride_layers(layers: list[int], stride: int) -> list[int]:
    """A band written every `stride`-th layer from its first, and always at its last (so a band keeps its extent)."""
    if stride < 1 or not layers:
        raise ValueError(f"stride {stride} on {len(layers)} layers")
    return sorted(set(layers[::stride]) | {layers[-1]})


def donor_layer(lb: int, n_a: int, n_b: int) -> int:
    """The donor's layer at the same proportional depth as the recipient's layer lb (Imprint's match_lA on blocks
    counted from 0: round(lB0 (L_A - 1) / (L_B - 1)); Python's rounding), as a layer counted from 1."""
    return round((lb - 1) * (n_a - 1) / max(n_b - 1, 1)) + 1


def subject_span(offsets, s0: int, s1: int) -> tuple[int, int] | None:
    """The first and last token overlapping the subject's characters [s0, s1) (Imprint's subject_span: a token
    (a, b) with b > s0, a < s1 and b > a), or None."""
    idx = [i for i, (a, b) in enumerate(offsets) if b > s0 and a < s1 and b > a]
    return (idx[0], idx[-1]) if idx else None


def subject_chars(fact: dict) -> tuple[int, int]:
    """The subject's characters in a fact's prompt: K8's prefix is lead + template head + subject."""
    s1 = len(fact["prefix"])
    return s1 - len(fact["subject"]), s1


def straddles(prompt: str, offsets, first: int, s0: int) -> bool:
    """Whether the subject's first token (offsets[first]) also holds template characters other than spaces before the
    subject's first character s0, so that hiding it hides them too (described per pair, added after the cold read)."""
    a = offsets[first][0]
    return a < s0 and prompt[a:s0].strip() != ""


def hide_range(first: int, last: int) -> tuple[int, int]:
    """The tokens the fuller swap hides from every query at every layer: the subject's earlier tokens [lo, hi), never
    position 0 (Imprint's prefix mask: [max(1, first), last), when last > max(1, first)). Positions are unpadded."""
    return max(1, first), last


# ------------------------------------------------------------------------------------------------------------ floor


def _num(x) -> float:
    return -math.inf if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def choose_fuller(table: list[dict], bands: list, tolerance: float) -> dict:
    """The rule fixed before the floor (config floor.rule). table: rows {band: [a, b], stride, pct} (the masked
    self-swap, percent) for every band candidate at stride 1 and the best band at the other strides. The band with the
    highest self-swap at stride 1 (a tie goes to the earlier candidate); then the largest stride other than 1 whose
    self-swap is at least stride 1's less `tolerance` points at that band, else stride 1."""
    order = [list(b) for b in bands]
    ones = [r for r in table if r["stride"] == 1 and list(r["band"]) in order]
    if len(ones) != len(order):
        raise ValueError("the table lacks a band candidate at stride 1")
    best = max(ones, key=lambda r: (_num(r["pct"]), -order.index(list(r["band"]))))
    base = _num(best["pct"])
    ok = [r["stride"] for r in table
          if list(r["band"]) == list(best["band"]) and r["stride"] != 1 and _num(r["pct"]) >= base - tolerance]
    return {"band": list(best["band"]), "stride": max(ok) if ok else 1, "self_swap_stride1": best["pct"]}


def floor_faults(agree: float, random_pct: float, identical: float, *, agree_min: float, random_max: float,
                 identical_min: float) -> list[str]:
    """Why the fuller swap may not be read into a model (empty when it may; config floor, as amended after the cold
    read of 11 Dec): at the chosen band and stride, the no-op (its own keys written back, nothing hidden) giving the
    same hit or miss as nothing written on under agree_min of the swaps (a check of the write, not of the facts'
    recall); the key that carries nothing over random_max (percent); or the mask check, the continuations with the
    hidden tokens' ids replaced identical to those without on under identical_min of its swaps. A missing number is a
    fault."""
    why = []
    if not _num(agree) >= agree_min:
        why.append(f"the no-op agrees with nothing written on {agree} of the swaps, under {agree_min}")
    if _num(random_pct) == -math.inf or not float(random_pct) <= random_max:
        why.append(f"random {random_pct}% over {random_max}%")
    if not _num(identical) >= identical_min:
        why.append(f"replacing the hidden tokens left {identical} of the continuations identical, under {identical_min}")
    return why


def keys_faults(rec: dict | None, n_layers: int, line: dict) -> list[str]:
    """Why a keys stage's record fails its line (empty when it passes; config keys, as amended after the cold read of
    11 Dec): the model's layer count, and at each of K8's grid layers at most line['max_share_under'] of the states
    under line['line'] in cosine with K8's stored key, and none under line['floor']. A record from before the amendment,
    which counted only the states under the line (below_line), passes only if it counted none."""
    if rec is None:
        return ["no record"]
    why = []
    if rec.get("n_layers") != n_layers:
        why.append(f"{rec.get('n_layers')} layers, not {n_layers}")
    if "under_line_share" in rec:
        worst = max((_num(v) for v in rec["under_line_share"].values()), default=-math.inf)
        if not -math.inf < worst <= line["max_share_under"]:
            why.append(f"a grid layer has {worst} of its states under {line['line']}")
        if rec.get("under_floor") != 0:
            why.append(f"{rec.get('under_floor')} states under {line['floor']}")
    elif rec.get("below_line") != 0:
        why.append(f"{rec.get('below_line')} states under {line['line']}")
    return why


# ------------------------------------------------------------------------------------------------------------ names


def phrases(templates: dict[str, str]) -> list[str]:
    """iKey reads a name after the opening of one of the fact test's templates; here K8's PopQA templates' text before
    the subject, distinct and sorted (the empty opening included)."""
    return sorted({t[: t.index("{}")] for t in templates.values()})


def phrase_of(name: str, phrase_list: list[str]) -> str:
    """iKey's rule: the phrase is chosen by the crc32 of the name (names.read_names)."""
    return phrase_list[zlib.crc32(name.encode()) % len(phrase_list)]


def keep_names(written: list[str], subjects, n_keep: int, seed: int) -> tuple[list[str], int]:
    """The names kept: those whose k8more.norm form is not the form of any subject given (stricter than iKey's lower
    case, which write_names has already applied), in iKey's order (numpy default_rng(22 + seed).permutation, as its
    run.py), the first n_keep. Returns (kept, how many the norm rule dropped)."""
    import numpy as np

    banned = {KM.norm(s) for s in subjects}
    left = [x for x in written if KM.norm(x) not in banned]
    perm = np.random.default_rng(22 + seed).permutation(len(left))
    return [left[i] for i in perm[:n_keep]], len(written) - len(left)


# ------------------------------------------------------------------------------------------------------------ reads


def _pct(k: int, n: int) -> dict:
    lo, hi = K.wilson(k, n)
    return {"k": k, "n": n, "pct": 100.0 * k / n if n else float("nan"), "ci": [100 * lo, 100 * hi]}


def swap_read(rows: list[dict], swap: str) -> bool:
    """Whether a pair's record read this swap (the fuller swap is not read into a model whose floor failed)."""
    return bool(rows) and all(r["hits"].get(hit_key(swap, "self_swap")) is not None for r in rows)


def read_pair(rows: list[dict], swap: str, *, min_self: int, n_boot: int, seed: int) -> dict:
    """One pair's reads under one swap, by group. rows: one per swap pair, {kind, relation, hits: {'swap/read': bool or
    None}}. Per group: each read's hits with a Wilson interval; each map's retention (its hits over the self-swap's, on
    the same swaps, under the same swap) with a bootstrap interval; each map's own control (percent); readable
    (self-swap hits at least min_self). A swap the record did not read gives no reads and is not readable."""
    nan = float("nan")
    maps = MAPS + (("natural",) if swap == "single" else ())
    read = swap_read(rows, swap)
    out = {}
    for g in GROUPS:
        sub = [r for r in rows if KK.in_group(r["kind"], g)]
        if not read or not sub:
            out[g] = {"n": len(sub), "read": read, "reads": {}, "retention": {m: nan for m in maps},
                      "retention_ci": {m: [nan, nan] for m in maps}, "control": {m: nan for m in MAPS},
                      "readable": False}
            continue
        hits = {x: [bool(r["hits"][hit_key(swap, x)]) for r in sub] for x in READS[swap]}
        self_k = sum(hits["self_swap"])
        pct = {x: _pct(sum(h), len(h)) for x, h in hits.items()}
        out[g] = {"n": len(sub), "read": True, "reads": pct,
                  "retention": {m: (sum(hits[m]) / self_k if self_k else nan) for m in maps},
                  "retention_ci": {m: KK.ratio_ci(hits[m], hits["self_swap"], n_boot=n_boot, seed=seed) for m in maps},
                  "control": {m: pct[CONTROL_OF[m]]["pct"] for m in MAPS},
                  "readable": self_k >= min_self}
    return out


def positive_controls(places: dict[str, dict[str, str]]) -> dict[str, bool]:
    """Each instrument's positive control (config decision.controls), on places, which the paired map is known to carry
    (K8-more: at match under the single swap): under each swap, the bigger fit and the iKey map each carry places (match
    or near). The held-out fit's cells rest on the bigger fit's control under the same swap."""
    return {hit_key(s, m): places[s][m] in KK.CARRIES for s in SWAPS for m in CONTROL_MAPS}


def line_reading(primary: dict[str, dict[str, str]], places: dict[str, dict[str, str]]) -> str:
    """The reading from the six outcomes on the primary group (primary[swap][map]) and the positive controls on places
    (places[swap][map]), by the rule as amended after the cold read of 11 Dec, before any read (config
    decision.reading): unpaired if the iKey map carries under a swap; left_out if the held-out fit carries under a swap
    under which the bigger fit carries too (both: unpaired_and_left_out); otherwise in_fit if the bigger fit carries
    under a swap and the held-out fit under none; none if the five new cells do not carry, the single swap's bigger fit
    (K8-more's own read, graded split) is split or does not carry, and every positive control holds; unsettled
    otherwise."""
    def carries(s, m):
        return primary[s][m] in KK.CARRIES

    unpaired = any(carries(s, "ikey") for s in SWAPS)
    left_out = any(carries(s, "held_out") and carries(s, "more") for s in SWAPS)
    if unpaired and left_out:
        return "unpaired_and_left_out"
    if unpaired:
        return "unpaired"
    if left_out:
        return "left_out"
    if any(carries(s, "more") for s in SWAPS):
        # a fit without the kind carrying where the bigger fit does not is K8-kinds' warning, not in_fit's meaning
        return "unsettled" if any(carries(s, "held_out") for s in SWAPS) else "in_fit"
    five = all(primary[s][m] == "does not carry" for s in SWAPS for m in MAPS if (s, m) != KNOWN)
    known = primary[KNOWN[0]][KNOWN[1]] in ("split", "does not carry")
    if five and known and all(positive_controls(places).values()):
        return "none"
    return "unsettled"


def compare_primary(rows: list[dict]) -> dict:
    """Described: per comparison (COMPARISONS), the primary group's hits under the first read only, under the second only,
    and the exact McNemar p (kinds.compare), when the record read both swaps it needs; else None."""
    prim = [r for r in rows if KK.in_group(r["kind"], "primary")]
    out = {}
    for c, (a, b) in COMPARISONS.items():
        if not (swap_read(rows, a[0]) and swap_read(rows, b[0])):
            out[c] = None
            continue
        out[c] = KK.compare([bool(r["hits"][hit_key(*a)]) for r in prim], [bool(r["hits"][hit_key(*b)]) for r in prim])
    return out


def by_relation(rows: list[dict]) -> dict:
    """Described: every relation's hits under every read of every swap the record read."""
    out = {}
    for rel in sorted({r["relation"] for r in rows}):
        sub = [r for r in rows if r["relation"] == rel]
        out[rel] = {"kind": sub[0]["kind"], "n": len(sub)}
        for s in SWAPS:
            if swap_read(sub, s):
                out[rel][s] = {x: sum(bool(r["hits"][hit_key(s, x)]) for r in sub) for x in READS[s]}
    return out


# ------------------------------------------------------------------------------------------------------------ verdict


def anchor_tolerance(validity: dict, n: int) -> int:
    """max(hits, floor(share x swaps)) on the pair's swaps (config validity.anchor_tolerance)."""
    return max(validity["anchor_tolerance"]["hits"], math.floor(validity["anchor_tolerance"]["share"] * n))


def agreement(mine: list[dict], kinds_rows: list[dict] | None, more_rows: list[dict] | None) -> dict:
    """The single swap's reads that are K8-kinds' or K8-more's own (AGREE) against their records of the same pair, swap
    by swap, when the swap lists are the same: {same_swaps: {kinds, more}, n, '<read>_same': swaps with the same hit or
    miss}. A record missing on this machine counts as not the same swaps."""
    sig = [(r["r"], r["d"], r["fold"]) for r in mine]
    theirs = {"kinds": kinds_rows, "more": more_rows}
    same = {k: v is not None and [(r["r"], r["d"], r["fold"]) for r in v] == sig for k, v in theirs.items()}
    out = {"same_swaps": same, "n": len(mine)}
    for read, (src, their_read) in AGREE.items():
        if same[src]:
            out[f"{read}_same"] = sum(bool(a["hits"][hit_key("single", read)]) == bool(b["hits"][their_read])
                                      for a, b in zip(mine, theirs[src]))
    return out


def shipped_expected(kc: dict, own: dict | None) -> dict:
    """The sha256 each file the image ships must have (config validity.shipped): K8's, K8-kinds' and K8-more's modules
    and configs as base records them, iKey's files as vendor records them, and this check's k8both.py and config.yaml as
    they are on the laptop when the card is made (own; None leaves those two unchecked, as in the tests of other
    parts)."""
    b = kc["base"]
    exp = {"k8.py": b["k8_code_sha256"]["k8.py"], "kinds.py": b["kinds_code_sha256"]["kinds.py"],
           "k8more.py": b["more_code_sha256"]["k8more.py"], "k8_config.yaml": b["k8_config_sha256"],
           "kinds_config.yaml": b["kinds_config_sha256"], "more_config.yaml": b["more_config_sha256"]}
    exp |= {f"vendor/{n}": h for n, h in kc["vendor"]["sha256"].items()}
    return exp | dict(own or {})


def expected_fuller(kc: dict, recipient: str, n_layers: int) -> dict:
    """What a pair's record must have read under the fuller swap: config fuller.chosen for the recipient, {read: False}
    when the floor kept the fuller swap out of it (a chosen entry with 'faults'), else its layers."""
    chosen = (kc["fuller"].get("chosen") or {}).get(recipient)
    if chosen is None:
        raise KeyError(f"no fuller swap chosen for {recipient}: the floors' rule runs first")
    if chosen.get("faults"):
        return {"read": False}
    return {"read": True, "band": list(chosen["band"]), "stride": chosen["stride"],
            "layers": stride_layers(band_layers(n_layers, chosen["band"]), chosen["stride"])}


def pair_validity(kc: dict, t: dict, p: dict, own: dict | None = None, stages: dict | None = None) -> list[str]:
    """Why one pair's record cannot be read (empty when it can), by config validity: the record of the config's pair
    and layers, not the smoke's; the fuller swap read as the floors' rule chose for the recipient; the no-ops at their
    lines; the swap list K8-kinds' (the record's sha256, one recomputed from its rows, and the length); the anchors'
    hits within the tolerance of K8-kinds' and K8-more's records, and the reads AGREE names agreeing with those records
    swap by swap on at least agreement_min of the swaps (record['agreement'], which the card attaches); the files the
    image shipped as expected; the facts and K8's keys files as base records them, the every-layer keys and the iKey
    maps as their own stages recorded (stages; None leaves those unchecked); the GPU of the type given; no out-of-sample
    fault."""
    name = f"{t['donor']}->{t['recipient']}"
    which = [p.get("donor"), p.get("recipient"), p.get("la"), p.get("lb")]
    if which != [t["donor"], t["recipient"], t["la"], t["lb"]] or p.get("n_limit"):
        return [f"{name}: the record is of {which} (n_limit {p.get('n_limit')})"]
    val, why = kc["validity"], []
    rows = p.get("rows") or []
    n_r = (p.get("layers") or [None, None])[1]
    try:
        exp = expected_fuller(kc, t["recipient"], n_r)
    except (KeyError, TypeError, ValueError) as e:
        exp = None
        why.append(f"{name}: {e}")
    got = p.get("fuller") or {}
    if exp is not None and ({k: got.get(k) for k in exp} != exp or got.get("read") != exp["read"]):
        why.append(f"{name}: the fuller swap read is not the one the floors' rule chose")
    for s in SWAPS:
        if s == "fuller" and not got.get("read"):
            continue
        noop = (sum(bool(r["hits"].get(hit_key(s, "noop"))) for r in rows) / len(rows)) if rows else 0.0
        if noop < val["noop_min"][s]:
            why.append(f"{name}: {s} no-op {noop:.4f} under {val['noop_min'][s]}")
    if swap_read(rows, "fuller") != bool(got.get("read")):
        why.append(f"{name}: the rows' fuller reads do not match the record's own entry (read {got.get('read')})")
    if (p.get("swaps_sha256") != t["swaps_sha256"] or len(rows) != t["swaps"]
            or KM.swaps_sha256([(r["r"], r["d"], r["fold"]) for r in rows]) != t["swaps_sha256"]):
        why.append(f"{name}: the swaps are not K8-kinds' ({len(rows)} swaps)")
    tol = anchor_tolerance(val, t["swaps"])
    for read in ANCHORS:
        k = sum(bool(r["hits"].get(hit_key("single", read))) for r in rows)
        if abs(k - t["anchors"][read]) > tol:
            why.append(f"{name}: single {read} {k} against the record's {t['anchors'][read]} (tolerance {tol})")
    ag = p.get("agreement") or {}
    if not all((ag.get("same_swaps") or {}).get(src) for src in ("kinds", "more")):
        why.append(f"{name}: no record of K8-kinds' and K8-more's on the same swaps to agree with")
    else:
        for read in AGREE:
            share = ag[f"{read}_same"] / ag["n"] if ag.get("n") else 0.0
            if share < val["agreement_min"]:
                why.append(f"{name}: single {read} agrees with its record on {share:.3f} of the swaps, under "
                           f"{val['agreement_min']}")
    shipped = p.get("shipped") or {}
    for f, h in shipped_expected(kc, own).items():
        if shipped.get(f) != h:
            why.append(f"{name}: the image shipped a {f} other than the one expected")
    inp = p.get("inputs") or {}
    b = kc["base"]
    if inp.get("facts_sha256") != b["facts_sha256"] or any(
            (inp.get("keys_sha256") or {}).get(m) != b["keys_sha256"][m] for m in (t["donor"], t["recipient"])):
        why.append(f"{name}: a facts or K8 keys file differs from K8's")
    if stages is not None:
        if any((inp.get("keys_all_sha256") or {}).get(m) != (stages.get("keys") or {}).get(m)
               for m in (t["donor"], t["recipient"])):
            why.append(f"{name}: an every-layer keys file differs from the one its stage recorded")
        if inp.get("ikey_sha256") is None or inp.get("ikey_sha256") != (stages.get("ikey") or {}).get(name):
            why.append(f"{name}: the iKey maps file differs from the one its stage recorded")
        names_used = (p.get("ikey") or {}).get("names_sha256") or {}
        if any(names_used.get(m) is None or names_used.get(m) != (stages.get("names") or {}).get(m)
               for m in (t["donor"], t["recipient"])):
            why.append(f"{name}: iKey's maps were fit on names other than the ones their stage recorded")
        if not all((stages.get("keys_ok") or {}).get(m) for m in (t["donor"], t["recipient"])):
            why.append(f"{name}: an every-layer keys record is missing or outside its line")
    if KK.gpu_type(t["gpu"]).upper() not in str(p.get("gpu", "")).upper():
        why.append(f"{name}: ran on {p.get('gpu')}, not on the {KK.gpu_type(t['gpu'])} given")
    if p.get("faults"):
        why.append(f"{name}: {len(p['faults'])} out-of-sample faults")
    return why


def assess(kc: dict, records: dict[str, dict | None], own: dict | None = None, stages: dict | None = None) -> dict:
    """The check's verdict from its pair records (name 'donor->recipient' -> what app.both_pair returned, with the
    card's 'agreement' attached, or None when missing), by config kc's rules.
      invalid     a record fails pair_validity;
      incomplete  else a record is missing (a call failed), never a silent pass;
      read        else: each map's outcome under each swap on every group, the reading from the six outcomes on the
                  primary group, the comparisons, and the described reads.
    When the status is not 'read', only the status, why, the missing pairs and each record's validity are returned (no
    outcome is seen before a failed pair is run again). A map whose own control, pooled over the pairs that read the
    swap, passes rules.chance_max on a group is 'chance limited' there."""
    rules = kc["rules"]
    meanings = kc["decision"]["meaning"]
    why, missing, validity, recs = [], [], {}, {}
    for t in kc["pairs"]:
        name = f"{t['donor']}->{t['recipient']}"
        p = records.get(name)
        if p is None:
            missing.append(name)
            continue
        w = pair_validity(kc, t, p, own, stages)
        why += w
        recs[name] = p
        rows = p.get("rows") or []
        validity[name] = {"ok": not w, "gpu": p.get("gpu"), "seconds": p.get("seconds"), "swaps": len(rows),
                          "anchors": {x: sum(bool(r["hits"].get(hit_key("single", x))) for r in rows)
                                      for x in ANCHORS},
                          "expected": t["anchors"], "tolerance": anchor_tolerance(kc["validity"], t["swaps"]),
                          "fuller_read": bool((p.get("fuller") or {}).get("read"))}
    if why or missing:
        status = "invalid" if why else "incomplete"
        return {"status": status, "why": why, "missing": missing, "validity": validity, "meaning": meanings[status]}

    bs, mp = rules["bootstrap"], rules["min_pairs"]
    names = list(recs)
    pairs = {}
    for name, p in recs.items():
        rows = p["rows"]
        pairs[name] = {"swaps": len(rows), "fuller": p.get("fuller"),
                       "groups": {s: read_pair(rows, s, min_self=rules["min_self_hits"], n_boot=bs["n"],
                                               seed=bs["seed"]) for s in SWAPS},
                       "noop": {s: (sum(bool(r["hits"][hit_key(s, "noop")]) for r in rows) / len(rows)
                                    if swap_read(rows, s) else None) for s in SWAPS},
                       "compare_primary": compare_primary(rows), "by_relation": by_relation(rows),
                       "ikey": p.get("ikey"), "maps": p.get("maps"), "counts": p.get("counts"),
                       "agreement": p.get("agreement")}
    chance, outcomes = {}, {}
    for s in SWAPS:
        chance[s], outcomes[s] = {}, {}
        read_in = [n for n in names if pairs[n]["groups"][s]["primary"]["read"]]
        for g in GROUPS:
            n_g = sum(pairs[n]["groups"][s][g]["n"] for n in read_in)
            pooled = {c: (100.0 * sum(pairs[n]["groups"][s][g]["reads"][c]["k"] for n in read_in
                                      if pairs[n]["groups"][s][g]["reads"]) / n_g if n_g else float("nan"))
                      for c in CONTROLS}
            chance[s][g] = {"pooled": pooled, "line": rules["chance_max"],
                            # a group with no swaps (nan) is left to 'not read'
                            "ok": {m: not pooled[CONTROL_OF[m]] > rules["chance_max"] for m in MAPS}}
            outcomes[s][g] = {m: KK.outcome([pairs[n]["groups"][s][g]["retention"][m] for n in names],
                                            [pairs[n]["groups"][s][g]["readable"] for n in names],
                                            match=rules["retention"]["match"], near=rules["retention"]["near"],
                                            min_pairs=mp, chance_ok=chance[s][g]["ok"][m])
                              for m in MAPS}
    primary = {s: outcomes[s]["primary"] for s in SWAPS}
    places = {s: outcomes[s]["places"] for s in SWAPS}
    reading = line_reading(primary, places)
    bt = rules["better"]
    comparisons = {}
    for c, (a, _) in COMPARISONS.items():
        # the extra hits as a share of the self-swap's hits under the first read's swap
        got = [(pairs[n]["compare_primary"][c],
                pairs[n]["groups"][a[0]]["primary"]["reads"].get("self_swap", {}).get("k", 0))
               for n in names if pairs[n]["compare_primary"][c] is not None]
        comparisons[c] = KK.better([x for x, _ in got], [k for _, k in got], min_pairs=bt["min_pairs"],
                                   min_share=bt["min_share"], alpha=bt["alpha"]) | {"pairs": len(got)}
    return {"status": "read", "why": [], "missing": [], "validity": validity, "outcomes": outcomes,
            "primary": primary, "controls": positive_controls(places), "reading": reading,
            "meaning": meanings[reading], "chance": chance, "comparisons": comparisons, "pairs": pairs}
