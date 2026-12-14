"""Neutral transfer design. Construct disjoint, matched fit pools without opening any outcomes.

Inputs are opaque identifiers for one canonical entity apiece. Alias, template and
answer separation in the upstream inventory must be audited before any model runs.
Returns ID schedules for the data custodian. Never pass IDs or stratum labels to a fitter.
"""
from collections import defaultdict
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Subject:
    uid: str
    category: str
    context: str
    donor_tokens: int
    recipient_tokens: int

    @property
    def stratum(self):
        return (self.context, self.donor_tokens, self.recipient_tokens)


def plan(rows, *, target, replacement, held_out, quota, seed):
    """Replace only the target slice of a fixed background in the category-absent arm.

    quota gives a positive number of subjects per category per stratum. For each,
    reserve a second, independent inventory with the same counts. No fitting or sampling
    based on model performance. Shortfalls stop the design, never silently shrink it.
    """
    rows = list(rows)
    ids = {r.uid for r in rows}
    if not rows or len(ids) != len(rows) or not all(ids) or not held_out or ids.intersection(held_out):
        raise ValueError("empty, duplicated or crossing an evaluation boundary")
    if not quota or any(type(q) is not int or q < 1 for q in quota.values()):
        raise ValueError("invalid quota")
    by = defaultdict(list)
    for r in rows:
        if not r.category or not r.context or min(r.donor_tokens, r.recipient_tokens) < 1:
            raise ValueError("missing category, context or tokens")
        by[r.category, r.stratum].append(r.uid)
    categories = {r.category for r in rows}
    if target == replacement or not {target, replacement} <= categories or len(categories) < 3:
        raise ValueError("need a target, replacement and shared background")
    rng = Random(seed)
    samples = {}
    for cat in sorted(categories):
        primary, secondary = [], []
        for stratum, n in sorted(quota.items()):
            available = sorted(by[cat, stratum])
            if len(available) < 2 * n:
                raise ValueError(f"insufficient support: need {2*n}, found {len(available)}")
            batch = rng.sample(available, 2 * n)
            primary.extend(batch[:n])
            secondary.extend(batch[n:])
        samples[cat] = (primary, secondary)

    def shuffle(items):
        return tuple(rng.sample(items, len(items)))

    result = {}
    for arm, omit in [("included", replacement), ("excluded", target)]:
        left, right = ([i for c in sorted(categories - {omit}) for i in samples[c][j]] for j in (0, 1))
        paired = shuffle(left)
        result[arm] = {
            "paired": (paired, paired),
            "unlabelled_same_pool": (shuffle(left), shuffle(left)),
            "unlabelled_disjoint": (shuffle(left), shuffle(right)),
        }
    return result
