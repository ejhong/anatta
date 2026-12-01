# K8-kinds: does the shared map carry people and works?

**Question.** Calibration K8 (Plato's Key with the lab's own code, graded **near** on 1 Dec 2026) found that its map
carries places at about the published strength and people and works hardly at all. Capitals and countries kept 0.51 to
0.70 of a self-swap; author, screenwriter and genre kept 0.18 to 0.39, on 2 to 19 swaps per relation and pair. Over all
of K8's graded swaps that are not places, its map kept 0.17 to 0.29 of the self-swap (3 of 14, 4 of 21, 9 of 53, 11 of
65 and 7 of 24 hits): that is the baseline here. This check asks two things before the line goes on:

1. Does a map fit with the kinds of fact **weighted alike** carry people and works?
2. Does a map fit **without a kind** carry that kind?

**Why it is run.** Steps 1 and 2 of ideas entry 128 read the self and goodness through the map, and neither is a place.
K8's recorded look at why (ledger, 1 Dec, 18:01 UTC) named three things that go with the shortfall, none of them a
cause. The first is the fit's mix of kinds: places are 61 to 75% of K8's graded swaps (capital and country alone, 58 to
72%). The second is geometry that differs by kind. The third is chance rates, since K8 recorded no control by relation.
A conjecture was also noted: with 498 to 765 facts in 1,536 to 5,120 dimensions, the data fix the rotation only on the
span of the facts it was fit on. Eugene said yes to this check on 1 Dec 2026 ("yes go ahead", to about $2 to $3 with
one Opus review before it runs).

Registration: the ledger's "K8-kinds registered" entry (`lab/ledger/NOTES.md`), amended twice after the smoke and once
after the Opus cold read (`lab/ledger/checks/2026-12-01-k8-kinds-registration-opus-check.md`), each before any pair was
read. `config.yaml` holds every setting, line and rule. Claude (Opus 5.5) wrote this check on 1 Dec 2026.

## What it reads, and what it leaves alone

K8 is graded and frozen. This check reads K8's stored keys and facts on the anatta-runs volume, mounted read-only:
`/runs/k8/mend3/keys/<model>.pt` and `/runs/k8/data/facts3.json`, whose sha256 must equal those K8's card records.
It imports K8's pure module `k8.py` as it is. The helpers it needs from K8's `app.py` (the model loader, K8's
selection of facts, the swap hook, generation and the answer match) are copied unchanged, and the tests compare their
syntax trees with K8's file. The swap, the generation settings, the match and the selection are therefore K8's own.
Each pair runs on the GPU type K8 graded it on (an L40S for four pairs, an H100 for 14B into 1.5B), since with fewer
facts than dimensions the part of R off the facts' span is set by rounding, and rounding differs between GPU types. It
changes nothing K8 graded and does not re-grade K8.

## The design

- **Pairs and layers.** K8's five Qwen2.5 base pairs, each at the layers K8 graded it at (its card's best layers).
  There is no new layer choice. This favours the natural fit a little: K8 chose the layers for its own map on
  validation swaps where places dominate.
- **Facts.** K8's own selection (PopQA, facts both models recall, none with its answer inside its subject), less K8's
  validation split, since K8 chose its layers on it. K8's training and test splits are pooled and cut into five folds
  by the sha256 of `k8-kinds:<subject>`. This gives about four times K8's graded swaps, so people and works can be read
  per pair. K8 was graded on 39 to 88 such swaps per pair.
- **Kinds**, fixed before any read, by what the subject is (`config.yaml` kinds):
  - places: capital, capital of, country;
  - works: author, composer, director, producer, screenwriter, genre (genre's subjects include artists);
  - people: occupation, place of birth, father, mother, religion, sport (sport's subjects include teams);
  - other: color.
  The **primary group**, read for the decision, is every kind but places. A kind is a set of relations, not a type of
  subject.
- **Swaps.** Within each fold, made by K8's `make_swaps`: one donor per recipient, from the same relation, with a
  distinct answer that does not appear in the recipient's subject. `kinds.build_sets` makes every set a pair fits on or
  reads, and `kinds.out_of_sample_faults` must find no swap whose subject is in a set it is read under (the run stops
  if it finds one; the tests plant such leaks and check they are found).
- **Fits**, all closed form like K8's map, from K8's stored keys:
  - *natural*: `k8.fit_map` on the other four folds' facts. This is K8's map, on the natural mix of kinds.
  - *balanced*: the same facts, weighted so that each kind present has the same total weight (`kinds.fit_map_weighted`:
    weighted means, R from the weighted cross-covariance, the weighted scale). With equal weights it is K8's map on the
    span of its facts; off the span, each takes whatever completion the SVD returns.
  - *held out*: `k8.fit_map` on every non-validation fact not of the swap's kind, from all folds, read on that kind's
    swaps. A map fit without works carries works only if it generalises across kinds. Holding out works or people
    leaves a fit about the size of the natural one. Holding out places leaves about a third of that, so places held out
    is described only. Since the smoke, the fit also leaves out any fact whose subject is also a subject of the
    held-out kind: a subject under two templates with nothing before the slot (a team under "sport" and under
    "country") has one key, so a held-out subject's key could otherwise enter the fit through another kind. The folds
    already keep a subject's facts together. A held-out fit still holds the other non-place kinds.
  - *centred held out* (described, never deciding; added after the cold read): the held-out fit's rotation and scale,
    centred on the swap's kind's own facts in the other folds. A held-out fit centres and scales a kind with other
    kinds' means; this read tells a failure of the rotation from one of the means.
- **Reads, on every swap.** Each fit; the self-swap (the recipient's own key for the donor subject: the ceiling); the
  controls, each with K8's seed: a random rotation with the natural fit's means and scale, the natural fit on shuffled
  rows, and (after the cold read) a random rotation with each other fit's means and scale, so that each fit's chance is
  read in its own frame; the no-op (the recipient's own key written back). Eleven reads a swap.
- **The anchor.** K8's graded map read on K8's graded test swaps must give K8's rotated hits, and the self-swap on the
  same swaps (no map) must give K8's self-swap hits, each within max(3, 2% of the swaps). That shows the wrapper is
  K8's instrument; the self-swap tells a fault in the hook or the selection from a map's rounding.
- **The span**, beside the decision. For each donor key: the share of its energy, about the training mean, that lies
  in the span of the keys its map was fit on. This is computed under the natural fold fit and under the held-out fit.

## The rules (fixed before any read)

- **Validity.** Per pair: the no-op at least 97% on all swaps; the anchor and its self-swap within tolerance; the facts
  and keys files equal to K8's; each record's own donor, recipient and layers equal to the config's; the GPU of the type
  given. A miss makes the run invalid, and a missing pair makes it incomplete, never a silent pass. While either holds,
  nothing is printed but the status and why: no outcome is seen. The pair is run once more, alone, on its GPU type,
  after a ledger line (`app.py::rerun`); its first record or error stays and is listed on the card. A second failure
  stops the check with no reading, and it goes to Eugene.
- **Readable.** A pair's group is read when its self-swap hits number at least 30.
- **Chance**, per fit and group (after the cold read; it replaces a run-wide line on the natural fit's controls):
  pooled over the pairs, the larger of the fit's own controls must be at most 5% (K8's near line for controls).
  Otherwise the fit is "chance limited" on that group, and in the line's reading it counts as not read.
- **Each fit's outcome** on the primary group comes from its retention per pair: its hits over the self-swap's on the
  same swaps. The lines are K8's.
  - chance limited: as above;
  - carries at match: at least 4 of 5 readable pairs at 0.50 or more;
  - carries at near: at least 4 at 0.40 or more;
  - does not carry: at least 4 under 0.40;
  - not read: fewer than 4 pairs readable;
  - split: anything else.
- **The line's reading** (`kinds.line_reading`; what each means is in `config.yaml` decision.meaning):
  - *held out*, if the held-out fit carries and so does the balanced or the natural fit: a map carries relations it
    was not fit on. Its fit still held the other non-place kinds, and a kind's subjects are not all of one type, so
    this is not a type of subject it never saw. Step 2's design (fit on some kinds, read others) may go ahead only
    with fits that hold non-place kinds, with its own floors and a positive control in every band.
  - *kind in fit*, if the balanced or the natural fit carries and the held-out fit does not (it failed, split, was not
    read or was chance limited): the map carries people and works when their kind is in its fit, and is not shown to
    carry a kind left out of it. Later steps fit with every band's kind in it; a band with no facts of its own kind in
    the fit cannot be read with this map.
  - *none*, if every fit does not carry: the map carries places but not people and works, with PopQA's 100 to 300
    facts of those kinds per pair at K8's layers, even weighted alike. Step 2 cannot be read with a map of this size at
    these layers. It is put to Eugene, and it is a finding about the instrument.
  - *unsettled*, otherwise, including when only the held-out fit carries (a fit that never saw the kind beating fits
    that hold it is itself a warning): put to Eugene with the numbers. No band is read through the map until a larger
    check settles it.

  The fit later steps use is chosen only among the balanced and natural fits that carry: balanced if it carries and
  its outcome is at least the natural fit's level, else natural. History: the registered rule took the first fit that
  carries in the order held out, balanced, natural, which could read "balanced" while the natural fit carried better
  and "none" where a fit was split (amended after the smoke); after the cold read, a held-out fit carrying alone no
  longer reads as held out, and the later fit is never one that does not carry.
- **Beside the reading**, decided by fixed rules but not deciding anything:
  - *balance helps* (balanced against natural), *the kind in the fit helps* (natural against held out) and, described,
    *centring helps* (centred held out against held out), on the primary group. Each holds if the first fit has more
    hits in at least 4 of 5 pairs, and summed over the pairs its extra hits come to at least 10% of the self-swap hits,
    with the exact McNemar test on the summed counts at p < 0.05. The pairs share facts, so that p is optimistic; the
    count of pairs is the guard.
  - *the span account* (the data fix R only on their span, and people and works lie outside it). Three predictions:
    - s1: the primary group's donors have a lower mean share than places' under the natural fits;
    - s2: the held-out fits lower that share (described: expected by construction);
    - s3: among primary swaps whose self-swap hits, the natural fit's hits have a higher mean share than its misses.

    It is "supports" if s1 and s3 each hold in 4 pairs, "against" if s1 or s3 fails in 4 (after the cold read: s1 is
    nearly given by the mix of kinds, so s3 must be able to fail it), and "unclear" otherwise. With s1 given, s3 alone
    would reach 4 of 5 by chance about 19% of the time, more since the pairs share facts: "supports" is a weak reading.
- **Described only:** works and people apart; places under each fit (does balancing cost places?); places held out;
  the centred held-out read; every relation; the controls by kind and by relation.

## Known limits, said before the run

- One family (Qwen2.5 base), one fact set (PopQA under the lab's templates), K8's layers.
- People are few in the pairs into Qwen2.5-1.5B (father and sport, mostly). The primary group is read whole; works and
  people apart are described only.
- The five pairs share facts (both directions of 1.5B and 7B use the same facts), so 4 of 5 is not five independent
  tests.
- With fewer facts than dimensions, R off the facts' span is whatever completion the SVD returns. It is the same for
  K8's map and every fit here; the span reading is about it.
- The kinds weighted alike give each person fact in the pairs into 1.5B about ten times a place fact's weight. A noisy
  balanced fit is possible.
- A "none" speaks for fits of PopQA's size at K8's layers. The span account's obvious remedy, more facts of the same
  kinds (CounterFact's people and works, say), is not tried here.

## Cost

About $1.5 to $2 on Modal (one call per pair; no layer grid), within a cap of $5 for the whole check, smokes included.
The pairs go in waves sized so the cap holds even if every call ran to its timeout (1,200 s, raised from 900 s after the
cold read for the added reads) on its GPU type.

## Running it

```
PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_kinds/app.py::smoke   # read as nothing
PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_kinds/app.py::main
PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_kinds/app.py::card    # the reading again
PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_kinds/app.py::rerun --donor D --recipient R   # once
```

Results go outside git to `<results_root>/calib/k8-kinds/`. The card goes to `results/cards/k8-kinds.json`, numbers
only.
