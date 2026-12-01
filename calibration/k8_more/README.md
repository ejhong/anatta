# K8-more: does the shared map carry people and works with every stored fact in its fit?

**Question.** K8-kinds (graded **none** on 1 Dec 2026) found that calibration K8's map carries places but not people
and works. Weighting the kinds alike did not help, and a map fit without a kind carried almost nothing of it. On people
and works its natural fit kept 0.23 to 0.29 of what the model's own state recovers, against the line of 0.40. Every
fit there held PopQA's facts only: 505 to 812 facts per fold, in models of 1,536 to 5,120 dimensions. With fewer facts
than dimensions, the facts fix the rotation only along their span, and off it the rotation is whatever the SVD returns.
This check asks one thing: **does a fit that also holds every other fact both models recall in K8's stored keys carry
people and works?** Those facts are CounterFact's, plus PopQA's that K8-kinds set aside.

**Why it is run.** After K8-kinds, the driver recommended to Eugene one last check of the tool, about $2, from K8's
stored keys, with nothing downloaded or trained. If yes, the tool can be mended with data and the thread's design is
rethought. If no, the map line closes. Eugene said "Go ahead" (1 Dec 2026). The recommendation said CounterFact's facts
were probably mostly about people and had to be counted first. The count, run before registration, found that they are
not: most are products and organisations (below).

Registration: the ledger's "K8-more registered" entry (`lab/ledger/NOTES.md`). `config.yaml` holds every setting, line
and rule. Claude (Opus 5.5) wrote this check on 1 Dec 2026.

## What it reads, and what it leaves alone

K8 and K8-kinds are graded and frozen. This check reads K8's stored keys and facts on the anatta-runs volume, mounted
read-only: `/runs/k8/mend3/keys/<model>.pt` and `/runs/k8/data/facts3.json`, whose sha256 must equal those K8's card
records. It imports K8's `k8.py` and K8-kinds' `kinds.py` as they are. The helpers it needs from K8's `app.py` are
copied unchanged, and the tests compare their syntax trees with K8's file. The swaps are K8-kinds' own: `kinds.build_sets`
on K8's selection, with K8-kinds' folds and swap seed. Each pair's swap list is checked against the sha256 of K8-kinds'
record, by the count before registration and in each pair's call before any read. Each pair runs on the GPU type K8
graded it on. Nothing K8 or K8-kinds graded is changed or re-graded.

## The design

- **Pairs and layers.** K8's five Qwen2.5 base pairs, at K8's graded layers. There is no new layer choice.
- **Swaps.** K8-kinds' swaps: 642, 642, 982, 982 and 661 per pair. They are within folds cut by subject, among PopQA's
  facts both models recall, less K8's validation split.
- **Fits**, closed form (`k8.fit_map`), from K8's stored keys, per fold:
  - *natural* (described): the other four folds' facts, i.e. K8-kinds' natural fit. It must give back K8-kinds' hits
    (the anchor), and it is what the bigger fit is compared with.
  - *more* (deciding): the natural fit's facts, plus every other fact both models recall in K8's stored keys. That is
    CounterFact's facts, and PopQA's set aside by K8-kinds: K8's validation split, and those with an answer inside the
    subject. Any added fact whose subject (case and spacing aside) is the subject of a fact in the fold being read is
    left out. `k8more.more_faults` must find no swap whose subject is among the added facts of its fold. The run stops
    if it finds one, and the tests plant such leaks and check they are found.
- **Reads**, each swap: natural, more, a random rotation in each fit's means and scale (`k8.random_map`, K8's control
  seed), the recipient's own key for the donor's subject (the self-swap, which retention divides by), and the no-op.

## The count (before registration; no swap read)

`app.py::count` ran on Modal with no GPU (1 Dec 2026, 23:00 UTC, $0.04; `results calib/k8-more/count-*.json`).

| Pair | Swaps (same as K8-kinds) | Natural fit, per fold | Bigger fit, per fold | Smaller width |
|---|---|---|---|---|
| 7B → 1.5B | 642 (yes) | 505 to 539 | 1,900 to 1,937 | 1,536 |
| 1.5B → 7B | 642 (yes) | 505 to 539 | 1,900 to 1,937 | 1,536 |
| 14B → 7B | 982 (yes) | 773 to 812 | 2,425 to 2,468 | 3,584 |
| 7B → 14B | 982 (yes) | 773 to 812 | 2,425 to 2,468 | 3,584 |
| 14B → 1.5B | 661 (yes) | 517 to 552 | 1,779 to 1,819 | 1,536 |

**What the bigger fit adds** (the pool before a fold's exclusion, 1 to 10 facts per fold). The kinds of CounterFact's
relations are this check's own table (`config.yaml` cf_kinds), used only to describe the fit:

| Pairs | Added in all | People | Works | Places | Other (products, organisations, origins) | Of them CounterFact's |
|---|---|---|---|---|---|---|
| 7B ↔ 1.5B | 1,402 | 372 | 35 | 279 | 716 | 1,194 |
| 14B ↔ 7B | 1,661 | 483 | 71 | 350 | 757 | 1,393 |
| 14B → 1.5B | 1,272 | 344 | 38 | 266 | 624 | 1,063 |

So people's facts in the fit grow 6 to 8 times (from 45 to 101 per fold), and works' only about 1.3 times (from 93
to 243). No swap's subject matched a natural-fit subject up to case and spacing. In the three pairs with Qwen2.5-1.5B,
the bigger fit holds more facts than that model has dimensions. There, the fit can fix the rotation everywhere, not
only along the facts' span, which K8-kinds' fits could not. In the two 14B-7B pairs it still holds fewer than 3,584.

## The rules (fixed before any read; K8-kinds' rules, unchanged)

- **Validity**, per pair; a miss makes the run invalid, and only the status and why are printed:
  - the no-op at least 0.97 on all swaps;
  - the swap list K8-kinds' (sha256 and length);
  - the natural fit's hits and the self-swap's on all swaps within max(3, floor(0.01 × swaps)) of K8-kinds' record
    (6 to 9 hits; on the same GPU type the expectation is exact);
  - the facts and keys files K8's;
  - the GPU of the type given;
  - no out-of-sample fault.
  A failed pair is run again once (`app.py::rerun`, after a ledger line). A second failure stops the check, and it
  goes to Eugene.
- **Outcome** of each fit on the primary group (people and works: every kind but places), over the five pairs, by
  `kinds.outcome`. A pair's group is readable with at least 30 self-swap hits.
  - *chance limited*: the fit's own random control, pooled over the pairs, passes 5%;
  - *not read*: fewer than 4 pairs are readable;
  - *carries at match*: at least 4 readable pairs reach 0.50;
  - *carries at near*: at least 4 reach 0.40;
  - *does not carry*: at least 4 fall under 0.40;
  - *split*: otherwise.
- **Reading**, from the bigger fit's outcome:
  - **mended**: it carries, at match or near. The instrument can be mended with data. The self is one subject, not a
    kind with hundreds of facts in the fit, so step 2 as designed still cannot read it. The thread's design is
    rethought and put to Eugene before anything is read through the map.
  - **not_mended**: it does not carry. The stored data cannot mend the map at K8's layers. Step 1's twin and step 2
    cannot be read with this instrument. As put to Eugene, the map line closes, with the finding on the site. Not
    tried: a fit with many more facts than are stored, other layers, another kind of map.
  - **unsettled**: split, not read or chance limited. Put to Eugene with the numbers; nothing is read through the map.
- **Comparison** (beside the reading): `more_helps`, the bigger fit against the natural fit on the primary group, by
  `kinds.better`. It holds if the bigger fit is ahead in at least 4 pairs, its extra hits are at least 0.10 of the
  self-swap hits, and the exact McNemar p is under 0.05.
- **Described, never deciding.** Works and people apart; places under each fit; every relation; the controls by kind;
  what each fold's fit adds; each donor key's share in each fit's span; and the natural fit's agreement with K8-kinds'
  record, swap by swap. Also each fit's cross-covariance rank against the smaller width, at relative tolerances 1e-2,
  1e-4 and 1e-6, with its smallest singular value over its largest. A pair's bigger fit is "fixed everywhere" if its
  rank at 1e-6 equals the smaller width in every fold. This was amended after the smoke, before any read. A single
  tolerance of 1e-4 counted 1,445 of 1,536 directions for Qwen2.5-1.5B into itself, where its keys span all 1,536:
  the cross-covariance's singular values are on the square of the keys' scale. Also the span account's
  prediction, written after the count and before any read:
  - **p1**: the bigger fit raises people's retention more than works' (asked where people are readable: the two 14B-7B
    pairs in K8-kinds);
  - **p2**: in the three pairs with Qwen2.5-1.5B, it raises works' retention too (works' extra hits, exact McNemar p
    under 0.05).

## Limits, known now

- One family of models, two fact sources with the lab's sentence for each PopQA relation, K8's layers. The layers
  were chosen for PopQA's natural fit.
- The added facts are mostly not people or works, and they move the fit's means and scale toward products and
  organisations. K8-kinds found that centring a held-out fit on the kind's own facts did not help (19 against 10
  discordant hits), so the means are not varied here.
- People alone were readable in two pairs only in K8-kinds, and their controls ran near 5%.
- The five pairs share facts (the two 7B-1.5B pairs share every swap), so 4 of 5 pairs is a weaker guard than five
  independent tests.
- A fit with many times more facts than are stored would need new keys (a pass of each model over more facts). It is
  not tried here.

## Cost

Cap $3 for the whole check: the count, the smoke and the five pairs. Expected about $1: six reads a swap, where
K8-kinds took eleven (its longest pair took 279 s). Each call is charged at (seconds + 90) at the lab's Modal rate for
its GPU, with 4 cores and 32 GiB. The pairs go in waves sized by their worst cases (the 900 s timeout plus 90 s), so
the cap holds whatever happens.

## Running it

From the repo root, with the Modal CLI's venv (anatta is not installed there):

    PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::count
    PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::smoke
    PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::main
    PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::card
    PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::rerun --donor D --recipient R

Results go to `<results_root>/calib/k8-more/` (outside git), and the card to `results/cards/k8-more.json` (numbers
only). Tests: `.venv/bin/python -m pytest calibration/k8_more`.
