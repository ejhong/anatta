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

Registration: the ledger's "K8-more registered" entry (`lab/ledger/NOTES.md`), amended twice before any read (below).
`config.yaml` holds every setting, line and rule. Claude (Opus 5.5) wrote this check on 1 Dec 2026.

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
- **Swaps.** K8-kinds' swaps: 642, 642, 982, 982 and 661 per pair. They are made within folds cut by subject, among
  PopQA's facts both models recall. K8's validation split and facts with an answer inside the subject are left out.
  The two 7B-1.5B pairs share every swap, and so do the two 14B-7B pairs.
- **Fits**, closed form (`k8.fit_map`), from K8's stored keys, per fold:
  - *natural* (described): the other four folds' facts, i.e. K8-kinds' natural fit. It must give back K8-kinds' hits
    (the anchor), and it is what the bigger fit is compared with.
  - *more* (deciding): the natural fit's facts, plus every other fact both models recall in K8's stored keys.
    - **What is added.** CounterFact's facts, including those with an answer inside the subject. Also PopQA's facts
      that K8-kinds set aside: K8's validation split, and those with an answer inside the subject. A fit reads keys,
      not answers, so these do no harm there, though K8's own pooled fit left them out.
    - **What is left out.** Any added fact whose subject is the subject of a fact in the fold being read. Subjects are
      compared by `k8more.norm`: accents and Unicode forms set aside, case folded, punctuation as spacing, a leading
      "the" dropped.
    - **The check.** `k8more.more_faults` must find no swap whose subject is among the added facts of its fold. The
      run stops if it finds one, and the tests plant such leaks and check they are found.
- **Reads**, each swap:
  - natural and more;
  - a random rotation in each fit's means and scale (`k8.random_map`, K8's control seed);
  - the recipient's own key for the donor's subject (the self-swap, which retention divides by);
  - the no-op.

## The count (before any read; no swap read)

`app.py::count` ran on Modal with no GPU twice: before registration (1 Dec 2026, 23:00 UTC, $0.04) and after the cold
read with the stricter subject rule (23:43 UTC, $0.04; `results calib/k8-more/count-*.json`). The second dropped one
more fact in fold 0 of each pair. Nothing else changed.

| Pair | Swaps (same as K8-kinds) | Natural fit, per fold | Bigger fit, per fold | Smaller width |
|---|---|---|---|---|
| 7B → 1.5B | 642 (yes) | 505 to 539 | 1,900 to 1,937 | 1,536 |
| 1.5B → 7B | 642 (yes) | 505 to 539 | 1,900 to 1,937 | 1,536 |
| 14B → 7B | 982 (yes) | 773 to 812 | 2,425 to 2,468 | 3,584 |
| 7B → 14B | 982 (yes) | 773 to 812 | 2,425 to 2,468 | 3,584 |
| 14B → 1.5B | 661 (yes) | 517 to 552 | 1,779 to 1,819 | 1,536 |

**What the bigger fit adds.** These are pool counts, before a fold's exclusion, which drops 2 to 10 facts per fold.
The kinds of CounterFact's relations come from this check's own table (`config.yaml` cf_kinds), used only to describe
the fit:

| Pairs | Added in all | People | Works | Places | Other (products, organisations, origins) | Of them CounterFact's |
|---|---|---|---|---|---|---|
| 7B ↔ 1.5B | 1,402 | 372 | 35 | 279 | 716 | 1,194 |
| 14B ↔ 7B | 1,661 | 483 | 71 | 350 | 757 | 1,393 |
| 14B → 1.5B | 1,272 | 344 | 38 | 266 | 624 | 1,063 |

- **People.** People's facts in the fit grow 5.5 to 8.9 times, from 45 to 108 per fold.
- **Works.** Works' facts grow only 1.3 to 1.4 times, from 93 to 243 per fold. This is a floor: "country of origin" is
  filed under other, and many of its subjects are films and shows.
- **All facts.** In all, the fit grows 3.0 to 3.8 times. No swap's subject matched a natural-fit subject by the
  stricter rule.
- **Against the widths.** In the three pairs with Qwen2.5-1.5B, the bigger fit holds 1.16 to 1.26 times as many facts
  as that model has dimensions. There, in arithmetic, it can fix the rotation in every direction, which K8-kinds' fits
  could not. But with so few facts to spare, its weakest directions rest on few facts. In the two 14B-7B pairs it
  still holds fewer than 3,584.

## The rules (fixed before any read; K8-kinds' rules, unchanged)

**Validity**, per pair. A miss makes the run invalid, and only the status and why are printed.
- The no-op reaches at least 0.97 on all swaps.
- The swap list is K8-kinds' (sha256 and length), by the record's own sha256 and by one recomputed from its rows.
- The natural fit's hits and the self-swap's, on all swaps, are within max(3, floor(0.01 × swaps)) of K8-kinds'
  record (6 to 9 hits; on the same GPU type the expectation is exact).
- The natural fit's, the self-swap's and the random control's reads agree with K8-kinds' record of the same pair, swap
  by swap, on at least 95% of the swaps. A row out of place would agree on about 50 to 62% on the first two.
- The files the image ships equal base's sha256: K8's and K8-kinds' modules and configs. This check's k8more.py and
  config.yaml must equal the laptop's when the card is made.
- The facts and keys files are K8's.
- The GPU is of the type given.
- There is no out-of-sample fault.

A failed pair is run again once (`app.py::rerun`, after a ledger line, which marks the attempt before it calls). A
second failure stops the check, and it goes to Eugene.

**Outcome** of each fit on the primary group (people and works: every kind but places), over the five pairs, by
`kinds.outcome`. A pair's group is readable with at least 30 self-swap hits.
- *chance limited*: the fit's own random control, pooled over the pairs, passes 5%;
- *not read*: fewer than 4 pairs are readable;
- *carries at match*: at least 4 readable pairs reach 0.50;
- *carries at near*: at least 4 reach 0.40;
- *does not carry*: at least 4 fall under 0.40;
- *split*: otherwise.

**Reading**, from the bigger fit's outcome. The primary group is about three quarters works by self-swap hits (67 to
77% per pair in K8-kinds), so each meaning speaks of that pooled group.
- **mended**: it carries, at match or near.
  - The instrument can be mended with data.
  - The self is one subject, not a kind with hundreds of facts in the fit, so step 2 as designed still cannot read it.
  - The thread's design is rethought and put to Eugene before anything is read through the map.
- **not_mended**: it does not carry.
  - The stored data does not bring the pooled group to 0.40 at K8's layers.
  - It does not show that people were tested at an eightfold dose: people alone are readable in only two pairs, which
    share every swap.
  - That step 1's twin and step 2 cannot be read with this instrument is K8-kinds' finding, not this check's.
  - As put to Eugene, the map line closes, with the finding on the site.
  - Not tried: a fit with many more works facts, a fit with many more facts than are stored, other layers, another
    kind of map.
- **unsettled**: split, not read or chance limited. It is put to Eugene with the numbers, and nothing is read through
  the map.

**The wording of each combination**, fixed after the cold read and before any read (`k8more.combination`, config
`decision.combinations`). The reading itself is unchanged.
- *not_mended, and more_helps holds*: more stored facts help, short of the line. The stored data is too little, or of
  the wrong kinds, since it adds few works facts.
- *not_mended, and more_helps does not hold*: three to four times the facts, mostly of other kinds, leave the map where
  it was.
- *split by width*: the bigger fit reaches 0.40 in all three pairs with Qwen2.5-1.5B, where it outnumbers that model's
  dimensions, and in neither 14B-7B pair. That is the span account's pattern. It points to a fit with more facts than
  the wider models have dimensions. That needs new keys (a pass of each model over more facts), and it is put to
  Eugene with that step's cost.
- *any other split*, *chance limited* or *not read*: put to Eugene with the numbers.

**Power**, written after the cold read and before any read. Starting from K8-kinds' natural hits on the primary group:
- **What the 0.40 line needs.** 8, 10 and 11 more hits in the three pairs with Qwen2.5-1.5B; 40 and 45 more in 14B → 7B
  and 7B → 14B.
- **How much people can supply.** People have 63 self-swap hits in each 14B-7B pair (22 and 21 under the natural fit).
  So even people carried wholly would add only about 41 or 42.
- **So mended needs works to move.** Works' retention in at least one 14B-7B pair must rise from about 0.20 to about
  0.30 or more. The fit there still holds fewer facts than dimensions.
- **In short.** The test can see a yes, but narrowly. The likelier readings are not_mended or a split by width, and each
  is worded above.

**Comparison** (beside the reading): `more_helps`, the bigger fit against the natural fit on the primary group, by
`kinds.better`. It holds if all three of these do:
- the bigger fit is ahead in at least 4 pairs;
- its extra hits are at least 0.10 of the self-swap hits;
- the exact McNemar p is under 0.05.

**Described, never deciding.**
- Works and people apart, and every relation.
- Places under each fit, and the bigger fit against the natural one on the same swaps, group by group
  (`k8more.compare_groups`). On places this shows whether the bigger fit's means and scale cost anything.
- The controls by kind.
- What each fold's fit adds.
- Each donor key's share in each fit's span.
- The agreement with K8-kinds' record, swap by swap, in full.
- Each fit's cross-covariance (`k8more.cross_rank`):
  - its rank at relative tolerances 1e-2, 1e-4 and 1e-6;
  - its smallest singular value over its largest;
  - its distinct rows (keys repeat when a subject starts several prompts);
  - its rounding level.
- **Numerically fixed** (`k8more.numerically_fixed`): whether a pair's bigger fit fixes the rotation in every
  direction. It counts as fixed if, in every fold, the fit has more distinct rows than the smaller width, and its
  weakest direction is at least ten times the natural fit's rounding level. This was amended after the smoke and again
  after the cold read, before any read. A single tolerance on the cross-covariance misled: its singular values are on
  the square of the keys' scale, and 1e-6 sits near float32's rounding. Numerically fixed is not well estimated.
- **The span account's prediction**, written after the count and before any read:
  - **p1**: the bigger fit raises people's retention more than works'. It is asked only where people are readable: the
    two 14B-7B pairs, which share every swap, so it is in effect one comparison. People's control under the bigger fit
    is shown beside it; in K8-kinds people's controls ran 6 to 8% in those pairs.
  - **p2**: in the three pairs with Qwen2.5-1.5B, it raises works' retention too (works' extra hits, exact McNemar p
    under 0.05).

## Limits, known now

- **One family, one setting.** One family of models, two fact sources with the lab's sentence for each PopQA relation,
  and K8's layers, which were chosen for PopQA's natural fit.
- **The fit's frame moves.** The added facts are mostly not people or works, and they move the fit's means and scale.
  K8's own pooled fit (CounterFact's and PopQA's training facts together) is the nearest evidence that this does no
  harm: its scale was within 3% of the PopQA fit's, and it gained hits in all five pairs (42 → 48, 54 → 64, 56 → 63,
  69 → 81, 50 → 56). But it was read on K8's mostly-places test swaps. The bigger fit against the natural one on places
  (described) shows any cost here.
- **One control for the deciding fit.** Its chance rests on one control, a random rotation in its own frame. K8's
  protocol, and K8-kinds' natural fit, used the larger of random and shuffled. K8-kinds' new fits used random alone, as
  here. The 5% line has room: K8-kinds' primary controls ran 1.7 to 2.9% per pair.
- **People are thin.** People alone were readable in only two pairs in K8-kinds, and their controls ran 6 to 8% there.
- **Pairs share facts.** The two 7B-1.5B pairs share every swap, and so do the two 14B-7B pairs. So 4 of 5 pairs is a
  weaker guard than five independent tests.
- **Near-twin subjects.** The stricter subject rule leaves out Unicode, accent, punctuation and "the" twins. Subjects
  that differ in other ways, such as an article inside or a translation, are not caught.
- **More facts than are stored.** A fit with many times more facts than are stored would need new keys (a pass of each
  model over more facts). It is not tried here.

## After the Opus cold read (1 Dec 2026)

One fresh Opus agent read the registration and its code before any pair ran
(`lab/ledger/checks/2026-12-01-k8-more-registration-opus-check.md`). It found no blocker, two should-fix items and
several minor ones. Before any read, the check took these:
- the meanings' wording, the combinations and the power note (the two should-fix items);
- the corrected numbers;
- the stricter subject rule, with a recount;
- the recomputed swap hash, the agreement with K8-kinds and the shipped files as validity checks;
- the described comparison by group;
- the numerically-fixed measure with distinct rows;
- people's control beside p1;
- the rerun mark;
- notes on the one control, the pooled fit's evidence and the works floor.

A last smoke then ran on the exact code. The ledger's amendment entry grades each point.

## Cost

Cap $3 for the whole check: the counts, the smokes and the five pairs. Expected about $1.2: six reads a swap, where
K8-kinds took eleven (its longest pair took 279 s). Each call is charged at (seconds + 90) at the lab's Modal rate for
its GPU, with 4 cores and 32 GiB. The pairs go in waves sized by their worst cases (the 900 s timeout plus 90 s), so the
cap holds whatever happens.

## Running it

From the repo root, with the Modal CLI's venv (anatta is not installed there):

    PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::count
    PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::smoke
    PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::main
    PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::card
    PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_more/app.py::rerun --donor D --recipient R

Results go to `<results_root>/calib/k8-more/` (outside git), and the card to `results/cards/k8-more.json` (numbers
only). Tests: `.venv/bin/python -m pytest calibration/k8_more`.
