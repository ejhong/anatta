# K8-kinds: does the shared map carry people and works?

**Question.** Calibration K8 (Plato's Key with the lab's own code, graded **near** on 1 Dec 2026) found that its map
carries places at about the published strength and people and works hardly at all. Capitals and countries kept 0.51 to
0.70 of a self-swap; author, screenwriter and genre kept 0.18 to 0.39, on 2 to 19 swaps per relation and pair. This
check asks two things before the line goes on:

1. Does a map fit with the kinds of fact **weighted alike** carry people and works?
2. Does a map fit **without a kind** carry that kind?

**Why it is run.** Steps 1 and 2 of ideas entry 128 read the self and goodness through the map, and neither is a place.
K8's recorded look at why (ledger, 1 Dec, 18:01 UTC) named three things that go with the shortfall, none of them a
cause. The first is the fit's mix of kinds: places are 58 to 72% of K8's swaps. The second is geometry that differs by
kind. The third is chance rates, since K8 recorded no control by relation. A conjecture was also noted: with 498 to 765
facts in 1,536 to 5,120 dimensions, the data fix the rotation only on the span of the facts it was fit on. Eugene said
yes to this check on 1 Dec 2026 ("yes go ahead", to about $2 to $3 with one Opus review before it runs).

Registration: the ledger's "K8-kinds registered" entry (`lab/ledger/NOTES.md`). `config.yaml` holds every setting,
line and rule as registered. Claude (Opus 5.5) wrote this check on 1 Dec 2026.

## What it reads, and what it leaves alone

K8 is graded and frozen. This check reads K8's stored keys and facts on the anatta-runs volume, mounted read-only:
`/runs/k8/mend3/keys/<model>.pt` and `/runs/k8/data/facts3.json`, whose sha256 must equal those K8's card records.
It imports K8's pure module `k8.py` as it is. The helpers it needs from K8's `app.py` (the model loader, K8's
selection of facts, the swap hook, generation and the answer match) are copied unchanged, and the tests compare their
syntax trees with K8's file. The swap, the generation settings, the match and the selection are therefore K8's own. It
changes nothing K8 graded and does not re-grade K8.

## The design

- **Pairs and layers.** K8's five Qwen2.5 base pairs, each at the layers K8 graded it at (its card's best layers).
  There is no new layer choice. This favours the natural fit a little: K8 chose the layers for its own map on
  validation swaps where places dominate.
- **Facts.** K8's own selection (PopQA, facts both models recall, none with its answer inside its subject), less K8's
  validation split, since K8 chose its layers on it. K8's training and test splits are pooled and cut into five folds
  by the sha256 of `k8-kinds:<subject>`. This gives about four times K8's graded swaps, so people and works can be read
  per pair. K8 was graded on 34 to 88 such swaps per pair.
- **Kinds**, fixed before any read, by what the subject is (`config.yaml` kinds):
  - places: capital, capital of, country;
  - works: author, composer, director, producer, screenwriter, genre (genre's subjects include artists);
  - people: occupation, place of birth, father, mother, religion, sport (sport's subjects include teams);
  - other: color.
  The **primary group**, read for the decision, is every kind but places.
- **Swaps.** Within each fold, made by K8's `make_swaps`: one donor per recipient, from the same relation, with a
  distinct answer that does not appear in the recipient's subject. Neither fact of a swap is in the fit it is read
  under, as in K8.
- **Fits**, all closed form like K8's map, from K8's stored keys:
  - *natural*: `k8.fit_map` on the other four folds' facts. This is K8's map, on the natural mix of kinds.
  - *balanced*: the same facts, weighted so that each kind present has the same total weight (`kinds.fit_map_weighted`:
    weighted means, R from the weighted cross-covariance, the weighted scale). With equal weights it is K8's map.
  - *held out*: `k8.fit_map` on every non-validation fact not of the swap's kind, from all folds, read on that kind's
    swaps. A map fit without works carries works only if it generalises across kinds. Holding out works or people
    leaves a fit about the size of the natural one. Holding out places leaves about a third of that, so places held out
    is described only. Since the smoke, the fit also leaves out any fact whose subject is also a subject of the
    held-out kind. A subject under two templates with nothing before the slot (say a city under "country" and under
    "capital of") has one key, so a held-out subject's key could otherwise enter the fit through another kind. The
    smoke's span ranks, two or three under the number of facts, suggested such shared keys. The folds already keep a
    subject's facts together.
- **Reads, on every swap.** Each fit; the self-swap (the recipient's own key for the donor subject: the ceiling); two
  controls from the natural fold fit (a random rotation, and the fit on shuffled rows, with K8's seed); the no-op (the
  recipient's own key written back).
- **The anchor.** K8's graded map read on K8's graded test swaps. It must give K8's rotated hits within max(3, 2% of
  the swaps). That shows the wrapper is K8's instrument.
- **The span**, beside the decision. For each donor key: the share of its energy, about the training mean, that lies
  in the span of the keys its map was fit on. This is computed under the natural fold fit and under the held-out fit.

## The rules (fixed before any read)

- **Validity.** Per pair: the no-op at least 97% on all swaps; the anchor within its tolerance; the facts and keys files
  equal to K8's; each record's own donor, recipient and layers equal to the config's. A miss makes the run invalid: it
  is read as nothing and fixed. A missing pair makes the verdict incomplete, never a silent pass.
- **Readable.** A pair's group is read when its self-swap hits number at least 30.
- **Chance.** Pooled over the pairs, the larger control on the primary group must be at most 5% (K8's near line for
  controls). Otherwise there is no reading, and the numbers are reported net of chance.
- **Each fit's outcome** on the primary group comes from its retention per pair: its hits over the self-swap's on the
  same swaps. The lines are K8's.
  - carries at match: at least 4 of 5 readable pairs at 0.50 or more;
  - carries at near: at least 4 at 0.40 or more;
  - does not carry: at least 4 under 0.40;
  - not read: fewer than 4 pairs readable;
  - split: anything else.
- **The line's reading** (`kinds.line_reading`; what each means is in `config.yaml` decision.meaning):
  - *held out*, if the held-out fit carries: a map fit on other kinds carries people and works it never saw. Step 2's
    design (fit on some kinds, read others) may go ahead, with its own floors and a positive control in every band.
  - *kind in fit*, else if the balanced or the natural fit carries: the map carries people and works when their kind
    is in its fit. Later steps fit with every band's kind in it, and a band with no facts of its own kind in the fit
    cannot be read with this map.
  - *none*, else if every fit does not carry: the map carries places but not people and works in the lab's hands, even
    weighted alike. Step 2 cannot be read with this map. It is put to Eugene, and it is a finding about the instrument.
  - *unsettled*, otherwise (a fit is split or not read, and none carries): put to Eugene with the numbers. No band is
    read through the map until a larger check settles it.

  When a fit carries, later steps use the balanced fit if its outcome is at least the natural fit's level, else the
  natural fit. Amended after the smoke, before the cold read and before any pair was read. The registered rule took
  the first fit that carries in the order held out, balanced, natural. That could read "balanced" while the natural
  fit carried better, and "none" where a fit was split.
- **Beside the reading**, decided by fixed rules but not deciding anything:
  - *balance helps* (balanced against natural) and *the kind in the fit helps* (natural against held out), on the
    primary group. Each holds if the first fit has more hits in at least 4 of 5 pairs, and summed over the pairs its
    extra hits come to at least 10% of the self-swap hits, with the exact McNemar test on the summed counts at
    p < 0.05. The pairs share facts, so that p is optimistic; the count of pairs is the guard.
  - *the span account* (the data fix R only on their span, and people and works lie outside it). Three predictions:
    - s1: the primary group's donors have a lower mean share than places' under the natural fits;
    - s2: the held-out fits lower that share;
    - s3: among primary swaps whose self-swap hits, the natural fit's hits have a higher mean share than its misses.

    It is "supports" if s1 and s3 each hold in 4 pairs, "against" if s1 fails in 4, and "unclear" otherwise.
- **Described only:** works and people apart; places under each fit (does balancing cost places?); places held out;
  every relation; the controls by kind and by relation.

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

## Cost

About $1 to $1.5 on Modal (one call per pair; no layer grid), within a cap of $5 for the whole check, smoke included.
The pairs go in waves sized so the cap holds even if every call ran to its timeout on the dearer GPU.

## Running it

```
PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_kinds/app.py::smoke   # read as nothing
PYTHONPATH=src ~/prj/matlab/.venv/bin/modal run calibration/k8_kinds/app.py::main
```

Results go outside git to `<results_root>/calib/k8-kinds/`. The card goes to `results/cards/k8-kinds.json`, numbers
only.
