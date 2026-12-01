# K8 graded run: Opus cold check of the grade and the run's validity (1 Dec 2026)

- **What was checked:** the graded run of K8 (Modal app id ap-EkdxA4nkj0wqdMJU8yYAI8, 17:19:56 to 17:37:29 UTC on
  1 Dec), on the code and spec of commit 7a270ac; the card `results/cards/k8.json` (then untracked, committed with
  this report); the five pair files, `spend.json` and the earlier files in the results folder (`calib/k8/`); the run's
  console log.
- **Who checked it:** a fresh Opus agent (Agent tool, model opus), read-only, given the code, the registration and
  its amendments (ledger, 1 Dec, 15:21 to 17:19 UTC), the two earlier checks for context, and the output paths. It
  was given no conclusion of the driver's. It ran the five invalidity checks of `README.md` here.
- **What came of it:** the grade stands, the run is valid, no blocker. Its four should-fix items concern the
  write-up, and all are taken in the ledger entries of 1 Dec after this one (the result, and a separate look at why).
  Minor items 1 and 2 (labelling each pair's file by position; checks that pass silently when a record is missing)
  are for the next calibration's code: K8's code is now graded and frozen. Minor item 4 is in the look at why.
- **Cost:** no cloud spend. The agent's usage as reported: 250,075 tokens, 47 tool uses, about 16 minutes. It wrote
  one temporary script outside the repository (its minor item 5).

The report follows, unedited.

---

# K8 graded run: Opus cold check of the grade and the run's validity

Checked: commit 7a270ac (code and spec); the card `results/cards/k8.json` (untracked); the five `pair-*.json` files, `spend.json` and the earlier files in `/Users/eugene/prj/align/results/calib/k8/`; the run log `k8-main.log`. I was given no driver conclusion.

## Verdict

**The grade stands and the run is valid. No blocker.**

- **Outcome: near.** 2 pairs match, 3 are near, 0 fail.
- I recomputed every item from the integer hit counts in the pair files, using exact fractions. The bands and targets were typed from the 16:31 UTC registration text, not read from the code. My result agrees with the card item by item.
- All five invalidity checks are clean.
- The Modal traceback could not have changed, dropped or duplicated any result or charge.
- No pair fails, but "near" sits within about one standard error of both "fail" and "pass" (should-fix 2). The part that is not noise is the retention shortfall.

## Q1: the grade, recomputed

| Pair | n | rotated hits (%) | self-swap hits (%) | larger control | retention | rotated − post | controls / retention / rotated | grade |
|---|---|---|---|---|---|---|---|---|
| 7B→1.5B | 153 | 42 (27.5) | 88 (57.5) | 4 (2.61%) | 0.477 | −11.5 | match / near / match | near |
| 1.5B→7B | 153 | 54 (35.3) | 99 (64.7) | 2 (1.31%) | 0.545 | −7.7 | match / match / match | match |
| 14B→7B | 228 | 56 (24.6) | 128 (56.1) | 2 (0.88%) | 0.4375 | −12.4 | match / near / near | near |
| 7B→14B | 228 | 69 (30.3) | 150 (65.8) | 1 (0.44%) | 0.460 | −14.7 | match / near / near | near |
| 14B→1.5B | 156 | 50 (32.1) | 98 (62.8) | 1 (0.64%) | 0.510 | −5.9 | match / match / match | match |

- **No-op:** 152/153, 153/153, 225/228, 228/228, 155/156. The lowest is 98.7%, above the 97% line.
- **Outcome:** no pair fails and 2 < 4 match, so near.
- **The numbers in the files are sound:** each percentage equals 100·hits/n; the intervals are Wilson; n is the same across all five reads and equals `test_swaps`.
- **The rules did not move:**
  - The targets, bands, decision rule, `noop_min` and `control_seed` in `config.yaml` are byte-identical at a9fc8d8, d45b105, e3c4bf7, f006f85, 513edb7 and 7a270ac.
  - `grade_pair` and `grade_all` (k8.py:406-443) have the same bodies as at a9fc8d8.

## Q2: validity

- **No-op:** passes (above).
- **Facts file:** all five pairs record `facts_sha256` 893a9218…, the same as `fetch3.json`.
- **Keys files:** each model has one sha256 across its pairs (1.5B e433cb5d… in 3 pairs; 7B 6cdc2fe2… in 4; 14B b6f5a585… in 3). The 1.5B hash also equals the one in the 17:04 smoke.
  - The revisions taken from the keys files equal config's.
  - The package versions equal the pins (PINS).
  - Every file records tag `mend3` and design popqa/all.
- **The code that ran is the committed code:**
  - The card's hashes (config 1c4d3ca8…, k8.py de445a47…, app.py a4fc7ef4…) equal the files at 7a270ac and the ledger's registered hashes.
  - The three files were last modified at 17:13:34 and 17:15:00 UTC (modification and change times alike). That is before the commit (17:17:19), the push and the launch, and they have not changed since.
  - The log shows these three files uploaded at launch.
- **Registered before results:** origin/main's reflog records the push of e3035b7, which contains 7a270ac, at 17:19:47 UTC. The run log was created at 17:19:56 UTC, 9 seconds later.
- **One launch, no rerun:**
  - The log has one Modal app id (ap-EkdxA4nkj0wqdMJU8yYAI8) and five "done" lines.
  - There is no "FAILED" line, and no "only the pairs with no saved result run" line (app.py:862-863).
  - Each pair file was written once (creation time equals modification time), at the same second as its `spend.json` entry: 17:22:03, 17:22:40, 17:35:57, 17:37:29 and 17:37:29 UTC.
  - There are no error files. `spend.json` has one entry per pair, and the day file shows `calls: 1` for each pair.
  - The durations fit one launch: pairs 3 and 4 started when pairs 1 and 2 ended.
- **The inputs are as registered:** every count in each pair file (both, pool, kept, train, val, test, the three swap counts) equals `counts3.json` exactly.
- **The smokes saw no graded swap:** all three were 1.5B mapped to itself, read on training-split swaps.
- **Cost:** the graded run cost $2.44. I recomputed it from `anatta.spend`'s rates: L40S $3.278/h, H100 $5.278/h. K8's total is $7.65 of its $25 cap, and the day's is $7.65 of $50.

## Q3: the reading rule for the larger fit

It was applied as written. app.py:908-912 calls `k8.fit_size_named` with config's 8 points and 0.05. My recomputation, pair by pair (points gained; swaps hit only by the larger fit vs only by the graded fit; McNemar p):

| Pair | points | larger only / graded only | p |
|---|---|---|---|
| 7B→1.5B | +3.9 | 16 / 10 | 0.33 |
| 1.5B→7B | +6.5 | 12 / 2 | 0.013 |
| 14B→7B | +3.1 | 9 / 2 | 0.065 |
| 7B→14B | +5.3 | 20 / 8 | 0.036 |
| 14B→1.5B | +3.8 | 9 / 3 | 0.15 |

- The p-values match the files to four decimals.
- No pair reaches 8 points, so the fit's size is named for none. Two pairs pass the McNemar test alone.
- Both reads are on the same swaps: in every pair, the larger fit's hits minus the graded hits equal its "only" count minus the graded "only" count.
- The registered consequence (README, "After the cold read"): the three near pairs' misses are read as the recipe's, at the lab's number of facts.

## Q4: the traceback

It cannot have changed anything.

- **Where it comes from:**
  - `zip(todo, pair.starmap(...))` (app.py:869) stops when `todo` runs out after the fifth result. It never asks the starmap for a sixth item.
  - So the starmap's iterator is dropped unfinished when the loop ends. Closing it reaches an async generator that still has a read pending, which raises "already running". The path is Modal 1.6.2, `AsyncOrSyncIterable.__iter__` → `run_async_gen` (`_utils/async_utils.py` ~855-860 and 926-949).
  - The iterator can only be closed when the loop drops it, which is after the last result was saved and charged.
- **Why it appears early in the log:** stdout was buffered into the log file and stderr (where asyncio writes) was not. The last three "done" lines, the verdict and the total all follow the traceback in order, flushed together when Modal printed "Stopping app".
- **Whatever its timing, the records rule out an effect:**
  - Each pair file's own donor and recipient match its name. A dropped or duplicated output would have shifted the zip's labels.
  - There is one spend entry per pair and one day-file call per pair.
  - `_save` refuses to overwrite.
  - Modal's ordered-output code yields each input once and drops retry duplicates (`parallel_map.py` ~880-897, 917-941).
- The cost of any retry on Modal's side would not show in `spend.json`. Modal's usage page is the authority, and I did not check it.

## Should-fix (for the write-up and ledger; nothing in the run)

1. **Do not re-grade through the larger fit or a subset.**
   - Under the larger fit, rotated and retention would sit in the match bands for 4 of 5 pairs (only 14B→7B's retention, 0.49, would be near). Controls were not read for that fit.
   - Grading on it would be switching readings after seeing results (check 4 in `lab/ledger/checks/README.md`).
   - The registered rule names the fit's size for no pair (card `pairs.*.alt_fit_ungraded.fit_size_named` = false).
2. **Say how close "near" is to its neighbours.**
   - 14B→7B's retention (56/128 = 0.4375) is 5 rotated hits, about 0.8 standard errors, above the 0.40 fail line. One failed pair fails K8.
   - A pass needed 2 more hits in 7B→1.5B plus 7 or 8 more in one 14B pair, about one standard error.
   - What is systematic is the size of the shortfall. All five rotated reads are below the post's. Pooled over the five pairs, rotated is 29.5% against the post's 40.5% (weighted the same way), self-swap 61.3% against 62.1%, retention 0.48 against about 0.65.
3. **The registered meaning of near requires a recorded look at why before any later step uses the map** (config.yaml `decision.meaning.near`; README "What each outcome means"). That needs its own ledger entry.
4. **Put in the ledger what the card lacks:**
   - the app id, the launch time (17:19:56 UTC) and the finish time (17:37:29 UTC);
   - the graded run's cost ($2.44) separately from the card's `spend_usd` ($7.65, which is K8's total);
   - a note that the traceback is a client-side cleanup message.

## Minor

1. app.py:869-878 names each file by its position in `todo`, relying on Modal returning outputs in order. It was fine here (checked), but an assert against `p["donor"]` and `p["recipient"]` would make a mislabel impossible. `zip(..., strict=True)` would also finish the iterator and silence the traceback.
2. The facts and keys checks pass silently if a pair has no `inputs` or `fetch3.json` is missing (app.py:905-907, 925). Neither happened here.
3. k8.py:394 adds a condition, `alt_only > rotated_only`, that config's text does not state. On the same swaps it follows from the 8-point condition, so it is harmless.
4. 14B→7B's chosen donor layer (33) is the top of the grid (`grid.max_frac` 0.7). Worth a line in the look at why.
5. Disclosure: I wrote one temporary script outside the repo, `/private/tmp/claude-501/-Users-eugene-prj-align-anatta/f01659a8-749c-4fd9-8af6-39fbe232bc90/scratchpad/recompute.py`, to recompute the grade. Nothing in the repo or the results folder was touched.

## Q5: what the ungraded reads can and cannot say

**What the outcome is made of.**
- Controls match everywhere (0.4-2.6%; the post's 0.6-2.2%), so this near is not the control noise the registration warned of.
- Self-swap reproduces the post's: four pairs within 1 point, and 7B→1.5B 5.5 points below. So the facts, hook and scoring give the post's ceiling, and the gap sits in the map.
- Retention is 0.44-0.55 against the post's 0.60-0.69 for these same pairs. Three pairs are near on retention, two of them also on rotated.
- That ceiling result argues against "different facts", one of the three reasons registered in advance, as a ceiling effect. See relations below for another way the facts may matter.

**Fit size** (the half fit and the larger fit).
- The half fit loses 5.2 to 11.8 points (mean 9.0).
- The larger fit, with 2.0 to 2.15 times the facts (CounterFact's added), gains 3.1 to 6.5 (mean 4.5), positive in all five pairs.
- The order half < full < larger holds in every pair.
- The larger fit's scale is within 3% of the graded fit's, so its gain comes through the rotation, not the scale.
- Can say: within the measured range, more training facts raise the rotated read; by the registered rule, size is not named for any pair.
- Cannot say: that the post's roughly 5,000 facts would close the gap.
  - That would be extrapolation.
  - The larger fit changes the source and templates along with the number.
  - The half and larger fits are read at the layers chosen for the full fit, which favours the full fit.
  - The half is one seeded draw.
- A candidate mechanism (my conjecture, not in the records): with 498-765 facts in 1,536-5,120 dimensions, the data fix R only on a subspace of rank at most n−1. The rest of R is an arbitrary orthogonal completion (k8.py:266-267).
  - Participation ratios at the chosen layers (about 59-200, `extract3-*.json`) suggest the dominant variance is covered, so how much this matters is unknown.
  - It is testable offline from the stored keys: the energy of test keys outside the training span.
- To become a claim: a registered curve on one source at several sizes, with layers re-chosen per size on held-out validation, and a threshold set in advance.

**By relation.**
- Capital and country are 58-72% of the graded swaps and give 78-91% of the rotated hits.
- Retention is 0.51-0.70 within them (near the post's Qwen pairs) and 0.18-0.39 elsewhere. Summed over the five pairs: author 6.5% rotated against 62.9% self-swap; screenwriter 2.8% against 72.2%; genre 22% against 78%.
- The pattern holds in all five pairs, but outside the two big relations each pair has only 2-19 swaps per relation, and the pairs share facts.
- The mix follows recall: capital and country are 40-65% of each model's recalled PopQA facts.
- Can say: the graded retention mixes two regimes. The map carries geographic subjects at about the post's retention and carries little for people and works.
- Cannot say why. The candidates are an imbalanced training mix, geometry that differs by relation, or a higher chance rate for country answers (controls by relation were not recorded). Nor can it say whether the post's facts differ in mix, since they are unpublished.
- To become a claim: relation-balanced or relation-held-out fits, registered, with retention outside geography as the outcome and controls read by relation.

**The other length rule** (short subjects, ungraded, 77-121 swaps).
- Rotated 36.7-57.1%, self-swap 73-89%, retention 0.47-0.69; 4 of 5 pairs are under the post's lowest retention (0.60).
- Subject length raises both reads but does not explain the retention gap. Its relation mix was not recorded.

**By source.** The graded swaps are PopQA's alone by design, so this read repeats the graded one. The other source enters only through the larger fit, above.

**Layers.**
- The validation surface is flat: 3 to 32 cells lie within one standard error of the best (77-123 validation swaps over 121-198 cells).
- At the chosen cells, the test read fell below validation by 8.8 points on average (from +1.7 to −17.7; the two 14B↔7B pairs by 15 to 18). At the mutual-k-NN cells, which were not chosen on accuracy, the change averaged +1.8 with mixed signs. That pattern is what selection on noise produces.
- Recipient layers sit at 31-46% of depth, donor layers at 32-69% (the post: 22-38%).
- Can say: the layer choice is noisy. The test reads are unbiased for the cells chosen.
- Cannot say whether a better cell existed. Only the chosen and k-NN cells were read on test.
- To become a claim: registered test reads (ungraded) across the top validation cells, or a choice made on a larger validation set.

**Mutual k-NN** picks layers at 65-68% of depth and reads 20.6-30.1%. The post reports layers in the first 5% of depth and a median 4.5%. The lab's side-read does not reproduce that claim (it agrees only that k-NN picks worse than validation). Ungraded; cause unknown.

**Scale.**
- 0.45 to 1.49. It is exactly reciprocal between 7B→1.5B and 1.5B→7B, which chose the same layer pair (7B layer 11 with 1.5B layer 9).
- R is within 0.001 of semi-orthogonal, so the fit is numerically sound.
- The scale says nothing about the miss.

**What near licenses** (config.yaml `decision.meaning.near`).
- It licenses using the map in later steps, but only:
  - after a recorded look at why;
  - carrying the offsets: rotated 5.9-14.7 points under the post per pair, retention 0.44-0.55, controls at most 2.6%.
- Those offsets hold only for this scope: the graded layers, PopQA facts, and base Qwen2.5 within one family.

**What it does not license.**
- Saying the lab reproduced Plato's Key. "The recipe works in the lab's hands" is the wording for pass.
- Naming the fit's size as the cause.
- Adopting the larger fit, short subjects or the geographic subset as the instrument. Each is a new instrument and would need its own registration and calibration.
- Carrying the offsets to step 0b (another family), step 1 (chat models) or other kinds of token, such as the months gate, without their own floors.
- Reading a later null as absence of shared structure. Here the map carries about half of what a self-swap carries overall, and a fifth to two-fifths outside geography. Any later step needs its own positive control at the strength it relies on.

## Checked and not checked

**Checked:**
- the grade from integer counts; the percentages and Wilson intervals;
- the bands, targets and grading functions unchanged across all six K8 commits;
- the no-op, facts, keys, revision and version checks;
- the code hashes, file times, push time and log creation time;
- one launch, through the log, file creation times, `spend.json` and the day file;
- the counts against `counts3.json`;
- the floors against `decide3.json`;
- the smokes' scope;
- the reading rule and McNemar test;
- the installed Modal client's source;
- the charges against the rate table;
- the free tests: 46 passed (the K8 tests, and the card scrub test, which read the untracked `k8.json`).

**Not checked:**
- the post's target numbers (no network);
- Modal's dashboard (billing, retries, preemption) and the files on the volume;
- the identities of the swaps (only counts are recorded; the code, facts and keys are identical and the draw is seeded);
- a fresh review of the extract and floor code (covered by the two earlier reads);
- controls by relation (not recorded).
