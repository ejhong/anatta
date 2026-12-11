# K8-both's grade: a fresh Opus cold check (11 Dec 2026)

- **Checked:** commit 67f66ab (the result entry of 02:37 UTC, the card `results/cards/k8-both.json`), with the run
  records under results_root `calib/k8-both/` and K8-kinds' and K8-more's records for cross-checks.
- **Reader:** a fresh Opus agent (Agent tool, model opus), read-only; launched at about 02:40 UTC on 11 Dec, done at
  about 02:49 UTC (549 s, 46 tool calls). No Modal, network or paid calls; nothing under `vendor/` imported.
- **Given:** the check's code, config and README; the registration, amendment, floors and result entries (the
  result entry named as the driver's write-up, to be read last and checked against the records); the git history;
  the run records' paths; the offline tests. Not given: the driver's reading or the numbers the driver expected. The
  brief asked it to derive the reading from the raw rows on its own, check validity, the instruments and the timing,
  run the five checks of `lab/ledger/checks/README.md`, judge the card writer's change after the read, and say what
  the reading does and does not support.
- **Fixes after it** (ledger entry of 11 Dec after this file; the commit that adds this file): the card writer adds a
  note naming the app.py that ran every stage, and its comment's time is corrected; the card was written again from
  the same records; corrections appended to the ledger for the mask check's wording (01:52 UTC entry) and the floor
  smoke's place in the order (01:45 UTC entry); the public wording follows should-fix points 1 and 2.

The report follows, its substance unedited.

---

## Cold check of the K8-both grade (commit 67f66ab)

**Verdict: the grade stands.** The status is "read" and the reading is **unpaired**. Both follow from the raw pair rows under the registered rule. I found no blocker. The should-fix items below are about how the result is worded in public and about provenance, and none of them changes the grade.

**How I checked.** I wrote no files. I made no Modal, network or paid calls, never touched `vendor/`, and printed no items, names or keys.
- I wrote my own `python3 -I` script that rebuilds the outcome rule from the rows.
- I compared the rows with K8-kinds' and K8-more's records swap by swap.
- I compared hashes across config, git, the run records and the MANIFEST.
- I checked times: file times against the reflog's push times.
- The tests pass: `pytest calibration/k8_both tests/test_cards_scrub.py` gave 69 passed.

### 1. Independent derivation
My script gives all 24 outcomes on the card (2 swaps × 4 groups × 3 maps), identical to `results/cards/k8-both.json`. On the primary group (people and works pooled, 69–72% works):

| Map | Single swap: retention per pair | Single: outcome | Fuller swap: retention per pair | Fuller: outcome |
|---|---|---|---|---|
| iKey | 0.586, 0.530, 0.588, 0.729, 0.466 | carries at match | 0.444, 0.448, 0.481, 0.719, 0.467 | carries at near |
| bigger fit | 0.414, 0.434, 0.360, 0.431, 0.329 | split (K8-more's own read, to the hit) | 0.487, 0.427, 0.470, 0.649, 0.426 | carries at near |
| held-out fit | 0.045 to 0.164 | does not carry | 0.111 to 0.169 | does not carry |

- Each map's own control, pooled over the pairs: 1.56 to 2.09% (line 5%).
- Positive controls on places: both maps carry at match under both swaps.
- `line_reading` (k8both.py:248) gives "unpaired" because iKey carries under a swap. That branch is unchanged since the first registration (`git show 4a8bc9d:…k8both.py`).
- The comparisons match my own McNemar counts:
  - fuller against single: bigger fit 332/64, iKey 257/124, held-out 109/22;
  - iKey against the bigger fit: single 213/46, fuller 156/124 (p 0.064).

### 2. Validity
- **Pairs and swaps.** Pairs, la/lb and GPU types (four on L40S, 14B→1.5B on H100) are as registered. The swap lists have K8-kinds' sha256, and every row's (r, d, fold, kind, relation) equals K8-kinds' and K8-more's rows. Counts are 642/642/982/982/661.
- **Anchors.** natural, held_out, self_swap and more equal K8-kinds' and K8-more's hits exactly, and agree on 100% of swaps. random_held is also 100%. random_more differs on one swap in two pairs (641/642, 981/982), which also shows the reads were measured again, not copied.
- **No-ops.** 0.989 to 0.998 under both swaps.
- **Fuller bands and strides.**
  - The rule, recomputed from the floor records, gives 1.5B [0.05, 0.9]/4, 7B [0.0, 0.85]/2, 14B [0.1, 0.85]/4.
  - Each pair's layers and donor layers equal `stride_layers(band_layers(...))` and `donor_layer`.
  - The floor lines hold: no-op agreement 0.988/0.995/0.983, random 2.5/0.6/0.5%, mask check 100% identical (its control 0.4 to 0.8%), loop against K8's generation 256/256.
- **Keys, names and iKey files.** The keys pass the amended line: 7B max share 0.0003, 14B 0.0005, none under the floor. The keys_all, names and iKey sha256s in every pair record equal their stage records. The vendor and base files match the config locally and in every record's shipped list. All 33 run records match the committed MANIFEST.
- **Timing (UTC).**
  - Amendment pushed 01:46:30; first main record (keys 7B) 01:47:34. The keys records shipped the amended config (50753721) and k8both.py (6eaa0d6f).
  - Choice committed 01:53:04 and pushed 01:53:06; the names calls started about 01:53:25 by their own durations.
  - iKey maps from about 01:57; pairs from about 02:21; first card 02:30:40.
- **Nothing run again or dropped.** spend.json has exactly one charge per main stage and no failed main call. The only error files are smokes from before registration. run_again is {}. The smoke pair and smoke iKey were qwen1.5b into itself only.

### 3. Instruments
- **iKey never saw pairs.** `k_ikey` (app.py:866–882) and `_ikey_fit` (807–854) use only each model's own name states. No fact keys or labels enter.
- **Subjects kept out of the names.** Every subject of facts3 is passed as iKey's lower-case exclusion, then `keep_names` drops by `k8more.norm` (app.py:723–727; k8both.py:178–187): 323/315/356 dropped, 100,000 kept, n_fit 80,000. I could not verify that nothing overlaps, because the names files are on the volume. Near-variants could survive, but a single rotation fit on 80,000 states, which never sees answers, cannot plausibly learn a few hundred subjects.
- **Layers.** The iKey maps were fit at K8's la/lb (iKey's own search; scores 0.32–0.37) and at exactly the band layer pairs the pairs read (scores 0.31–0.42, no round stopped on an error).
- **Retention.** Every map is divided by the self-swap on the same swaps under the same swap (app.py:1019–1021, 1038–1046), and the maps, controls and self-swap are all written with the mask on.
- **Controls.** Each map's control is `k8.random_map` of that map: its own means and scale.
- **Positive controls** are as registered: places, more and iKey, both swaps.

### 4. The five checks
1. **Copied, not measured:** no. Every number comes from this run's rows, and random_more's small differences show the reads were measured again.
2. **Substituted instrument:** no. The single swap is K8's copied code (anchors exact). The fuller loop is validated by the equivalence and mask checks. iKey is vendored unchanged. Its departures from iKey and from Imprint are disclosed.
3. **Altered operand:** no. The swaps, sizes, names, n_fit, bands and strides are the registered ones.
4. **Outcome chosen after seeing values:** no. The rule was fixed before any data, the choice was committed before names, each stage launched once, and the only change after the read is a key name.
5. **Wrong statistic:** no. It is `kinds.outcome` unchanged, with chance pooled as in K8-kinds, and my own version of the rule reproduces it.

### 5. The app.py change after the read
Comparing the two cards field by field gives exactly three differences:
- `method.validity.inputs` is renamed to `inputs_note`, with identical content;
- the card's `code_sha256["app.py"]` changes from 82aeae13 to 80bd4ae;
- nothing else, including spend.

The change touches only the card writer (app.py:1601–1613). It does not change the reading.

### Should-fix (wording and provenance)
1. **"At match" is fragile; "carries" is robust.**
   - The fourth pair at 0.50 is 1.5B→7B at 44/83 = 0.530 (bootstrap 0.41–0.64). Three fewer hits make the outcome "at near".
   - Without the one people relation with high chance (its random control about 6% against 1.7% pooled), iKey under the single swap reads 0.51, 0.43, 0.57, 0.72, 0.45: 3 of 5 at 0.50, so "near".
   - All five pairs are at or above 0.40 under the single swap. Public text should say "carries" and show the per-pair numbers.
2. **The result is about works, with people pooled in; people alone are not graded.**
   - Single swap: people are readable in only 2 pairs.
   - Fuller swap: every map's people cell is chance limited (5.4 to 6.9%).
   - Works alone: iKey at near under the single swap, split under the fuller.
   - Public text should not say iKey "carries people".
3. **The committed card names code that did not run the reads.**
   - Its app.py hash (80bd4ae) is the card writer from after the read.
   - The pair records do not record app.py at all; their shipped list leaves it out.
   - NOTES.md:12214 ("The card's sha256 equal these", app.py 82aeae13) is true only of the first card.
   - Fix: add a note or field to the card naming 82aeae13 as the app.py that ran every stage.

### Minor
- The time "~02:40 UTC" in the app.py:1604 comment cannot be right: the second card was saved at 02:34:52.
- NOTES.md:12207, "identical on 254, 255 and 256 of 256": what the records say is that 254, 255 and 256 swaps hid a token, and all of them were identical.
- The smoke on the amended code (01:44:29) ran about 2 minutes before the amendment commit, while the README order puts it after. It was read as nothing, so this does not matter.

### What the reading supports, and its limits
**It supports this:** within Qwen2.5 base models, on K8's PopQA facts and swaps, a map found from model-written names, with no paired facts, carries non-place facts (mostly works) at 0.47 to 0.73 of the self-swap under the single swap. That is well above its own chance (about 1.7%) and above the paired bigger fit (213 to 46 discordant swaps, ahead in 5 of 5 pairs). The fuller swap lifts the paired bigger fit to "near" as well, so part of K8-more's shortfall belonged to the single swap. A paired fit that leaves the kind out still carries nothing under either swap: K8-kinds' negative holds.

**It does not support:**
- **Unpaired beats paired.** Under the fuller swap iKey and the paired fit are level (156 to 124, about 3%). iKey's lead under the single swap shows up where the paired fit had few works rows (35 to 71 of 1,272 to 1,661 rows in its pool), so coverage, not the absence of pairs, may explain it. A paired fit with as many works rows was not tried.
- **That a map carries a kind it never saw.** iKey's names are titles of every kind, works and people among them, read after the test's own template openings. Its map was fit in the test's context, with the read kinds present (not their subjects).
- **Step 2.** Whether any map carries a reading of "the self" is untested. "Can be tested without paired data" is a statement about what is feasible, not evidence that it works.
- **Generality.**
  - One family with a shared tokenizer; K8's filtered relations; K8's layers and the floors' bands.
  - One names draw and one iKey search per layer pair.
  - The five pairs are not independent: 7B↔1.5B share every swap, as do 14B↔7B, and all of them share models.
- **Absolute rates are modest:** iKey moves the donor's answer on 20 to 48% of the primary swaps under the single swap. Retention is a share of the self-swap's own ceiling.
