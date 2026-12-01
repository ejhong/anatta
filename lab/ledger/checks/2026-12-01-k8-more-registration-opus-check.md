# K8-more registration: Opus cold read (1 Dec 2026)

- **Checked:** commit c59e039 (the registration, b1923dc, and its amendment after the smoke), before any pair ran.
- **Reader:** one fresh agent (Agent tool, model opus), read-only, no Modal or network calls. It ran about 20 minutes,
  between the ledger entries of 23:10 and about 23:50 UTC.
- **Given:** `calibration/k8_more/` (README, config, k8more.py, app.py, tests), K8's and K8-kinds' folders and K8-kinds'
  card, the last ledger entries, and the paths of the count, smoke and pair records outside git (numbers only). It was
  given the questions to cover and the five invalidity checks of `lab/ledger/checks/README.md`, not the driver's
  expectations. It was told never to print fact text, keys or model output, and to compute nothing from the smoke but
  its structure and no-op.
- **Fixes:** the commit of the ledger entry "K8-more amended after the Opus cold read", which grades each point.
- The report below is the agent's, unedited. Claude (Opus 5.5) filed it.

---

## Cold read of K8-more (commit c59e039)

**Verdict: no blocker.**
- I found no way for a read to be in sample under the bigger fit.
- The swaps are K8-kinds' own. I recomputed their sha256 from K8-kinds' pair files.
- The anchor numbers are right, and the anchor will catch a fault in the shared path.
- The rules reuse K8-kinds' tested functions. The cap holds even if every call times out.

There are two should-fix items, both about what the readings mean and both cheap. A not_mended result would close a research line and go on the site, so I would settle both before paying for the run. Neither changes a rule.

I wrote no files and made no Modal or network calls. I printed no fact text. From the smoke I read only its structure and its no-op.

### Should-fix

**1. The meanings claim more than the deciding group can show** (config.yaml:117-126; README.md:92-99, 67-68).
- **The deciding group is mostly works.** The primary group is people and works pooled. In K8-kinds' card, works hold 67-77% of its self-swap hits: 53/70, 57/83, 187/250, 206/269 and 49/73.
- **The bigger fit adds few works facts.** Per fold it adds 35 to 71 works facts, 1.29 to 1.41 times the natural fit's works facts. It multiplies people's facts by 5.5 to 8.9.
- **What the 0.40 line needs, from K8-kinds' natural hits:**
  - In the three pairs with 1.5B, +8 to +11 hits each.
  - In 14B→7B and 7B→14B, +40 and +45.
  - People have only 63 self-swap hits in each of the 14B-7B pairs, with 21-22 natural. Even if the map then carried every people swap the self-swap carries, people would supply only about +41 or +42.
  - So mended needs works retention in at least one 14B-7B pair to rise from 0.20 to about 0.30 or more. That fit still has fewer facts (2,425 to 2,468) than the 3,584 width.
- **What not_mended can carry, and what it cannot:**
  - It can say that the stored data does not bring this pooled, mostly-works group to 0.40 at K8's layers.
  - It cannot say "does not carry people and works" as if people had been tested with an 8x dose. People are readable in two pairs only, and those two share every swap.
  - The clause "step 1's twin and step 2 cannot be read with this instrument" is inherited from K8-kinds' held-out result. This design does not show it.
- **Fix, in text only, before any read:**
  - Word both meanings as "the pooled group (about three quarters works by self-swap hits)".
  - Attribute the step 1 and step 2 clause to K8-kinds.
  - Add "a fit with many more works facts" to "Not tried".

**2. Fix now how the likely combinations will be read** (README.md:100-102; config.yaml:139-140; k8more.py:34, 318).
- **not_mended, with and without more_helps.** The comparison sits beside the reading, with no wording set for:
  - a gain short of the line (more_helps holds): more data helps, but the stored data is too little or of the wrong kinds;
  - no gain at all.
  These are different public findings, and given the arithmetic above both are live.
- **A split along the facts-versus-width line.** The three 1.5B pairs could carry while the two 14B-7B pairs do not. This is a natural pattern if the span account holds: the 1.5B pairs need few hits, and their fits outnumber the width. By rule it reads unsettled. Say now what it would point to (a fit with more facts than the wider models' width, which needs new keys), so the interpretation is not chosen after the numbers.

### Minor

- **Numbers in the registered text.** README.md:67 and config.yaml:124 and 155 say people's facts grow "6 to 8 times (from 45 to 101 per fold)". The count file gives 5.47 to 8.91 times, from 45 to 108 per fold (14B↔7B fold 3 has 108). Works grow 1.29 to 1.41 times.
- **The means-and-scale rationale cites the wrong evidence** (README.md:120-122).
  - Centring a held-out fit says nothing about whether shifting the frame of a fit that already holds the kind does harm.
  - Better evidence: K8's own pooled fit (CounterFact plus PopQA training facts). Its scale was within 3% of the PopQA fit's (0.7715 vs 0.7744 … 1.5369 vs 1.4936). It gained hits in all five pairs: 42→48, 54→64, 56→63, 69→81, 50→56.
  - Consider a described paired comparison of natural against more on places, so any cost of the frame shows.
- **The deciding fit's chance has one control.** CONTROL_OF gives "more" only the random rotation (k8more.py:32). K8's protocol, and K8-kinds' natural fit, used the larger of random and shuffled (kinds.py:39). This follows K8-kinds' treatment of its new fits, and the 5% line has room (K8-kinds' primary controls ran 1.7-2.9% per pair), so it is not material. Say so in the README.
- **"Fixed everywhere"** (k8more.py:166-184, 300-302; README.md:68-70).
  - **Near the rounding floor:** 1e-6 sits close to float32's floor. In a synthetic check of my own on the CPU, a centred 520-row fit (3,584 to 1,536) counted 520 at 1e-6, one over its true rank. That is harmless here.
  - **Anisotropy:** the cutoff can also undercount a fit that is numerically full rank but strongly anisotropic. The smoke's 1e-4 count already put about 92 directions below 1e-4.
  - **Numerical is not statistical:** a numerically fixed R is not a well-estimated one. With facts only 1.16-1.26 times the 1,536 width, the weakest directions are estimated mostly from noise. So "can fix the rotation everywhere" and p2's premise overstate what crossing the width buys.
  - **Duplicate keys:** keys repeat (a subject under several templates with nothing before the slot), so distinct rows number fewer than facts.
  - **Suggestion:** judge it against the natural fit's own min_ratio in the same pair, whose smallest singular values are pure rounding noise, and say "numerically fixed".
- **p1 is effectively one comparison** (k8more.py:187-201). It is asked only in the two 14B-7B pairs, which share every swap. It compares raw gains, and people's control ran 6.1% and 7.8% in those pairs in K8-kinds. Show people's random_more beside it.
- **CounterFact facts with the answer inside the subject enter the bigger fit.** The pool is not filtered by `_kept` (k8more.py:70-71). K8's mend 2 left such facts out of every fit, and K8's own pooled fit applied `_kept` (k8_platos_key/app.py:585). This is harmless for a fit, but README.md:37-41 states it for PopQA only.
- **Wording:**
  - README.md:124: the two 14B-7B pairs also share every swap (same sha cbcd…).
  - README.md:33-34: the swaps also leave out facts with the answer inside the subject.
- **cf_kinds** (config.yaml:57-66) files P495, "country of origin", under other. Each model recalls 209 to 318 of these facts, and many of their subjects are films and shows. So works' 1.3x is a floor. This is descriptive only.
- **The rerun guard has a gap** (app.py:598-608).
  - A rerun whose call raises writes an error file but no rerun file, so `rerun` can be called a third time.
  - "At most once" holds only when the rerun returns a record. Frozen K8-kinds has the same gap (app.py:543-553).
  - Refuse when an error file exists after the first attempt, or write a marker.
- **Validity could check more.**
  - It trusts the record's own `swaps_sha256` (k8more.py:234). Recomputing it from the rows' (r, d, fold) costs nothing.
  - Swap-by-swap agreement with K8-kinds is only described (app.py:618-632). On the same GPU type the expectation is exact, so agreement of at least 99% on natural and self-swap could be a validity condition.
  - Add `random` (same seed, same natural frame) to that agreement.
- **The shipped files are not checked at run time.** k8.py, kinds.py and both configs go into the image (app.py:93-99), but their sha256 are not checked then. The card hashes only k8more.py and app.py (app.py:652); only the offline tests check the rest. Record them at launch.
- **The amended code has not run in a container.** The amended `cross_rank` has run only offline; the smoke ran on b1923dc. After any amendment from this read, run a last smoke on the exact code (about $0.16), as K8-kinds did.
- **norm misses Unicode normal forms** (k8more.py:39-41). It folds case and spacing only. I believe Qwen2's tokenizer applies NFC, so an NFC/NFD twin of a subject would give an identical key and escape the exclusion. This is unlikely with Wikidata labels. Adding NFKC to norm would be a cheap, conservative change, with a recount.

### Checked and found sound

- **Commit state.**
  - The files match the amendment entry's sha256: config 7774483d…, k8more.py 313bb675…, app.py 3fe7280e….
  - The frozen bases (K8's config, k8.py and app.py; K8-kinds' config, kinds.py, app.py and card) equal config `base`.
  - Nothing under calibration/ is uncommitted, and c59e039 is on origin/main (local ref).
- **Order of events.** Count at 23:00:49Z, registration commit 23:08:02, smoke 23:08:42Z on b1923dc, amendment 23:10:33. The amendment's diff touches only the described rank measure. The smoke shows no-op 1.0, six reads a swap, and span shares written.
- **Tests.** 62 pass (K8-more 15, K8-kinds 19, K8 28). The swap-list test against K8-kinds' pair files ran; it was not skipped.
- **Copied helpers.** Their syntax trees equal K8's app.py: 18 functions and 4 values, covering every helper the container uses.
- **Keys.** K8's extract stores keys only for recalled facts (k8_platos_key/app.py:437-447), so "both" means "both models recall".
- **Swaps.** They are rebuilt by kinds.build_sets with K8-kinds' folds, salt and seed 800, on K8's selection. My recomputed sha256 equals the config's and the count's for all five pairs, with lengths 642, 642, 982, 982 and 661. The pair call stops before any read on a mismatch.
- **Anchor numbers.**
  - Natural hits 166, 237, 300, 346, 147 and self-swap hits 345, 374, 614, 645, 328 equal K8-kinds' pair files.
  - The GPU types match K8-kinds' records: four L40S, and an H100 for 14B→1.5B.
  - The tolerance is 6, 6, 9, 9, 6. The anchor catches faults in the shared path (selection, keys, layers, hook, generation). A fault confined to the bigger fit's id list rests on build_more and more_faults instead.
- **Out of sample.**
  - Both facts of every swap are fold-f facts outside K8's validation split, so the exclusion by normalised subject covers both.
  - The natural part has no subjects that match only up to case or spacing (count: 0).
  - The bigger fit's validation-split facts and answer-in-subject facts do not touch any read.
  - No identical key can enter, short of the NFC edge case above.
  - more_faults finds every leak the tests plant.
- **Rules.**
  - The outcome comes from kinds.outcome.
  - The reading maps match and near to mended, "does not carry" to not_mended, and everything else to unsettled.
  - Chance is read per fit in its own frame.
  - When a run is invalid or incomplete, only status, why, missing, validity and meaning are returned, and the card prints only status, why, missing and meaning.
  - The described parts do not feed the reading.
  - The primary group is readable in all five pairs by construction, since the self-swap is anchored at 70 to 269 hits, so "not read" cannot occur.
- **Cost.**
  - Worst cases are $0.90 per L40S call and $1.45 per H100 call (990 s at $3.278 and $5.278 an hour).
  - With $2.80 left of the $3 cap, the first wave is three L40S pairs ($2.70). If all three timed out, the check would stop at $2.90.
  - Expected about $1 for the five pairs; $0.20 is spent so far.
  - Results are never overwritten, error files carry a time stamp, and the volumes are mounted read-only.
- **Card and README.** The card would pass the scrub (the question goes in as description; no rows or ids). The README's count tables match the count file: fit sizes, the pool by kind and source, 1 to 10 dropped per fold, and 3.04 to 3.76 times the facts.

### Suspected, not confirmed

- **Near-duplicate subjects.** Subjects that differ by punctuation, articles or diacritics are not excluded. In the 14B-7B fits, which still have fewer facts than dimensions, such a twin would pull the donor's key toward its self-swap key. Exact twins were 1 to 10 per fold, so I expect at most a few hits.
- **Whether "fixed everywhere" will read true in any 1.5B pair.** It depends on the anisotropy of the real keys and on how many keys are duplicates.
- **Whether the bigger fit's frame costs places or works.** K8's pooled fit suggests not, but it was read only on K8's mostly-places test swaps.
- **How many P495 subjects are works.**

### Design and power, in short

The test can see a yes, but narrowly. Mended needs a large works gain in at least one 14B-7B pair. The span account does not predict that with only 71 added works facts and a fit that still has fewer facts than dimensions. So the likeliest outcomes are not_mended, or a split falling along the facts-versus-width line. Should-fix items 1 and 2 are about saying now what each of those means.

### The five invalidity checks, before the run

1. **Copied, not measured.** None found. The anchor values are reference numbers, tested against K8-kinds' card. Outcomes are computed only from this run's rows.
2. **A substituted instrument.** None found. K8's helpers, models, layers and GPU types are kept, as are K8-kinds' swaps and rules. Two notes:
   - the deciding fit's chance uses one control where K8 used two (minor);
   - this check's anchor (all swaps, 1%) is new and registered.
3. **An altered operand.** None found. The swaps are fixed by sha256 and the bigger fit's sets are fixed in code. Its fact count overstates its distinct keys (described only).
4. **The outcome chosen after seeing values.** None found. The only amendment was structural, and no hit was read. The open risk is framing the public finding after the numbers, which should-fix item 2 closes.
5. **The wrong statistic.** None found. The statistics are K8-kinds' outcome rule and its summed exact McNemar test.
