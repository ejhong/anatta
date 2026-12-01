# K8 amendment: second look by the same Opus agent (1 Dec 2026)

- **What was read:** commits 513edb7 (the amended code, README and tests, with the first cold read filed) and 6e9e0f9
  (the ledger's amendment entry), both pushed; the K8 results folder (outside git): counts, decide, fit-timing and
  smoke files before and after the amendment, and the spend record.
- **Who read it:** the same fresh Opus agent that did the first cold read
  (`2026-12-01-k8-registration-opus-check.md`), resumed with its context. It was read-only: no Modal or network call,
  nothing written. This was not a cold read: the driver's message listed what had been changed and asked four
  questions (were the three items fixed without a new fault; are the unchanged counts and the un-rerun floors sound;
  is the alt fit or the inputs check wrong; is the spend check sound).
- **What came of it:** the verdict was go. Its should-fix and its minor items 2 and 3 were taken before the graded run
  (commit 7a270ac; README, "After the cold read"; ledger entry of 17:19 UTC on 1 Dec). Minor item 1 (L40S timing)
  was left as stated: a timeout now costs one pair, not the run. Minor item 4 was taken as a wording fix.
- **Cost:** no cloud spend. The agent's usage as reported at this hand-back: 320,672 tokens, 20 tool uses, about 7
  minutes.

The report follows, unedited.

---

**K8 amendment, second cold read (513edb7 code and README, 6e9e0f9 ledger). Read-only: nothing written, no Modal or network call. The free tests pass (26 passed: the earlier 23 plus 3 new).**

## Verdict: go

- All three should-fix items are fixed as described.
- I found no new fault that would spoil or crash `main`, `pair` or `_card`.
- Nothing graded changed except the swap rule. The bands, the design, the grade code and the five graded reads are untouched.
- The current files' sha256 match the ledger: config f90ab29a…, k8.py 57549efa…, app.py 77a96ed0….
- NOTES.md gained 10 lines and lost none, so the ledger stayed append-only.
- The filed report carries my text.

## Q1. Are the three items fixed, with no new crash path?

**Item 1, a failed pair: fixed.**
- `main()` now calls `pair.starmap(..., return_exceptions=True)` (app.py:846).
- In the installed Modal client (1.6.2), a failed input is returned as an exception object, in input order (`parallel_map.py:543-549`). That includes a timeout, which is raised as `FunctionTimeoutError` (`_utils/function_utils.py:533-534`). So the `isinstance` test plus the zip over `todo` is correct.
- Each pair is saved and charged as it arrives. A failed call is charged $3.65: its full timeout plus start-up, on an H100 (app.py:848).
- The fit timing measured 2.07 to 2.43 s per 3584×5120 fit on an H100, so a 14B pair spends about 7 to 8 minutes on its 198 fits. Its orthogonality error was 7.9e-4 to 9.0e-4.

**Item 2, the swap rule: fixed.**
- `distinct_answers` now applies `matches_any` in both directions, so identical forms and word-boundary prefixes are both refused (k8.py:166).
- `make_swaps` also refuses a donor whose answer appears in the recipient's subject (k8.py:220-221).
- The new tests cover the prefix, the hyphen, the apostrophe, the alias and the subject cases.

**Item 3, reading a miss: addressed.**
- An ungraded alt fit sits beside the grade (app.py:584-590).

**No new crash path.**
- The amended smoke (after 6e9e0f9) ran the new code end to end. It recorded `inputs` with the facts sha256 equal to fetch3's (893a92…), plus `alt_fit`, `orth_error` and `test_by_relation`.
- I ran `_card`'s new lookups and `grade_pair` in memory against that smoke file. Every key resolves, and the inputs check passes.
- Extra cost per 14B pair: one more SVD, a few batches, and hashing about 756 MB of keys. All negligible.

## Q2. Unchanged counts and design; floors not rerun

**The unchanged swap counts are plausible.**
- `make_swaps` drops a recipient only when it has no donor left. In relations with dozens to hundreds of answer ids, the stricter rule removes options but almost never all of them.
- counts3 was really rerun on the new code: 34.7 s against 19.8 s, at 16:55, after the edits at 16:53-16:54.
- All 20 design-by-pair entries are identical, and decide3 is identical field by field.

**Neither the design choice nor the un-rerun floors is a problem.**
- The rule's swap input was recomputed under the new rule.
- Only the ceiling input is from the old rule. The ceilings clear the need by 13.9 to 16.6 points (52.6 vs 37.0; 56.3 vs 42.5; 61.8 vs 45.2). Refusals plus re-drawn donors could move them a few points at most.
- The floors' no-op and carry-nothing reads test the hook and do not depend on the swap rule. Under the old rule, their carry-nothing rate (1.6% or less) slightly overstates the chance rate the graded controls will face, which is the conservative direction.
- The fit-timing maps (14B↔7B, at 16:56) read no swap and no scale, only time and orthogonality error. So no quality signal was seen before the amendment.

## Q3. The alt fit and the inputs check

**The alt fit is right as built.**
- Its training set is the facts both models recall, from both sources, less those with the answer inside the subject, training split only, capped at 4,000. That gives 1,056 to 1,544 facts, exactly `_select(pooled/all)["train"]`.
- It reuses the PopQA fit's validation-chosen layers and is read on the same graded swaps.
- It cannot leak into the test split: the split is by the subject string for both sources.
- Reading caveats are in minor item 3.

**The inputs check is right for the facts file.** A mismatch makes the run invalid (app.py:879, 893-895).

## Q4. Spend check

Sound.
- Worst case for `main`: 5 × (2,400 + 90) s × $5.278/h = $18.25.
- K8's record shows $5.0839, so the total would be $23.34 of the $25 cap. The day file agrees ($5.0839 of $50).
- One failed pair is charged $3.65.
- This holds if an H100 request that Modal upgrades to an H200 is billed at the H100 rate, which is my understanding of its policy. At H200's list price the worst case would be $20.29, giving $25.38, $0.38 over the cap. That is moot in practice: the expected cost is about $4 to $5.

## Should-fix (small; not needed for a go)

**1. No way to rerun one failed pair** (app.py:837-856).
- After a failure, `main()` can only rerun all five pairs. That would re-measure pairs already saved and seen.
- The cap would block it anyway. For example: $5.08 + ~$3.2 for four pairs + $3.65 for the failed one = $11.9, and $11.9 + $18.25 = $30.2, over $25.
- So recovering would need new launcher code, written after some graded results exist.
- Fix: a few lines letting `main()` skip pairs whose `pair-*.json` already exists, with the worst case counted on the missing pairs only. There are no stale pair files now.

## Minor

1. **L40S timing is unmeasured.** The fit timing ran on H100s, but L40S is first in the GPU list (config.yaml:118). I'd guess an L40S stays within the 40 minutes. A timeout now costs one pair, not the run.
2. **Inputs check gaps.**
   - The keys files' sha256 is recorded but checked against nothing. `_card` could require each model's hash to agree across pairs and with the smoke's 1.5B hash (e433cb…).
   - `revs` copies the config (app.py:595) rather than the keys files' own `rev` field.
   - On a facts-hash mismatch, the verdict's "reading" text still says the no-op failed (app.py:896); the `why` field is correct.
3. **The alt fit changes two things at once: more facts and a mixed source and template.** It also keeps the PopQA fit's layers.
   - So a flat alt read would not by itself clear the fit's size within PopQA; the half fit gives that slope.
   - The README's "far above" is not quantified. If it will label a miss, write the threshold down before the run.
   - One edge case: the same entity spelled differently in the two sources could straddle splits. This is rare and the read is ungraded.
4. **README wording.** "The earlier rule… changes few of their swaps": the stricter rule refuses few pairs, but because options shift position under one shared random stream, it may reassign more donors than that. This doesn't matter given the margin.

## Checked and not checked

**Checked:** the full diff; commit, push and file times; the counts, decide, fit-timing and smoke files before and after the amendment; the spend records; the installed Modal client's source; the free tests; an in-memory run of `_card`'s lookups and `grade_pair` against the smoke JSON.

**Not checked:**
- The files on the Modal volume.
- Which donors changed under the new rule (counts3 records only counts).
- L40S SVD speed.
- How Modal bills an H100 request served on an H200.
