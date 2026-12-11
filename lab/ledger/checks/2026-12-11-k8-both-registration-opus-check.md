# K8-both registration: Opus cold read (11 Dec 2026)

- **Checked:** commit 4a8bc9d (the registration, with its smokes and the mends made after them), before any paid
  stage after the smokes.
- **Reader:** one fresh agent (Agent tool, model opus), read-only, no Modal, network or git-remote calls. It ran about
  35 minutes, from about 00:50 to 01:25 UTC on 11 Dec (its own record's times).
- **Given:** `calibration/k8_both/` (README, config, k8both.py, app.py, tests, and the vendored Identifiable Key code
  as text only), K8's, K8-kinds' and K8-more's folders and cards, the registration entry and the ledger entries of 4
  and 8 Dec, ideas 133 and 134, and the paths of the smoke records outside git (structure, equivalence, no-ops, iKey
  scores and times only). It was given the questions to cover and the five invalidity checks of
  `lab/ledger/checks/README.md`, not the driver's expectations. It was told never to print fact text, model-written
  names, keys or model output.
- **Fixes:** the commit of the ledger entry "K8-both amended after the Opus cold read", which grades each point.
- The report below is the agent's, unedited. Claude (Opus 5.5) filed it.

---

## Cold read of K8-both (commit 4a8bc9d)

**Verdict: one blocker, in the registered decision rule rather than in the code.** As written, the reading "none" (the map line closes) cannot happen in practice. Amend the rule before any paid stage. Everything else below is should-fix or minor, and as far as I could check without a GPU, the code does what the README says.

I wrote nothing and made no Modal, network or git-remote calls. I read the vendored iKey code as text only. From the smoke records I used only their structure, the equivalence check, the floor's own reads, the no-ops, iKey's scores, the times and the spend. I opened no map's hits and printed no fact text, names, keys or outputs.

### Blocker

**A. "none" is unreachable as written.**
Evidence: k8both.py:211-212; config.yaml:242, 266-271; README.md:26, 149; NOTES.md:12123, 12143; ideas.md:2131, 2176.
- **The rule needs all six primary outcomes to be "does not carry".** One of the six is single/more.
- **single/more is K8-more's own read, and K8-more graded it "split".** Validity requires K8-both to give that read back, through the anchors (k8both.py:324-328) and the swap-by-swap agreement (k8both.py:329-337). K8-more's card (results/cards/k8-more.json) gives 29/70, 36/83, 90/250, 116/269 and 24/73: three pairs at the line, two under. The config's own power note says the same (config.yaml:285-286).
- **So "none" could only come from drift in the reproduction.** It would take a few hits the wrong way in two pairs, for example 2 fewer of 70 in 7B→1.5B and 3 fewer of 83 in 1.5B→7B. The anchors (±6 to ±9 hits over all swaps) and the 95% agreement would let that through, but on the same GPU type and code it should not happen.
- **The likeliest negative therefore reads "unsettled".** That case is every new cell "does not carry" and single/more split again. The README (line 26), the ledger (12123) and ideas 133 and 134, which Eugene approved, all say this case closes the line. Choosing between those texts after the numbers are in would be an outcome chosen after seeing values.
- **The same holds for in_fit and left_out under the single swap:** neither can occur there, since single/more cannot carry. That is fine, but worth a sentence.
- **Smallest fix:**
  - Read "none" when no cell carries, single/more is "split" or "does not carry" (it is K8-more's), and the other five cells are "does not carry", with B's controls.
  - Add a test with single/more = split.
  - Align README:149, config.yaml:242 and the power note.
  - The "none" meaning (config.yaml:266-271) stays true under this rule, because a split also fails "0.40 in four of five pairs".

### Should-fix

**B. "none" has no positive control for the two new instruments.**
Evidence: config.yaml:278-280; README.md:157; k8both.py:38, 325-328, 422-423; config.yaml:182-191.
- **The fuller swap's maps have no anchor.** No read shows that the fuller swap with a map works at all. Places are read but only described; only the primary group decides.
- **iKey's trust is described, never gated.** Its single-swap map sits at K8's graded layers, which for 14B→7B pairs layer 33 of 48 with layer 9 of 28 (config.yaml:70, 183). The author's own layers are not read.
- **The risk:** once A is fixed, a broken fuller path (see C) or an iKey search that never reaches trust would still produce "does not carry" cells and close the line on an instrument failure.
- **Fix:**
  - Count the fuller cells toward "none" only if fuller/more carries places at near or better. That outcome is already computed (k8both.py:417-421). Under the single swap, K8-more's places read already carries at match.
  - Count the iKey cells only if iKey carries places under that swap, or its score passes 0.25 at the layers read in at least four pairs.
  - Otherwise read "unsettled" and name the control that failed.

**C. Nothing checks the mask.**
- **The no-ops and the equivalence check run with nothing hidden.** The fuller no-op is unhidden (app.py:643-644, 1000-1002; config.yaml:199-201, "a check of the write, not of the mask"). The equivalence check (app.py:655-673) compares the decoding loop with K8's only when nothing is hidden.
- **The masking code reads correctly:**
  - the hidden range in padded coordinates (app.py:414-418; k8both.py:87-90);
  - positions computed before hiding (app.py:375-380, 419);
  - the mask carried through every decoding step (app.py:431-432);
  - the write only in the prompt's pass (app.py:455).
- **The smoke shows the mask acts,** but not that it hides exactly the right tokens. The masked self-swap was 42/64 against 28/64 unmasked, and the hidden no-op 40/64 against 62/64.
- **Only the span's last token is checked against K8** (app.py:392). Its first token, from character offsets, is not.
- **Fix:**
  - On each floor, read 256 masked swaps twice, the second time with the hidden tokens' ids replaced by a fixed other token, and require every continuation to be identical. A hidden token must change nothing.
  - Optionally, count spans whose first token straddles the template and the subject.
  - Cost: about one read per floor.

**D. The floor's no-op line sits at its own ceiling.**
Evidence: config.yaml:143; k8both.py:116-121; app.py:643-651.
- **The line is absolute (0.95), but the no-op cannot beat nothing-written on the same swaps.** In the smoke, the no-op gave 62/64 and nothing-written 61/64 (95.3%).
- **The ledger's argument for margin (NOTES.md:12158) cites a different floor:** K8's 384-swap floor (results/calib/k8/floor-qwen1.5b.json, from 1,022 training-split facts). This floor uses every split, less facts with the answer inside the subject (config.yaml:128-130).
- **A miss loses the fuller half of the check.** A model that misses is not read under the fuller swap (README.md:91), and the stages go on (app.py:1147-1153 pauses only on stride 1). A miss on 1.5B or 7B, each the recipient in two pairs, leaves three readable pairs. Every fuller cell then reads "not read" (min_pairs 4) after the whole spend.
- **Fix:** judge the write, as the line's own comment intends. Either require the no-op to be at least nothing-written less 2 points (both are already read), or have the two agree on at least 98% of swaps. Alternatively, pause for Eugene on any floor fault. The pairs' fuller line (0.95) is fine.

**E. The iKey stage has not been run at its real size, and has no rule for failure.**
- **The smoke cannot tell how long it takes:**
  - At n_fit 8,000 (config.yaml:299), the joint cloud held at most 16,000 states, so FINE's 16,384-cluster round could not run (refine.py:17, 186-187).
  - refine stops on that error (refine.py:19, 248-252), so no nearest-neighbour round ran in any smoke search or sharpening.
  - Self→self also starts at the answer.
- **Real pairs do much more work:**
  - At 80,000 states, a search whose held-out rate stays under 0.25 runs restarts, principal axes and then the opposite direction, each a refine of up to 40 rounds (align.py:82-99, 135-144).
  - One k_ikey call makes up to four searches plus a sharpening at every other band layer pair (app.py:845-863), all within 3,600 s (config.yaml:320).
  - My rough guess, not a measurement: about 15-25 minutes per pair if the searches pass, and over an hour if they fail. 14B→7B at (33, 9) is the likeliest to fail.
- **No rule covers a failure:**
  - A timed-out call leaves no record.
  - `ikey()` relaunches any pair without a record, with no limit but the cap (app.py:1335). Each attempt can cost $5.41.
  - `main()` needs all five iKey records (app.py:1364).
  - run_again covers pairs only (config.yaml:218-221).
  - The check could spend most of its cap on iKey and stop with no reading.
- **Errors are swallowed without a trace.** iKey runs with verbose=False (app.py:793), and refine gets no log (app.py:802). refine treats RuntimeError (which includes CUDA out-of-memory), ValueError, IndexError and FloatingPointError as "stop and keep the best so far". A fault would show only as a lower score.
- **Memory looks fine at stride 2 and 4, not at stride 1.** The name states for every needed layer stay on the GPU (app.py:724, 831-832). By my arithmetic, 7B→14B at stride 2 peaks near 63 of 80 GB. At stride 1 it would not fit (about 59 GB of states plus the 14B model), which matters only if the stride-1 pause is lifted.
- **Fix:**
  - Run the iKey stage one pair at a time, 14B→7B first.
  - Register now what a failure means: one more attempt after a ledger line, with a longer timeout if it timed out; a second failure stops the check with no reading.
  - Capture iKey's log lines in the record and count the rounds stopped by an error.

**F. Two checks pass silently.**
- **The keys line is enforced only at the console.** `keys()` saves each record (app.py:1124) before it checks `below_line` (app.py:1188-1196). `floors()` asks only that the record exist (app.py:1221, 1140-1144), and pair_validity checks only the file's sha (k8both.py:347-350). A run under 0.999 goes on if the next command is typed.
  - Fix: require `below_line == 0` and the expected layer count in `_need` or in pair_validity.
- **fuller.chosen is copied into the config by hand** from `choose`'s printout (config.yaml:121-125; app.py:1257-1259). `_chosen_ok` checks only that it is there and the stride-1 pause (app.py:1147-1153). pair_validity compares each record with the config's own entry (k8both.py:277-286, 305-312), so a slip in copying would pass every check.
  - Fix: in `_chosen_ok`, recompute `choose_fuller` and `floor_faults` from the floor records, as `choose` does (app.py:1245-1253), and require them to equal the config.

### Minor

1. **Keys cosine margin** (config.yaml:158; app.py:562-568).
   - K8's stored keys were extracted on H100 (1.5B, 14B) and H200 (7B) (results/calib/k8/extract3-*.json). This stage runs on L40S.
   - The smoke's least cosine was 0.99932 against the 0.999 line (NOTES.md:12152), and the 14B grid reaches layer 33.
   - A minimum over thousands of states may dip under the line for numerical reasons alone. Decide now: run keys on K8's GPU types, or set a high-percentile line with a looser minimum.
2. **Agreement at 95%** (config.yaml:209) is loose for reads expected to repeat exactly on the same GPU type and code. 99% for natural and self-swap would be safer; it matters less once A is fixed.
3. **Shuffled controls.** Ideas 133 and 134 (ideas.md:2129, 2173) named random and shuffled controls; the check has random only (k8both.py:30). Say so in the README.
4. **iKey at K8's layers.** An iKey negative under the single swap is about iKey at K8's layers, not at the author's (config.yaml:183, 286-287). The "none" meaning should say so.
5. **in_fit wording.** The rule also reaches in_fit when the held-out fit carries under a swap where the bigger fit does not (config.yaml:240-241). Yet in_fit's meaning says no fit without the kind carries (config.yaml:261-264). Say "counts", or route that case to unsettled.
6. **Optimistic p in the comparisons.** `kinds.better` sums McNemar counts over pairs, but the 1.5B-7B pairs share every swap, as do the 14B-7B pairs (config.yaml:65-74). They are described only.
7. **The card is overwritten.** Every `main`, `rerun` and `card` call rewrites it (app.py:1464-1465), unlike result files (app.py:1081-1088). Commit or stamp each card.
8. **Provenance is not cross-checked.**
   - The 1.5B every-layer keys come from a smoke-time call (config.yaml:295) whose record carries no code hash.
   - The floors' keys sha (app.py:679) and iKey's names sha (app.py:867, 872) are recorded but never compared with their stages' records. This is cheap to add to `_stages()`.
9. **The estimate's top end.** The registered top ($19; config.yaml:312) is above the $10-15 Eugene approved (README.md:22), though under the cap.

### Checked and found sound

- **Commit state.** The tree is clean at 4a8bc9d. The sha256 of config.yaml, k8both.py and app.py match the ledger (12124).
- **Tests.** The offline tests (calibration/k8_both/tests) pass: 33 in about 49 s.
- **The single swap** reproduces K8-kinds' and K8-more's reads: the copied helpers, K8's stored keys, the layers, the GPU types, swaps checked by sha (record and recomputed), and the controls on K8's seed. The anchors and agreement would catch a fault in the shared path. They cannot catch one in the iKey or fuller reads (hence B and C).
- **iKey is used as intended.**
  - Its files match the config's sha256, and it is called through the public function.
  - `_clouds` repeats align's own preparation, and the band sharpening repeats align's final call (FINE, 10 rounds, patience 2).
  - The departures are disclosed and sound: names read in bfloat16 after K8's lead and template openings, no start token, and sharpening along the band.
  - The map convention matches K8's: k8.py:276 against refine.py:94, 221; app.py:932-936.
- **Out of sample.**
  - K8-kinds' and K8-more's set builders and their fault checks are used (app.py:300-313).
  - The same id sets are used at every band layer (app.py:950-962).
  - iKey is fit on names only, with every subject excluded (k8both.py:141-150).
  - The floors read only CounterFact facts, which no pair swaps.
- **The post-smoke mends** are sound and disclosed (README.md:186-203), including that the chance line moved after the smoke's 2/64.
- **Cost.**
  - `_waves` sizes every wave at worst case against both caps (app.py:1058-1062, 1095-1110), and failures are charged.
  - The stride-1 pause stops names, iKey and the pairs (app.py:1151-1153), and pair reruns are limited to one (app.py:1383-1392).
  - Worst case per call: iKey $5.41, L40S pair $2.27, H100 pair $3.65, floor $1.72, names $3.65.
  - Spent so far: $1.36. The caps cannot be passed.
  - The $14-19 estimate is plausible except for iKey's part, which was never measured at this size (E).
- **Records.** An invalid or incomplete status shows only the status, the reason and the anchors, which are already-known numbers (k8both.py:388-390).

### Suspected, not confirmed

- **Chance under the fuller swap may be higher.** With the subject's earlier tokens hidden and a key written over most layers, a control read may fall back on a relation's most common answer. If a fuller control passes 5% on the primary group, those cells read "chance limited". The floor's masked random gave only 2/64 on CounterFact. Worth a sentence in the power note.
- **iKey's time** at 80,000 states (E).
- **The mask's exactness** (C).
- **Whether the keys line holds for 7B and 14B** on L40S (minor 1).

### Design and power

With A and B fixed, "none" would close the line fairly within its stated scope: Qwen2.5 base models, PopQA facts, K8's layers for the single swap and Imprint's bands for the fuller one. The fuller swap should be readable: the floor's masked self-swap (42/64) was above the single self-swap (27/64) in the smoke. As the power note says, retention may not move if the fuller swap raises the ceiling and the maps alike.

### The five invalidity checks, before the run

1. **Copied, not measured.** The anchors are tested reference numbers, and the outcomes come from this run's rows. One hand-copied value steers the reads: fuller.chosen (F).
2. **A substituted instrument.** The fuller swap's decoding loop stands in for K8's generation, and it is checked only with nothing hidden (C). iKey's departures are disclosed and sound. There is one control where the approved proposal named two (minor 3).
3. **An altered operand.** None material. Swaps, inputs and shipped files are fixed by sha256. iKey's n_fit would shrink silently if fewer names were kept (app.py:833), but it is recorded.
4. **The outcome chosen after seeing values.** The mends touched only the unchanged model and the harness, and are disclosed. The open risk is A.
5. **The wrong statistic.** The outcome rule is K8-kinds', unchanged. The aggregate for "none" is the wrong one for the stated aim (A).

### What I ran, and what I did not check

- **Ran:**
  - the offline tests;
  - the sha256 checks;
  - git status;
  - short read-only Python on the lab's own pure modules: layer counts and memory arithmetic, and reading K8's, K8-kinds' and K8-more's records and cards.
- **Not checked:**
  - Imprint's run_h59.py, which is not in the repo. I checked the fuller swap against the README's account of it.
  - Anything on a GPU: the mask, iKey's time and memory at 80,000 states, and the keys on L40S for 7B and 14B.
  - iKey's ICA and graph-matching internals beyond where they are called, and the name sampling.