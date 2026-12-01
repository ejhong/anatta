# K8-kinds registration: Opus cold read of the design and code before the run (1 Dec 2026)

- **What was checked:** the registered check K8-kinds (`calibration/k8_kinds/`: README, config, kinds.py, app.py,
  tests) at commit ee1aa5e, after its two amendments of 19:44 UTC; K8's frozen folder and card for reference; the K8
  and K8-kinds ledger entries of 1 Dec; the smoke's saved output (ids and numbers only, run on 4d6d622); K8's pair
  files (numbers only).
- **Who checked it:** a fresh Opus agent (Agent tool, model opus), read-only, with no Modal or network calls, given
  the code and nine questions (design and power, out-of-sample for every fit and the anchor, wrapper fidelity, the
  weighted Procrustes and span math, the rules, statistics, confounds, cost and safety, anything else). It was given
  no conclusion of the driver's. It ran the offline tests (43 passed).
- **What came of it:** no blocker; five should-fix items and some minor ones. All five should-fix items and the minor
  items on the span rule, the README's numbers, "net of chance" and the run instructions are taken in amendment 3
  (ledger, 1 Dec, after this report), before any pair was read. The driver checked the report's numbers that the
  amendment relies on against K8's card and pair files (the GPU of each graded pair; places 61 to 75% of K8's graded
  swaps; 39 to 88 non-place swaps; K8's primary retention 0.17 to 0.29) and found them right.
- **Cost:** Claude usage only (about 270,000 tokens, 16 minutes); no Modal or OpenRouter spend.

The report follows unedited, as the agent returned it.

---

## Cold read of K8-kinds (commit ee1aa5e)

**Verdict: no blocker.** The design answers its question. Every fit is out of sample, the wrapper runs K8's own code path, and the rules give every outcome a meaning. Five should-fix items follow, and I would settle the first one before paying for the run. Nothing was written, and no Modal or network call was made. I did not report any hit rate from the smoke.

### Should-fix

**1. The anchor can fail on a correct wrapper, depending on the GPU type** (kinds.py:285-286, config.yaml:66, config.yaml:124).
- K8's graded pairs ran on an L40S, four of them, and on an H100 for 14B→1.5B (the `gpu` field of each pair file). K8-kinds asks for [L40S, H100], and its smoke got an H100.
- With fewer facts than dimensions, the part of each fitted R off the facts' span is set by floating-point rounding. I checked this offline with k8.fit_map's SVD on synthetic rank-deficient data. A 1e-6 relative perturbation of the cross-covariance moved R on the span by about 2e-3, but changed the off-span completion completely (relative change 1.38, about √2, i.e. uncorrelated). Different GPU kernels round differently.
- K8's own two smokes ran the same code on the same swaps on different GPUs: `smoke-pair3.json` on an H100, `smoke-pair3-20261201T171815Z.json` on an L40S.
  - At two of the four validation cells they differ by 2 of 64 hits (22 vs 20, 22 vs 24).
  - The self-swap, which uses no map at all, differs by 1 of 128.
- The tolerance is 3 hits at 153-156 swaps and 4 at 228, which is of that order. So any of the four L40S-graded pairs run on an H100 could miss its anchor.
- The miss fails safe: the run is invalid. But two things then go wrong:
  - **The rerun path is unspecified.** `main()` won't rerun a pair that has a saved file, and moving files waits for Eugene.
  - **The driver will already have seen the results.** `assess` computes outcomes, comparisons and the span reading whatever the status (kinds.py:311-338), and `_card` prints them all (app.py:513-514).
- Fixes:
  - Pin each pair to K8's graded GPU type with `kinds_pair.with_options(gpu=...)`. Or, floors first, run the anchor alone for one L40S-graded pair on an H100 and look at it.
  - Write down now what an anchor miss leads to.
  - Print only status and why when the status is not "read".
  - Also read the self-swap on the anchor swaps. It involves no SVD, so it separates a fault in the hook or the selection from completion noise.

**2. Chance is measured for the natural fit only** (app.py:309-310).
- The balanced fit has its own weighted means and scale, pulled toward people and works. Each held-out fit has means and scale from the other kinds.
- A key that carries nothing under those means may land on common people or works answers at a different rate.
- Primary self-swap rates are roughly 50-70%, so a 2-3 point difference in chance moves retention by about 0.04-0.06 near the 0.40 line.
- Fix: add `k8.random_map` on the balanced and held-out fits (two more reads, a few cents). Apply the chance line to the largest of all the fits' controls, or at least describe them.

**3. The later-fit rule misfires when only the held-out fit carries** (kinds.py:177-179).
- If held-out carries and both natural and balanced "do not carry", later_fit is "balanced" (the tie goes to balanced).
- If natural is "split", later_fit is "natural".
- Either way, later steps would use a fit that does not carry. And a held-out fit beating fits that contain the kind is itself a warning sign.
- Fix: choose later_fit only among fits that carry. If only held-out carries, read "unsettled" and put it to Eugene.

**4. Some meanings claim more than the design shows** (config.yaml:87-98).
- **held_out:**
  - Each held-out fit contains the other primary kind (app.py:327). The works-held-out fit includes people facts. The people-held-out fit includes genre facts, whose subjects are often artists, i.e. persons. In pairs into 1.5B, "people" is mostly sport (subjects often teams) plus father.
  - So "carries people and works it never saw" really means "relations of that kind held out", not "a subject type it never saw". Step 2's "fit on some kinds, read others" is supported only for fits that include non-place kinds.
  - A held-out map also centres and scales the held-out kind with other kinds' means and scale. A held-out failure may be that mean offset rather than the rotation.
- **none:**
  - The fits hold only PopQA's 100-300 people and works facts per pair, at K8's layers.
  - The span account's obvious remedy, more facts of the same kind (e.g. CounterFact's people and works, which K8's larger fit pooled), is not tried.
  - "Step 2 cannot be read with this map" should be limited to fits of PopQA's size at K8's layers.
- **kind_in_fit:** the text says "and not when the kind is held out", but this reading also arises when held-out is "split".

**5. The out-of-sample claim rests on untested inline code.**
- The folds, the swaps and the held-out training sets are built inside `kinds_pair` (app.py:282-337) with no offline test.
- The amended exclusion has not run yet: the smoke ran on 4d6d622.
- Fix: move that construction into kinds.py, with a test that, for every fit, no training fact shares a subject with either fact of a swap read under it. Then run the planned second smoke.

### Minor

- **The span rule is weak.**
  - "Against" fires only when s1 fails (kinds.py:224-225).
  - s1 is nearly guaranteed by the mix, since places are about 60-75% of each fit. s2 is guaranteed by construction.
  - That leaves "supports" resting on s3, which holds in 4 of 5 pairs about 19% of the time by chance, and more often since the pairs share swaps.
  - Suggestions: let "against" include s3 failing in 4 pairs, and state that false-positive rate. Optionally add a direct read: the donor key projected onto the span before mapping.
- **README numbers.**
  - Line 13, "places are 58 to 72%": under the kind table (three relations) K8's test has 61-75%; 58-72% is capital and country alone.
  - Line 38, "34 to 88": K8's non-place swaps per pair are 39-88.
  - Worth recording as the baseline: K8's own primary-group retention on its test split was 0.17-0.29 (3/14, 4/21, 9/53, 11/65, 7/24).
- **README line 51**, "With equal weights it is K8's map": true only on the span. My check gives a max entry difference of 1.4e-3 on the span and 0.48 off it. The docstring states this correctly.
- **The amendment's stated evidence doesn't show the leak it fixes.**
  - Ranks of n−2 and n−3 show duplicate keys within one training set. They appear in the natural fold fits too, where folds already keep a subject together. They don't show a held-out key entering the fit.
  - The fix is still right: a team under "sport" (people) and "country" (places) shares one key.
  - After it, the held-out ranks will still sit under n−1. That is not a remaining leak.
- "Reported net of chance" (chance_limited) is not defined.
- An H200 served for an H100 is charged at the H100 rate (app.py:390-394). This is known from K8.
- The README's "Running it" leaves out `::card`. Model revisions are recorded but not checked; the keys' sha256 covers them.

### Checked and sound

- **K8 is untouched.** No change under calibration/k8_platos_key since 7a270ac. The sha256 of k8.py, app.py, config.yaml and the card equal config `base`. The committed K8-kinds files match the amendment entry's hashes. origin/main is at ee1aa5e.
- **Tests:** 43 pass (15 K8-kinds, 28 K8).
- **The copied helpers are K8's own.** Their syntax trees match K8's file, and the helpers read K8's config both locally and in the container. Both volumes are mounted read-only (app.py:257). The inputs' sha256 are computed in the container and checked in `assess` for donor and recipient.
- **fit_map_weighted is a correct weighted orthogonal Procrustes.** It uses weighted means, R as the polar factor of Σwᵢ cbᵢcaᵢᵀ, and the weighted form of K8's norm-ratio scale. **span_share is correct**: donor side, centred on the training mean, with numerical rank.
- **Out of sample:**
  - Folds are cut by subject, so the natural, balanced, shuffled and random reads use other folds only.
  - The held-out fit leaves out the kind and any fact sharing a subject with it.
  - The anchor uses K8's split by subject.
  - K8's validation split is excluded everywhere.
  - In the smoke's rows, no fact id appears in two folds and no swap pairs a fact with itself.
- **Rules:**
  - The outcome classes are mutually exclusive at five pairs, and unreadable pairs are handled.
  - A missing pair reads incomplete; a record not of its own pair, or a smoke record, reads invalid.
  - The reading is given only when the status is "read", and every status has a meaning.
  - The rules predate any read of a pair: registration 4d6d622, then the smoke, then amendment ee1aa5e. Nothing in the amendment depends on hit rates.
- **Cost:**
  - The worst case is $1.45 a call (H100), so the pairs go in waves of three then two, and the $5 cap holds.
  - The 900 s timeout is ample. K8's 14B pairs took 834-889 s, but that included 198 fits. Here there are 19 fits and about 6,500 generations, roughly 5-8 minutes on an L40S.
- **Results and card:** results are never overwritten, and error files carry a time stamp. The card would pass `test_cards_scrub.py`: the question goes in as `description`, the validity block's `inputs` text is left out, and no fact ids go in.

### Suspected, not confirmed

- How large the cross-GPU anchor differences are on 153-228 out-of-sample swaps. I estimated this from two smokes only.
- Whether the chance rate really differs between the fits.
- That the smoke's hit rates went unread. The amendment was committed about 2 minutes after the smoke finished, which fits, but I can't verify it.
