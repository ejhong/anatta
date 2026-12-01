# K8 registration: Opus cold read (1 Dec 2026)

- **Checked:** the K8 registration at commit 53f779e (code and config at f006f85; spec sha256 4bbdc0d4…, `k8.py`
  15586ef1…, `app.py` b1a804fa…).
- **Reader:** a fresh agent (Agent tool, model opus), read-only, no Modal or network call. It was given the brief
  below, not the driver's expectations: the K8 README, config, code and tests, the ledger from 13:56 UTC on 1 Dec,
  the results folder (numbers only) and the git log. It ran the free tests (23 passed).
- **Fixes:** made after this read and before any graded swap; see the ledger's amendment entry of 1 Dec and the
  commit named there.
- Filed by the driver (Claude Opus 5.5); the report below is the agent's, unedited.

---

**K8 cold read (Plato's Key, registered at 53f779e; code and config at f006f85). Read-only: nothing written, no Modal or network call. The free tests pass (23 passed).**

## Verdict: no blocker

The pair stage does what the README and the post's method say. Every rule was fixed before the values it reads. The design rule was applied exactly as written. The spend check is sound for the planned launch. Three things should be fixed or decided before paying:
1. How `main()` handles a failed or timed-out pair.
2. A small loophole in the swap rule: a recipient's own answer can be scored as the donor's answer.
3. How a miss will be read, given how few facts the map is fit on.

## Q1. Was each rule fixed before the values it reads?

Checked against commit and push times (`git reflog`), the timestamps in `spend.json` and the times on the result files. All times UTC.

- **Bands.** Committed in a9fc8d8 at 14:31:13, pushed 14:31:16, and unchanged since (config.yaml:103-106 is identical to a9fc8d8).
  - The draft's first fetch (14:13:17) and its smoke (14:21:49) ran *before* that commit.
  - The smoke's pair stage crashed in `mutual_knn` right after its first validation swaps ran (a9fc8d8 app.py:298-300), so no swap result was returned. "Before any swap result" holds.
- **Mend 2's usable ceiling.** In d45b105 (15:22:43, pushed 15:22:47). That is after the CounterFact floors (14:55-15:03) and before any PopQA run.
  - Its values depend only on the post's numbers, the 12-point band and 0.73 (k8.py:411-419). I recomputed them: 36.99, 42.47 and 45.21.
- **Mend 3's design rule.** e3c4bf7 committed 16:07:57, pushed 16:08:01.
  - The fetch returned at 16:08:15, then extract3 ran 16:09-16:11, floor3 16:14-16:22, counts3 at 16:23:36 and decide3 at 16:23.
  - k8.py and app.py were last modified at 16:06, and their sha256 match the registration (15586ef1…, b1a804fa…). So the floors, counts and rule ran on committed code.
- **The chosen design.** config.yaml was edited at 16:24, after decide3. f006f85 changes only that one line, plus the README (`git diff e3c4bf7 f006f85`). The config's sha256 matches the registration (4bbdc0d4…).
- **The rule was applied exactly.** In decide3.json, PopQA at every length is first in the order. Its graded swaps are 153, 153, 228, 228 and 156 (all at least 150). Its ceilings are 52.58, 56.32 and 61.80 against 36.99, 42.47 and 45.21. `choose_design` (k8.py:426-441) returns that design.
  - counts3's swap counts come from the same `_select`/`make_swaps` call that `pair()` makes, with the same arguments and seeds (app.py:154-178, 390, 522). So the graded run will use exactly those swaps.

## Q2. Does the pair stage do what the README and the post say?

All of these hold:
- **Map and direction.** `fit_map(xa=donor training keys at la, xb=recipient training keys at lb)`, with rows aligned by the same fact list (app.py:540-543). R = U·Vh from the SVD of cbᵀ·ca, and `apply_map` gives mu_B + s(z_A − mu_A)Rᵀ (k8.py:248-268). This is the correct orthogonal Procrustes solution, donor to recipient, with s the ratio of the centred norms.
- **Layers.** The hooks sit on `model.model.layers[l-1]`, the output of block l. Extraction and swap use the same index (app.py:239, 420).
- **Where the swap writes.** Only in the prompt's pass: decoding steps, which have shape[1] == 1, are skipped (app.py:231-237). It writes at the recipient subject's last token, placed at t − n + i under left padding (app.py:215).
- **References.** The self-swap writes the recipient's key for the donor fact, at layer lb. The no-op writes the recipient's own key with `expect_donor=False` (app.py:554-560).
- **Controls.** A random semi-orthogonal R with the same means and scale; and a map fit on shuffled training rows.
- **Split.** By the sha256 of the subject, so no subject can sit in two splits.
- **Validation vs test.** Validation (layer choice) and test (grade) are separate splits, and swaps are drawn inside one split (app.py:169-178).
- **Pairing.** Same relation, different answer id and no shared form (k8.py:196-214).
- **Grading.** `grade_pair` and `grade_all` implement the README's rules. A no-op under 97% on any pair makes the run invalid (app.py:788-801).

## Q3. Leaks

- **An answer inside its own subject:** dropped from training, validation and test (app.py:139-144).
- **A common answer:** capped at 25 facts per answer.
- **One loophole remains (should-fix 2 below).** The floors bound every carry-nothing route empirically. In the chosen cell, the key that carries nothing peaked at 1.6% (1.5B, layer 17) and stayed at or under about 1% elsewhere.

## Q4. The lab's five checks

None found.
- Every number on the card comes from this run's `pair-*.json`; none exist yet.
- The instrument, operands and statistic are as registered.
- The design was chosen by a fixed rule from floors and counts that use no cross-model map.
- Hardening is in minor item 1.

## Q5. Spend check

Sound for the planned launch.
- `main()`'s worst case: 5 calls × 2,400 s × $5.278/h (H100 with 4 cores and 32 GiB) = $17.59.
- Against K8's cap: $4.466 spent + $17.59 = $22.06, under $25.
- Against the day's cap: the day file reads $4.50 of $50.
- The gaps are listed in minor item 4.

## Should-fix

**1. `main()` failure handling, and timeout headroom for the 14B pairs** (app.py:759-768, 636-649; config.yaml:121).
- `pair.starmap` runs without `return_exceptions`. If one pair fails, iteration stops there.
  - The later pairs' results are never saved, though Modal still bills them.
  - Neither the failed call nor the later ones are charged to `spend.json` or the day file, because `_charge` runs only after a success.
- The risk is real for 14B→7B and 7B→14B. Each fits 198 maps, every one a full GPU SVD of a 3584×5120 matrix (app.py:539-546, k8.py:258), plus about 400 generation batches. floor3 timing puts the batches at about 0.4 s each on 14B and 0.2 s on 7B, so roughly 3 minutes.
  - I could not time the SVDs. At about 5 s each, a pair takes about 20 of its 40 minutes; at 10 s or more each, it times out.
- Fix: use `return_exceptions=True` (or save and charge each result as it arrives), and charge any failed call at its timeout. Either time one SVD of that size first, or run the 14B pairs in their own launch. Raising the timeout to 3,600 s for all five would breach the $25 cap.

**2. A recipient's own answer can score as the donor's answer** (k8.py:166-174, 209, 335-345).
- `distinct_answers` blocks only *identical* forms. `matches_any` then accepts a form that is a word-boundary prefix of a longer answer, and "-", "'" and "," count as word ends.
- So if the donor's form is a prefix of the recipient's own answer (shapes like "pop" against "pop rock", or "X" against "X-Y" or "X's"), a recipient that simply says its own answer scores a hit.
- I confirmed this offline with invented strings: each such pair is accepted as distinct, and the own answer matches the donor.
- Likely candidates: PopQA genre, occupation and capital aliases. Not checked: a donor's answer appearing inside the recipient's subject.
- Size: the floors bound it at about 1 to 2 points. It is not decisive, but it is exactly the loose-match route Q3 asks about.
- Fix, before the run: in `distinct_answers`, also refuse a pair when `matches_any` succeeds either way between the two facts' forms. Then re-run counts and decide on CPU (cents); the 1.5B pairs sit at 153 and 156 against the 150 threshold. Alternatively, count such pairs on CPU and register a read without them beside the grade.

**3. How a miss will be read: the fit's size** (app.py:163-168; README:189-193; NOTES.md:11918).
- The registered design fits each map on PopQA facts alone: 498 to 765 training facts, against widths of 1,536 to 5,120. With n much smaller than d, the thin SVD fixes R only on the span of the training keys; the rest is an arbitrary completion that scrambles each test key's out-of-span part.
- The smoke cannot show this: its final reads were on the very facts its map was fit on (eval_split "train", app.py:750). So "the fitted map is the identity" holds only on that span, and the half fit's 44.5% mixes donors inside and outside its fit.
- The fit's size is the registration's own likeliest reason for a miss. An ungraded read beside the grade would test it directly: a map fit on the pooled training facts (CounterFact plus PopQA, 1,056 to 1,544) and read on the same PopQA test swaps. Adding it changes app.py's sha256, so it needs a ledger line.
- Without it, a miss should be reported as a miss at the lab's fact count, not as a miss of the recipe.

## Minor

1. **Input identity.** `pair()` checks neither facts3.json against fetch3's facts_sha256 (893a92…) nor the keys files, and the pair output records neither, nor the model revisions. `fetch` checks size only and never compares against config `data.sha256`. Also worth recording: ‖RᵀR − I‖ (or ‖RRᵀ − I‖) for each fit, to catch an inaccurate GPU SVD on the large matrices.
2. **Wording.**
   - README:189 says the smoke used "training-split facts only", but its 2×2 layer table was scored on 64 validation swaps (smoke-pair3.json "table"). Harmless: a self-pair, with layers chosen automatically.
   - README:96-100 implies the first smoke followed a9fc8d8; it ran ten minutes before it.
   - NOTES.md:11900 says "before any swap"; accurate is "before any swap result was returned".
   - README:168 and f006f85's message say "before any map is fit", but the smoke fit self-maps at 16:30:08, before f006f85 (16:31:22). Accurate is "before any cross-model map".
   - README:184's "at or under 1.2%" and "98.1% or more" are the pooled reads. In the chosen cell the figures are 1.6% and 98.0%.
3. **`shuffled_map`'s docstring** (k8.py:285) says no row pairs with itself. `randperm` does not guarantee that; expect about one fixed point. Immaterial.
4. **Spend accounting.**
   - The 90 s start-up `_charge` adds per call is left out of the worst case (+$0.66, giving $22.72, still under the cap).
   - The 7B extract3 ran on an H200 and was charged at H100's rate (app.py:609-617). Even at H200's list price the worst case is $24.03.
   - The draft smoke's crashed pair call and failed calls generally go uncharged.
   - The Llama download ($0.03) is in the day file under k8 but not in `spend.json`.
5. **Reading the result.**
   - Capital and country are most of PopQA recall (1.5B: 637 of 975; 7B: 734 of 1,443; 14B: 802 of 1,982), so two relations dominate the graded swaps. Hits per relation, ungraded, would help interpret the result.
   - At 153 swaps, if the true control rate were 1.5%, each pair has about a 15% chance that its larger control passes 3%. So a faithful reproduction could land at "near" through control noise alone; at the floors' rate of about 1% this is small.

## Checked and not checked

**Checked:** every listed file and result; the commit and push order; the registration hashes; that decide3 recomputes exactly; the floor cells and the smoke numbers against the README; spend arithmetic against anatta.spend's rates and today's day file; the free tests.

**Could not check:**
- The post itself (no network): the targets, the direction of each pair, the method's details.
- The files on the Modal volume (facts, keys, test.tsv). Not read, by rule.
- GPU timing of the SVDs.
- Whether an earlier, uncharged PopQA fetch ever ran.
- transformers 5.21's internals, beyond what the floors show: the no-op stayed at 98% or more and the carry-nothing control at or under about 1.6%, which together show the hook and its position work.
- Whether Modal bills an H100 request served on an H200 at the H100 price.
