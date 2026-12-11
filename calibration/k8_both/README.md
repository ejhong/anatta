# K8-both: does a shared map carry people and works under a fuller swap, or with a map found with no paired facts?

**Question.** Calibration K8 (Plato's Key in the lab's hands, graded near) carries places at about the published
strength, and people and works hardly at all. K8-kinds (graded none, 1 Dec 2026) found that a paired map carries
almost nothing of a kind left out of its fit. K8-more (1 Dec 2026) found that more facts help every kind, but leave
works under the line. Both read the post's **single swap**: one layer, the subject's last token. Outside work finds
this swap weakest on long names. Both also fit the map on a few hundred to two thousand facts. This check asks whether
either limit is the cause. It reads two kinds of map, each under two swaps:

- **The best paired maps the lab has.** K8-more's bigger fit, and K8-kinds' held-out fit, which never saw the kind it
  is read on.
- **A map found with no paired facts.** Yujia Zheng's Identifiable Key (iKey). It is found from each model's states
  for 100,000 names the model wrote itself, with no labels and no training.
- **The two swaps.** The single swap, and Plato's Imprint's **fuller swap**. In the fuller swap, the recipient's
  earlier subject tokens are hidden from attention and the key is written over a band of layers.

The question: **does any map carry people and works under either swap?**

**Why it is run.** At Eugene's request the lab compared its code with others' (ideas 133). It found no error in K8's
recipe. It did find that a fuller swap reports much more on long names. Eugene then sent Yujia Zheng's post (ideas
134): its map, found with no paired facts, matches a paired fit on these same five Qwen2.5 pairs. The driver
recommended one check that reads both, about $10 to $15 with a cap of $20, and Eugene said "Yes" (10 Dec 2026).

- **If the map found with no pairs carries people and works,** step 2's design can be tested without paired data.
  That design is: fit on neutral material, then read the self.
- **If no map carries them under either swap,** while each instrument is shown to carry places, the map line closes
  with a clean negative.

Registration: the ledger's "K8-both registered" entry (`lab/ledger/NOTES.md`). `config.yaml` holds every setting, line
and rule. Claude (Opus 5.5) wrote this check on 10 Dec 2026, and amended it on 11 Dec after a fresh Opus cold read,
before any paid stage after the smokes ("Amended after the cold read", below).

## Result (11 Dec 2026): unpaired

Read by the registered rule (ledger, 02:37 UTC on 11 Dec; card `results/cards/k8-both.json`). The grade stands on a fresh
Opus check of it (`lab/ledger/checks/2026-12-11-k8-both-grade-opus-check.md`).

- **iKey's map carries people and works, pooled, under the single swap.** It keeps 0.59, 0.53, 0.59, 0.73 and 0.47 of
  the self-swap (7B→1.5B, 1.5B→7B, 14B→7B, 7B→14B, 14B→1.5B). That is "at match" by the rule, with the fourth pair just
  over 0.50 (44 of 83 hits), so read it as "carries". The bigger paired fit is a split there (0.33 to 0.43), and the
  held-out fit does not carry (0.05 to 0.16).
- **Under the fuller swap** both iKey and the bigger fit carry at near (0.44 to 0.72; 0.43 to 0.65). The held-out fit
  does not carry.
- **Controls.** Each map's own control is 1.6 to 2.1%. Places carry at match for both maps under both swaps.
- **What is graded.** The pooled group is about 70% works. People alone are not graded: under the single swap they are
  readable in two pairs only, and under the fuller swap they are chance limited.
- **What it does not show:**
  - that a map found with no pairs beats a paired one: the paired fit held few works facts, and under the fuller swap
    the two are level;
  - that a map carries a kind it never saw: iKey's names hold every kind, read after the test's own template openings;
  - anything about the self.
- **The card writer was changed after the read, twice, without touching a read** (app.py's `_card`):
  - the config's prose under validity's "inputs" goes in as "inputs_note", which the card scrub test asks for;
  - a note names the app.py that ran every stage (82aeae13…, commit 4fa0654).

  The first card, from the app.py that ran, stays beside the results.

## What it reads, and what it leaves alone

K8, K8-kinds and K8-more are graded and frozen. This check imports their pure modules (`k8.py`, `kinds.py`,
`k8more.py`) and config files as they are. The helpers it needs from K8's `app.py`, and `_sets` from K8-more's, are
copied unchanged. The tests compare their syntax trees with the originals.

On the anatta-runs volume it reads K8's facts and stored keys (`/runs/k8/...`), read-only. Their sha256 must be the
ones K8's card records. It writes only under `/runs/k8-both/`.

The swaps are K8-kinds' own: `kinds.build_sets` on K8's selection, with K8-kinds' folds and swap seed. Before any read,
each pair checks its swap list against K8-kinds' sha256. Each pair runs on the GPU type K8 graded it on.

Identifiable Key is copied unchanged under its MIT licence into `vendor/` (`vendor/NOTICE.md`; each file's sha256 is in
the config). It runs only on Modal. The laptop's tests never import it, and they check that nothing here does.

## The design

- **Pairs.** K8's five Qwen2.5 base pairs: 7B→1.5B, 1.5B→7B, 14B→7B, 7B→14B and 14B→1.5B.
- **Swaps per pair.** K8-kinds' swaps: 642, 642, 982, 982 and 661. People and works together form the deciding
  ("primary") group; places are described.
- **Maps.** Each has the form z_B = μ_B + s·R·(z_A − μ_A), with one map per layer pair.
  - *more*: K8-more's bigger fit, per fold (`k8.fit_map`). It uses every fact both models recall in K8's stored keys,
    less the fold's subjects.
  - *held_out*: K8-kinds' held-out fit, per kind. It uses every fact not of the swap's kind, less any fact sharing a
    subject with that kind.
  - *ikey*: iKey's map from the names (below). Each map has its own control, a random rotation in its own means and
    scale (`k8.random_map`, K8's control seed).
  - *natural* (single swap only, described): K8-kinds' natural fit, read as the anchor.
- **The single swap.** K8's own, unchanged (`_swap_hits`): K8's stored keys, at K8's graded layers.
- **The fuller swap.** Plato's Imprint's, as its `run_h59.py` does it.
  - **What is hidden.** The recipient's earlier subject tokens [max(1, first), last) are hidden from every query at
    every layer, by the attention mask. This holds through every decoding step.
  - **Positions.** The rotary positions are computed first, as if nothing were hidden.
  - **What is written.** The mapped donor key goes at the subject's last token, over each written layer of a band.
    Each recipient layer is paired with the donor layer at the same proportional depth.
  - **Keys.** Every layer's state at the subject's last token comes from the donor's and recipient's unmasked passes
    (`app.py::k_keys`). These states must match K8's stored keys at K8's grid layers: at each grid layer at most 1% of
    the states under a cosine of 0.999, and none under 0.995 (`k8both.keys_faults`). No later stage runs past a keys
    record that fails.
  - **Decoding.** Greedy decoding runs in a loop of this check's own (`app._decode`), so that tokens can be hidden
    without moving positions. Then K8's answer match.
- **Reads per swap.** Each map, its control, the self-swap and the no-op. The self-swap is the recipient's own key or
  keys for the donor's subject, under the same swap: the ceiling that retention divides by. The no-op writes the
  recipient's own key or keys for its own subject back; under the fuller swap it is written with nothing hidden, so it
  checks the write, not the mask.

### The floors, before any map is fit

Each unchanged model is read alone on up to 1,000 swaps among its own recalled CounterFact facts. No read in the
check swaps these facts.

1. **The band.** The masked band self-swap is read at Imprint's five band candidates, writing every layer of the band.
   The best candidate is then read writing every 2nd and every 4th layer (always with the band's last layer).
2. **The rule** (`k8both.choose_fuller`), fixed now. Take the band with the highest masked self-swap (a tie goes to the
   earlier candidate). Then take the sparsest stride, 4 then 2, whose self-swap is within 3 points of writing every
   layer; else every layer.
3. **Its own lines**, at the chosen band and stride:
   - **the no-op agrees with nothing written on at least 97% of the swaps.** The no-op writes the model's own keys back
     over the band with nothing hidden, as K8's no-op does. It is judged swap by swap against the same facts with
     nothing written, so the line checks the write and not the facts' recall;
   - **a key that carries nothing** (its own keys turned by a random rotation about their mean, written with the
     earlier subject tokens hidden) at most 5%, the rules' own chance line;
   - **the mask check.** On 256 swaps, the masked band self-swap is read twice, the second time with every hidden
     token's id replaced by " the". Of the swaps that hide a token, at least 99% must give identical continuations: a
     hidden token must change nothing.

   A model that misses any line is not read under the fuller swap, its pairs' fuller cells are then not readable, and
   the check pauses for Eugene before any name is written. Described beside them: the no-op with the earlier subject
   tokens hidden, which shows what the mask alone costs, and the mask check's positive control, the same replacement
   with nothing hidden and nothing written, which should change many continuations.
4. **The decoding loop against K8's generation.** With nothing hidden and one layer written, the loop is checked
   against K8's `_swap_hits` on 256 swaps. They must agree on at least 99% of hits, or the check stops.
5. **Commit before any map.** The choice is written into `fuller.chosen` and committed before any name is written or
   any map is fit.

**If the rule picks every layer (stride 1) for any model, the check pauses for Eugene.** iKey's maps alone would then
cost about $14, so the whole would pass the cap.

### Identifiable Key's map

**The names.** Each model writes its own names with iKey's own request and sampling (`names.write_names`): encyclopedia
titles of every kind, 110,000 asked.

- **Left out.** Every subject of K8's facts is passed as iKey's exclusion. Names equal to one under `k8more.norm` are
  then dropped too.
- **Kept.** 100,000, in iKey's own order.
- **Read.** Each model reads its own names after K8's lead and a phrase chosen by iKey's rule. Here the phrases are the
  openings of K8's PopQA templates, the way the fact test presents a subject. The state is taken at the name's last
  token.
- **Never committed.** The names stay off git (counts and sha256 only).

**At K8's graded layers:** iKey's own search (`align.align`), unchanged, on 80,000 states per model, with 20,000 more
held out.

**At the fuller swap's band:**

1. iKey's own search runs at the band layer pair nearest K8's graded recipient layer.
2. Moving outward one layer pair at a time, iKey's own sharpening (`refine.refine`) starts from the neighbour's map.
3. iKey's search runs again at up to two band layer pairs still under its trust line, and the higher score is kept.

Every map's label-free score, route and held-out rate are recorded, with iKey's own progress lines and a count of the
rounds its refinement stopped on an error. The positive control of the vendored code is iKey's own example on made-up
data (`k_selftest`): a world with structure must be trusted, a shapeless one not.

**Order and failure.** iKey has not been run at this size. The pair likeliest to fail, 14B→7B, runs first and alone.
From its time the cost of the rest is projected; if the projection with the pairs would pass the cap, the check pauses
for Eugene. Otherwise the rest run in waves. A pair whose call fails is run once more, alone, after a ledger line
(`ikey --retry <donor>-<recipient>`), with a two-hour timeout if the first ended at its one-hour timeout. A second
failure stops the check with no reading.

### The rules, fixed before anything runs

They are K8-kinds' rules, unchanged.

- **Readable.** A pair's group is readable under a swap if its self-swap hits there number at least 30.
- **Retention.** A map's hits over the self-swap's, on the same swaps, under the same swap.
- **Outcome.** Per map, swap and group, over the five pairs (`kinds.outcome`):
  - *chance limited*: the map's own control, pooled over the pairs, passes 5%;
  - *not read*: fewer than 4 pairs are readable;
  - *carries at match*: at least 4 pairs reach 0.50;
  - *carries at near*: at least 4 reach 0.40;
  - *does not carry*: at least 4 fall under 0.40;
  - *split*: otherwise.

**The reading** comes from the six outcomes on the primary group: three maps, two swaps (`k8both.line_reading`).

| Reading | When | What it means |
|---|---|---|
| unpaired | the iKey map carries under a swap | a map with no paired facts carries people and works: step 2 can be tested without paired data |
| left_out | the held-out fit carries under a swap under which the bigger fit carries too | paired fits that leave the read kind out are usable |
| (both) | both of the above | both designs are open |
| in_fit | neither, but the bigger fit carries under a swap, and the held-out fit under none | the map carries a kind only when facts of that kind are in its fit; the self cannot be read this way |
| none | no cell carries; the single swap's bigger fit (K8-more's own read, graded split) is split or does not carry; the other five do not carry; every positive control holds | the shortfall is not the single swap's or the small fit's alone: the map line closes |
| unsettled | anything else | put to Eugene with the numbers, naming any control that failed |

A held-out fit carrying where the bigger fit does not is K8-kinds' warning, not a yes. Under the single swap neither
in_fit nor left_out can arise, since the bigger fit does not carry there.

**Positive controls** (`k8both.positive_controls`). A "does not carry" means something only if the instrument could
have carried. Places are the control: the paired map is known to carry them (K8-more: at match under the single swap).
For "none", the bigger fit and the iKey map must each carry places (match or near) under both swaps. The held-out
fit's cells rest on the bigger fit's control under the same swap.

Beside the reading, never deciding:

- **Comparisons** (`kinds.better`): each map under the fuller swap against the single swap, and the iKey map against
  the bigger fit under each swap. The 1.5B-7B pairs share every swap, as do the 14B-7B pairs, so the pooled p is
  optimistic; the comparisons are described only.
- **Described**: places, every relation, the floors' table and mask check, iKey's scores by layer, and per pair how
  many subjects begin with a token that also holds template characters (hiding it hides them too).

**Controls not run.** Ideas 133 and 134 named random and shuffled controls. This check has a random rotation per map
only, in the map's own means and scale: the chance line the rules read. A shuffled control (the same fit on rows paired
at random) needs paired rows, so it has no meaning for iKey's map; K8 and K8-kinds read one for the natural fit only,
and K8-kinds' held-out fits and K8-more's bigger fit, the two paired maps here, had the random rotation alone, as here.

**Validity** (`k8both.pair_validity`). A record that fails is not read: only its status and why are shown, and the
pair is run again once, after a ledger line.

- **The anchors.** Under the single swap, the natural, held-out, self-swap and bigger-fit reads must give back
  K8-kinds' and K8-more's hits, within max(3, 1% of the swaps). They must also agree with those records swap by swap on
  at least 99% of the swaps (K8-more gave K8-kinds' reads back on every swap).
- **The no-ops.** At least 0.97 under the single swap and 0.95 under the fuller swap.
- **The files.** Swaps, inputs, the shipped files and the GPU type must all be as recorded; iKey's maps must have been
  fit on the names stage's files, and every keys record must pass its line.

## Order

1. **Smokes**, read as nothing, before registration. Only the structure, the equivalence, the no-ops and the times are
   printed, never a map's hit count. The floor smoke's own reads (the unchanged model alone, no map) were opened once,
   which is how the no-op fault below was found.
   - `selftest`;
   - `keys --models qwen1.5b`: the extraction of every layer's states, which the main run then uses;
   - `smoke_floor`, `smoke_names`, `smoke_ikey`, `smoke_pair`. The pair smoke is qwen1.5b into itself, which is not
     one of the five pairs, on 64 swaps.
2. **Registration** in the ledger, committed and pushed; then a fresh Opus cold read. Amendments happen before any
   stage below.
3. **The amendment** after the cold read, committed and pushed; then `smoke_floor` on the amended code, read as
   nothing (the mask check and the no-op's agreement).
4. `keys --models qwen7b,qwen14b`, then `floors`, then `choose`. The choice is written into the config and committed.
   This step pauses if the rule picks stride 1 or a floor misses a line. Every later stage recomputes the choice from
   the floor records and stops if the config differs.
5. `names`, then `ikey` (the first pair alone, then the rest), then `main`: the five pairs, then the card
   (`results/cards/k8-both.json`, numbers only; a stamped copy of each card stays beside the results).

Every stage checks the records of the stage before. Calls go in waves sized so that the check's cap ($20) and the
day's cap hold at every call's worst case (its timeout plus 90 s).

## Mended after the smoke, before registration

The smokes ran on 11 Dec (qwen1.5b; 64 floor swaps). What they caught, and the mends:

1. **The fuller swap's no-op measured the mask, not the write.** It was first written with the earlier subject tokens
   hidden. It then gave back 40 of 64 answers, beside a masked self-swap of 42 of 64 at stride 1. A no-op that hides
   tokens shows what hiding them costs, which is the swap's own ceiling, and no line of 0.95 could hold for it. It is
   now written with nothing hidden, as K8's no-op is, on the floor and in every pair. The hidden version stays on the
   floor as a described number.
2. **The floor's chance line moved from 3% to 5%.** 3% was K8's line; the smoke's key that carries nothing gave 2 of
   64 (3.1%), too few swaps to read either way. The rules already read each map's own control against 5% ("chance
   limited"). With the same line on the floor, no model is dropped from the fuller swap by a line stricter than the
   rules'. This mend was prompted by the smoke's number, and is said so here.
3. **iKey's search was called wrongly.** Its package rebinds the name `align` from the module to the function, so the
   call `align.align` failed. It is now called as the function, iKey's public entry point.
4. **Two faults of the harness.** The path guard resolved the volume's real path, which on Modal lies elsewhere, so it
   refused every write; it now checks the path as written. The smoke entrypoints now stop on a failed call instead of
   going on silently.

The decoding loop agreed with K8's generation on all 64 smoke swaps, hit for hit and token for token. Every layer's
keys for qwen1.5b matched K8's stored keys at a cosine of at least 0.9993.

## Amended after the cold read

A fresh Opus agent read the registration (commit 4a8bc9d) cold on 11 Dec
(`lab/ledger/checks/2026-12-11-k8-both-registration-opus-check.md`). The driver graded every point in the ledger entry
"K8-both amended after the Opus cold read". These changes were made before any paid stage after the smokes, with
nothing read but the smokes:

1. **"none" could not happen as registered (the blocker).** It needed all six cells "does not carry". One cell, the
   single swap's bigger fit, is K8-more's own read, which K8-more graded split, and validity requires it to be given
   back. Now "none" admits split there; the other five must not carry, and no cell may carry.
2. **Positive controls.** A negative now counts only if each instrument carries places, where the paired map is known
   to work: the bigger fit and the iKey map, under both swaps. Otherwise the reading is unsettled and the card names
   the failed control.
3. **The mask check** on every floor (above), with its own positive control described.
4. **The floor's no-op is judged against nothing written** (agreement on 97% of swaps), not by an absolute 0.95 that
   sat at its own ceiling. Any floor fault now pauses the check for Eugene.
5. **iKey's run and failure rule.** The first pair alone, a cost projection, one retry with a longer timeout, a second
   failure stops the check; iKey's own log lines and the rounds stopped on an error are kept.
6. **Two silent passes closed.** The keys line is enforced by every later stage, and the config's chosen band and
   stride must equal what the rule gives on the floor records.
7. **Smaller changes.** The keys line became a share (at most 1% of a layer's states under 0.999, none under 0.995):
   K8's keys came from H100 and H200, these from L40S. The agreement line rose from 95% to 99%. in_fit no longer covers
   a held-out fit carrying where the bigger fit does not (that is unsettled). The "none" meaning now says iKey was fit
   at K8's layers and the band, not its author's layer. The comparisons' p is said to be optimistic. Each card is also
   saved with a stamp. The floor records' keys and iKey's names are checked against their stages. The power note says
   chance may be higher under the fuller swap.
8. **Provenance.** qwen1.5b's every-layer keys come from the smoke-time keys call, whose record carries no code hash
   and only the count of states under the line (none). They are checked by content, like the others: against K8's
   stored keys at K8's grid layers.

## Known differences from Identifiable Key

1. **Model precision.** Names are read by the model as K8 loads it (bfloat16). iKey reads in float32; both keep float16
   states.
2. **What a name is read after.** K8's lead ("\n") and K8's PopQA template openings. iKey uses a start token and
   CounterFact's template openings. Positions follow K8's rule for left padding. iKey passes none, a constant shift
   that rotary attention does not see.
3. **How many states.** 100,000 names per model, 80,000 used to fit. iKey's own runs fit on 360,000, and its table shows
   100,000 a little weaker. Its README calls about 100,000 a good amount.
4. **Exclusion.** By `k8more.norm` as well as iKey's lower case.
5. **Layers.** K8's graded layers and the chosen band. iKey uses one layer a third of the way up (9 for the 28-block
   models, 16 for the 48-block one).
6. **Band layers.** These are mostly sharpened from the neighbouring layer's map, not searched afresh (cost), with up to
   two full searches where the score stays low.

## Known differences from Plato's Imprint

1. **Scoring.** Imprint scores the top next token. Here, up to 12 greedy tokens are scored by K8's answer match, with
   the hidden tokens kept hidden throughout.
2. **Padding.** Imprint pads on the right with plain positions. Here, K8's left padding and K8's positions.
3. **Choosing the band.** Imprint chooses on its own validation facts. Here, each recipient model's band is chosen on
   its own floor, and written every 2nd or 4th layer when that keeps the self-swap within 3 points.
4. **The maps.** K8's Procrustes fits and iKey's map, not Imprint's whitened variants.

## Cost

About $14 to $19, by the stride the floors choose:

- smokes about $2;
- every layer's keys under $1;
- floors about $1;
- names about $2.5;
- iKey's maps $6 to $9;
- the five pairs $2.5 to $3.5.

The cap is $20. Rates are `anatta.spend`'s with 4 cores and 32 GiB, plus 90 s of start-up a call. Modal's usage page is
the authority.

The top of this estimate ($19) is above the $10 to $15 Eugene approved, though under the cap. iKey's time at this size
was never measured, and one retry of an iKey pair could cost up to about $11. The cap holds whatever happens: the check
pauses rather than pass it.

## Files

- `config.yaml`: every setting.
- `k8both.py`: the pure parts.
- `app.py`: the Modal app and the laptop's stages.
- `tests/`: free and offline. Run them with `.venv/bin/python -m pytest calibration/k8_both`.
- `vendor/`: Identifiable Key, unchanged.
- Results, outside git: `<results_root>/calib/k8-both/`.
