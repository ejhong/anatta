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
- **If no map carries them under either swap,** the map line closes with a clean negative.

Registration: the ledger's "K8-both registered" entry (`lab/ledger/NOTES.md`). `config.yaml` holds every setting, line
and rule. Claude (Opus 5.5) wrote this check on 10 Dec 2026.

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
    (`app.py::k_keys`). These states must match K8's stored keys at K8's grid layers, to a cosine of at least 0.999.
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
   - the no-op at least 0.95. It writes the model's own keys back over the band with nothing hidden, as K8's no-op
     does, so it checks the write itself;
   - a key that carries nothing (its own keys turned by a random rotation about their mean, written with the earlier
     subject tokens hidden) at most 5%, the rules' own chance line.

   A model that misses either is not read under the fuller swap. Its pairs' fuller cells are then not readable.
   Described beside them: the no-op with the earlier subject tokens hidden, which shows what the mask alone costs, and
   the same facts with nothing written, the no-op's own ceiling.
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

Every map's label-free score, route and held-out rate are recorded. The positive control of the vendored code is
iKey's own example on made-up data (`k_selftest`): a world with structure must be trusted, a shapeless one not.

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
| in_fit | neither, but the bigger fit carries under a swap | the map carries a kind only when facts of that kind are in its fit; the self cannot be read this way |
| none | all six do not carry | the shortfall is not the single swap's or the small fit's alone: the map line closes |
| unsettled | anything else | put to Eugene with the numbers |

A held-out fit carrying where the bigger fit does not is K8-kinds' warning, not a yes. Beside the reading, never
deciding:

- **Comparisons** (`kinds.better`): each map under the fuller swap against the single swap, and the iKey map against
  the bigger fit under each swap.
- **Described**: places, every relation, the floors' table, and iKey's scores by layer.

**Validity** (`k8both.pair_validity`). A record that fails is not read: only its status and why are shown, and the
pair is run again once, after a ledger line.

- **The anchors.** Under the single swap, the natural, held-out, self-swap and bigger-fit reads must give back
  K8-kinds' and K8-more's hits, within max(3, 1% of the swaps). They must also agree with those records swap by swap on
  at least 95% of the swaps.
- **The no-ops.** At least 0.97 under the single swap and 0.95 under the fuller swap.
- **The files.** Swaps, inputs, the shipped files and the GPU type must all be as recorded.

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
3. `keys --models qwen7b,qwen14b`, then `floors`, then `choose`. The choice is written into the config and committed.
   This step pauses if the rule picks stride 1.
4. `names`, then `ikey`, then `main`: the five pairs, then the card (`results/cards/k8-both.json`, numbers only).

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

## Files

- `config.yaml`: every setting.
- `k8both.py`: the pure parts.
- `app.py`: the Modal app and the laptop's stages.
- `tests/`: free and offline. Run them with `.venv/bin/python -m pytest calibration/k8_both`.
- `vendor/`: Identifiable Key, unchanged.
- Results, outside git: `<results_root>/calib/k8-both/`.
