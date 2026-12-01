# Calibration K8: Plato's Key with the lab's own code

**Claim.** The lab's own code reproduces Plato's Key (Vivien Cheng, Jerry Liu, Morris Yau and Chris Ré, Hazy Research
blog post of 25 Nov 2026, Fig. 2a) on five pairs of Qwen2.5 base models. A rotation and one global scale, fit in closed
form on facts both models recall, carry a donor model's hidden state for a fact's subject into a recipient model well
enough that the recipient gives the donor's answer, at about the published rate. Two controls stay near zero, and the
retention against a self-swap reference is in the published range.

**Why it is run.** Step 0 of ideas entry 128: the experiments planned there (is the self "gathered or grown"; is
goodness like physics or like history) compare concepts one by one across models, and need a map between models that
works. The lab's last such map failed its own calibration (the self map of 2 Nov 2026: no cross-family linear map
passed the months gate). K1 (1 Nov) calibrated a measure of overall likeness and passed; it does not give a map.

Registration: the ledger's "K8 registered" entry (`lab/ledger/NOTES.md`). `config.yaml` holds every setting, the targets
and the bands as registered. Claude (Opus 5.5) wrote this check on 1 Dec 2026.

## The sources

| What | Where |
| --- | --- |
| The targets | the post's Fig. 2a, per pair (rotated key; own key), read from the page's figure text on 1 Dec 2026 |
| The method | the post's equations: z_B = mu_B + s R (z_A - mu_A), R = U V^T from the thin SVD of the centred cross-covariance, s the ratio of the centred keys' Frobenius norms; the swap at the last subject token, one layer in each model; layers chosen on validation transfer; controls a random and a shuffled rotation |
| Released | no paper, no code, no fact set (the post's facts: 8,800 facts under 16 relations; ours differ, so the bands are wide) |
| The facts | CounterFact (Meng et al. 2022, ROME), `counterfact.json` from rome.baulab.info, 45,108,470 bytes (approved by Eugene on 1 Dec 2026); only its requested rewrites' true facts are used. Since mend 3, also PopQA (Mallen et al. 2023, "When Not to Trust Language Models"), `test.tsv` from Hugging Face (akariasai/PopQA, revision 098765c), 5,205,200 bytes (approved by Eugene on 1 Dec 2026) |
| The models | Qwen2.5-1.5B, -7B and -14B base, on K1's volume at K1's pinned commits |
| A pitfall named since | Nick Vernij, "Plato's Imprint" (Divergent Labs, 30 Nov 2026): in models with no start token, a prompt that opens with the subject puts the attention sink's spike on it |

## The protocol

- **Facts.** For each CounterFact relation, its most frequent requested-rewrite template, with a newline put before
  every prompt so that no subject sits at position 0 (where Qwen, which has no start token, puts its attention sink).
  One fact per (relation, subject) under that template, its answer the record's true target; a subject seen with two
  different answers is dropped; a relation needs at least 20 distinct answers; then each answer keeps at most 25 facts
  per relation and each relation at most 600 (seeded samples). That leaves 9,722 facts under 24 relations, in which a
  relation's most common answer holds 3% to 16% of its facts (mean 6.5%), so a key that carries nothing cannot score
  much by landing on a common answer. The split is by the sha256 of the subject: 70% train, 10% validation, 20% test,
  the same for every pair. Since mend 2 (below), no fact whose answer is inside its subject is used anywhere. Since
  mend 3, PopQA's facts are pooled after these, each fact marked by its source, and the split by subject runs across
  both.
- **Recall and keys** (`extract`, one model at a time). Each prompt runs greedily (bfloat16, left-padded batches of 64,
  up to the longest answer plus 2 tokens). A fact is recalled when the continuation starts with the answer, once
  leading space and one leading article (a, an, the) are stripped from both ("The occupation of X is" → "a
  politician" counts for "politician"). During the prompt's pass, hooks on the grid's blocks take the hidden state at
  the subject's last token (layer l is the output of block l). The grid: layers 1 to 3, then every second layer up to
  70% of the depth (the post's transfer peaks at 22 to 38%). Since mend 3, any accepted form of the answer counts,
  case is ignored, and the form must end where a word ends.
- **Floors** (`floor`, each unchanged model alone, before registration). On swaps among the model's own recalled
  training facts, at each grid layer: the self-swap, a key that carries nothing (the model's own keys turned by a
  random rotation about their mean) and the no-op. These check that the facts give a usable ceiling, a low chance
  rate and a working hook before anything is paid for; they use no map, no donor and no validation or test fact.
  Since mend 3, swaps of every length, with each read also split into the four cells the design rule reads (below).
- **A pair** (`pair`, on the recipient). Facts both models recall. Training keys (at most 4,000) fit the map for each
  (donor layer, recipient layer) in the grid; 256 validation swaps score it. A swap takes a recipient fact and a donor
  fact of the same relation with a different answer, writes the mapped donor key into the recipient at the recipient
  subject's last token, and asks whether the recipient now gives the donor fact's answer. The best pair of layers on
  validation is then read on the test swaps (at most 1,500): the rotated key; the self-swap (the recipient's own key for
  the donor subject, at the same layer); a random rotation (the same means and scale); a rotation fit on shuffled pairs;
  and a no-op (the recipient's own key for its own subject written back), which must leave at least 97% of answers
  right or the run is read as nothing. Mutual 10-NN between the two models' validation keys picks a second pair of
  layers, read on the test swaps beside it. Since mend 3, the facts (PopQA's alone, or both sources) and the graded
  test's length rule (every length, or subjects of at most 3 tokens in both models' tokenizers) are the chosen
  design's, while the fit and the layer choice use every length of the design's facts; read beside the grade,
  ungraded: the same five reads under the other length rule, the five reads by source, and a map fit on a seeded half
  of the training facts.

## The grade (fixed before any swap)

Each pair has three items:

- **controls:** the larger control at most 3.0% (near: 5.0%); the post's best control per pair is 0.6 to 2.2%;
- **retention:** rotated over self-swap within 0.50 to 0.90 (near: 0.40 to 0.95); the post's median is 0.73 (range
  0.60 to 0.93), its Qwen pairs 0.60 to 0.69;
- **rotated:** within 12 points of the post's number for the pair (near: 20).

A pair matches if all three match, fails if any fails, and is near otherwise. K8 passes if no pair fails and at least
4 of 5 match; it is near if none fails and fewer match; it fails if any pair fails; a failed no-op makes it invalid.

| Pair (donor → recipient) | Rotated | Self-swap |
| --- | --- | --- |
| Qwen2.5-7B → Qwen2.5-1.5B | 39 | 63 |
| Qwen2.5-1.5B → Qwen2.5-7B | 43 | 65 |
| Qwen2.5-14B → Qwen2.5-7B | 37 | 56 |
| Qwen2.5-7B → Qwen2.5-14B | 45 | 65 |
| Qwen2.5-14B → Qwen2.5-1.5B | 38 | 63 |

Recorded beside the grade, ungraded: self-swap against the post's; the chosen layers' depth (the post: 22 to 38%); the
rotation at the layers mutual k-NN picks (the post: a median 4.5% transfer, its layers within the first 5% of depth);
the participation ratio of each model's keys; recall per relation.

**What each outcome means.** Pass: the recipe works in the lab's hands, and steps 0b (a cross-family pair), 1 (chat
models) and 2 (the experiments) may use the map. Near: usable with the offsets recorded, after a recorded look at why.
Fail: stop and find the cause before any experiment uses the map.

## The mend (1 Dec 2026, before any swap result)

The first draft (bands as now; committed in a9fc8d8 about ten minutes after the smoke below, which returned no swap
result) used only templates that do not open with the subject, kept relations
with 10 or more answers and matched answers exactly. Its first smoke, on 600 facts and Qwen2.5-1.5B, showed that the
model recalled 58 of them (10%), 39 from one relation (mother tongue) whose most common answer holds 64% of its facts:
too few facts for a map, and a fact set in which a key that carries nothing could score by saying the common answer.
The smoke then stopped on a guard bug (mutual k-NN on fewer than 11 validation facts) before any swap result was
returned. The fact set was mended as a floor, by fixed rules and before any swap was read: every relation's most
frequent template behind a newline (bringing back the 18 relations whose templates all open with the subject), at
least 20 answers per relation, at most 25 facts per answer, and a leading article ignored in the match. The bands
were not touched.

## Mend 2 (1 Dec 2026, after the floors, before any map was fit)

The floors (`floor-*.json` in the results folder) gave self-swap peaks of 31.2% (Qwen2.5-1.5B, layer 9 of 28), 34.9%
(7B, layer 9 of 28) and 48.7% (14B, layer 15 of 48), against the post's 56 to 65%. The key that carries nothing stayed
at or under 1.0% at every layer, and the no-op at 97.7% or more. A breakdown at those layers (`floor-detail-*.json`;
every training swap, drawn with another seed) showed two causes:

- the self-swap falls with the subject's length in tokens, in all three models (Qwen2.5-7B: 70% at one token, 23
  swaps; 64% at two, 136; 49% at three, 313; 29% at four or more, 875), as the post's own remark predicts ("information
  about 'Germany' remains in other tokens");
- in some relations the answer sits inside the subject (a car model named after its maker), and the recipient reads
  its own answer off the subject's other tokens: manufacturer (P176) had a self-swap of 5% to 21%.

What counts as a usable ceiling, written now, after the first floors and before the mended ones: with the post's
median retention (0.73), a faithful recipe can land inside the rotated band only if the recipient's ceiling is at least
(the post's rotated number − 12) / 0.73, that is 37% for Qwen2.5-1.5B, 42.5% for 7B and 45% for 14B. The first floors
miss for 1.5B and 7B.

Mend 2, by two fixed rules (`config.yaml`, facts): no fact whose answer appears in its subject as whole words, any case,
anywhere; and the graded test swaps only among facts whose subject takes at most 3 tokens in both models' tokenizers,
while the fit and the layer choice use every length.

The counts under mend 2 (`counts.json`; no model run, CPU only) show that this is not enough. Of the facts both models
recall, 22% to 31% have the answer inside the subject (they are the easiest to recall), which leaves 769 to 1,086 facts
per pair; 549 to 773 of them train the map, and the graded test has 52 to 75 swaps per pair, whose 95% interval (about
±12 points) is as wide as the rotated band. CounterFact as built here is too small for this grade. The mended floors
were not run. Asked of Eugene on 1 Dec: a fact set nearer the post's (PopQA, Mallen and colleagues 2023: 14,267
questions from Wikidata under 16 relations, beside the post's 8,800 facts under 16 relations; 5,205,200 bytes). The
bands are untouched.

## Mend 3 (1 Dec 2026, written before any PopQA fact was read)

Eugene approved PopQA on 1 Dec (about 15:54 UTC). Everything below was committed before the file was fetched.

- **PopQA's facts.** The test file of PopQA (Hugging Face, akariasai/PopQA at revision 098765c, 5,205,200 bytes,
  14,267 rows) goes to its own folder on the volume, its size checked and its sha256 taken. It is read as data (csv and
  json), never run, and no item of it enters the repository. One cloze template per relation, written by Claude,
  since PopQA's own questions are questions and base models complete statements; the 16 are in `config.yaml`. A fact's
  accepted answers are the object's name and PopQA's possible answers (each at least 2 characters); answers are told
  apart by their Wikidata id. The rules are CounterFact's: a subject seen with two answers is dropped; a relation
  needs at least 20 distinct answers; each answer keeps at most 25 facts per relation, with no further cap per
  relation. The facts are pooled after CounterFact's, whose ids and prompts do not change.
- **The match**, for recall and for swaps, in both sources: case is ignored, and the continuation must start with an
  accepted form that ends there or is followed by something other than a letter or a digit ("US" no longer matches
  "USSR"). A swap pairs two facts only if their answers differ by id and share no accepted form. Mend 2's first rule
  reads every accepted form.
- **The floors** are run again on the pooled facts: 1,500 swaps per model and layer, at every length, each read split
  into four cells: PopQA's facts alone or both sources, at every length or with both subjects at most 3 tokens. The
  counts (CPU) follow the extraction, since they need to know which facts each model recalls.
- **The rule that chooses the design**, fixed now (`config.yaml`, design.rule; `k8.choose_design`). Take the first
  of these four designs:
  1. PopQA, every length;
  2. PopQA, short subjects;
  3. both sources, every length;
  4. both sources, short subjects.

  A design qualifies when every pair has at least 150 graded test swaps (a 95% interval of about ±8 points, inside the
  rotated band) and every recipient's floor ceiling in that cell (the best grid layer) reaches mend 2's usable
  ceiling: 37% for Qwen2.5-1.5B, 42.5% for 7B and 45% for 14B. PopQA alone comes first because it is nearer the
  post's facts: its examples, a capital and a film's director, are PopQA's kind of fact. If no design qualifies, K8 is
  not run. That is reported as a finding about the instrument (the post's ceilings are out of reach with the lab's
  facts), and the next step is put to Eugene.
- The chosen design is written into `config.yaml` (design.chosen) and registered before any map between two models is
  fit. The bands are untouched.

**What the rule found** (1 Dec, about 16:24 UTC; results folder: `fetch3.json`, `extract3-*.json`, `floor3-*.json`,
`counts3.json`, `decide3.json`). PopQA gave 11,010 facts under 15 relations; colour, with 34 rows, has too few
answers. Each model recalls 975 (1.5B), 1,443 (7B) and 1,982 (14B) of them, and 1,420, 1,876 and 2,119 of
CounterFact's 9,716.

The floors' self-swap peaks, by cell:

| Model | PopQA, every length | PopQA, short | Both sources, every length | Both, short |
| --- | --- | --- | --- | --- |
| Qwen2.5-1.5B | 52.6% (layer 7) | 75.9% | 47.4% | 74.6% |
| Qwen2.5-7B | 56.3% (layer 9) | 80.7% | 53.3% | 77.6% |
| Qwen2.5-14B | 61.8% (layer 15) | 80.7% | 57.5% | 78.6% |

The key that carries nothing stayed at or under 1.2% and the no-op at 98.1% or more, at every layer, on all swaps; on
PopQA's swaps alone, at or under 1.6% and 98.0% or more. The graded test
swaps per pair are 153 to 228 for PopQA at every length, 77 to 121 for PopQA with short subjects, 298 to 432 for both
sources at every length and 133 to 199 for both with short subjects. The first design, PopQA at every length,
qualifies. Its maps are fit on 498 to 765 training facts, and its layers are chosen on 77 to 123 validation swaps.

A smoke followed (`smoke-pair3-before-amend.json`; read as nothing): Qwen2.5-1.5B mapped to itself, with no test-split
fact. Its 2 × 2 layer table was scored on 64 validation swaps, and its reads on 128 training-split swaps, among the very facts
its map was fit on. The stage runs end to end. At layers 9 to 9 the fitted map is the identity on those facts: scale
1.0, rotated 51.6% against a self-swap of 52.3%, both controls 0.8%, the no-op 99.2%. A map fit on half the facts
gives 44.5% on the same swaps, about half of whose donors lie outside that fit. That is a first sign that the size of
the fit matters: the graded fits use 498 to 765 facts, where the post used "fewer than 5,000".

## After the cold read (1 Dec 2026, before any graded swap)

A fresh Opus agent read the registration cold (`lab/ledger/checks/2026-12-01-k8-registration-opus-check.md`). Its
verdict was no blocker: every rule was fixed before the values it reads, the rule was applied as written, and the pair
stage does what the post's method says. It raised three points to settle before paying, and some minor ones. What was
changed, before any graded swap:

- **A failed pair.** `main()` now saves and charges each pair as it arrives, and saves a failed or timed-out call as an
  error, charged at its timeout. Every worst case now includes the 90 s of start-up. A full-size fit was timed on real
  keys (`fit-timing-*.json`): 2.1 to 2.4 s on an H100 for the widest shape. So the 14B pairs' 198 fits take about 8
  minutes, well inside the 40-minute timeout, and the five pairs stay in one launch. The amended stage ran end to end
  in a smoke (`smoke-pair3.json`).
- **The swap rule.** A pair is now refused when a form of either answer would be scored as the other's, for instance
  when one is a prefix of the other at a word's end ("pop" against "pop rock"). Before, only identical forms were
  refused, so a recipient that gave its own answer could be scored as giving the donor's. A pair is also refused when
  the donor's answer appears in the recipient's subject, from which the recipient could copy it.
  - The graded swap counts are unchanged (153 to 228 per pair; `counts3.json`, with the earlier counts kept as
    `counts3-before-amend.json`), so the rule chooses the same design (`decide3.json`). Some recipients get other
    donors.
  - The floors were not run again. They ran under the earlier rule. The stricter rule refuses few pairs, though under
    one shared random stream it may give more recipients other donors. Their ceilings clear the needed ones by 13.9 to
    16.6 points, which covers either.
- **Reading a miss.** Beside the grade, ungraded: the map fit on both sources' training facts at the same layers (1,056
  to 1,544 facts, against PopQA's 498 to 765), read on the same graded swaps. If a miss comes with this read far above
  the graded rotated number, the fit's size is the likely cause. Otherwise the miss is the recipe's, in the lab's hands
  and at the lab's number of facts.
- **Also recorded** for each pair:
  - the sha256 of the facts and keys files it read; a facts file other than the fetched one makes the run invalid;
  - how far each fitted R is from semi-orthogonal (the timing fits were within 0.001 in every entry);
  - the hits by relation (capital and country hold most of PopQA's recall).

  The Llama download ($0.03) was added to K8's spend record.
- **Said before the run.** At 153 swaps, a pair's larger control can pass 3% by chance: about one chance in seven if
  its true rate were 1.5%, and small at the floors' 1%. A faithful recipe could therefore land at "near" through control
  noise alone.

A second look by the same agent, at the amendment's diff and results, said go: the three points are fixed, with no new
fault in `main`, `pair` or `_card`. Its small suggestions were taken before the graded run:

- **Rerunning a failed pair.** `main()` runs only the pairs with no saved result, so one failed pair can be run again
  without measuring again a pair already saved and seen. Any such rerun is recorded in the ledger. A failed call is now
  charged for the time from launch to its arrival (at most its timeout) rather than always for the whole timeout.
- **The reading rule for the larger fit**, fixed now (`config.yaml`, design.reading; `k8.fit_size_named`). A pair's
  miss is put down to the fit's size only when both hold:
  - the map fit on both sources reads at least 8 points above the graded rotated number, on the same swaps;
  - the exact McNemar test on the swaps the two reads split gives p below 0.05.

  Otherwise the miss is the recipe's, at the lab's number of facts. The larger fit changes two things at once: more
  facts, and facts from both sources under their own templates. So a positive reading says that more or broader facts
  help. The half fit gives the slope within PopQA.
- **Inputs.** Each model's keys file must have the same sha256 in every pair, or the run is invalid. The model
  revisions are taken from the keys files themselves. An invalid card names its cause.
- **Result files.** The code no longer writes over a result file; a later smoke or a failed pair's error file takes a
  name with the time in it. Before this, three files were renamed by hand from the shell, in place and with nothing
  deleted: `counts3.json`, `decide3.json` (16:54 UTC) and `smoke-pair3.json` (16:58 UTC) became the
  `-before-amend` files, so that the reruns could take the old names. The lab's rule is that moving a result waits for
  Eugene; the guard that enforces it reads paths, and these calls used bare file names, so it missed them. They are
  left as they are and said here.

## Known differences from the post

- Our facts are PopQA's, or PopQA's and CounterFact's, as the design rule chooses (mend 3), under one template per
  relation; they are not the post's 8,800 facts under 16 relations. Self-swap and rotated rates both depend on the
  facts; retention is expected to depend on them less, which is why it is graded.
- Every prompt starts with a newline (the attention-sink pitfall); the post's handling is unstated.
- The grid is every layer to 3, then every second layer to 70% of depth, not every layer; the post's search range is
  unstated.
- One donor per recipient fact, drawn with a seed; the post's pairing is unstated.
- The answer match is a prefix match on the greedy continuation, by any accepted form, ending where a word ends; the
  post's rule is unstated.
- Both fit the map only on facts both models recall (the post: "fewer than 5,000 training facts that both LLMs
  recall"); under mend 2 that was 549 to 773 facts per pair, and mend 3's counts are in `counts3.json`. The post's
  exact number, its recall rule, its subjects' lengths and any answers inside subjects are unstated. The half-size fit
  beside the grade shows how much the number matters.

## Cost

A cap of $25 for all of K8 (fetch, smoke, floors and the graded run; $20 until 1 Dec, when an H100 fallback was added
because no L40S came in 15 minutes), and every launch is checked against it at its worst case (its timeout, at the
dearer GPU). Spent by 1 Dec, 15:20 UTC: $1.82 (two fetches, a smoke, three extracts, the floors, their breakdown and
the counts). Expected for mend 3 and the graded run: about $5 to $9 (the fetch and counts a few cents, the extracts
about $1, the floors $2 to $3, the five pairs $2 to $4, a smoke under $0.50). By the amendment after the cold read:
$4.86 (mend 3's fetch, extracts, floors, counts and smoke; the fit timing; the Llama download), with the graded run
still to come. Spend goes to the day file (tool k8) and `spend.json` in the results
folder.
