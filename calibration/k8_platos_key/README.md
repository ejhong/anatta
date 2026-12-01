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
| The facts | CounterFact (Meng et al. 2022, ROME), `counterfact.json` from rome.baulab.info, 45,108,470 bytes (approved by Eugene on 1 Dec 2026); only its requested rewrites' true facts are used |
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
  the same for every pair. Since mend 2 (below), no fact whose answer is inside its subject is used anywhere.
- **Recall and keys** (`extract`, one model at a time). Each prompt runs greedily (bfloat16, left-padded batches of 64,
  up to the longest answer plus 2 tokens). A fact is recalled when the continuation starts with the answer, once
  leading space and one leading article (a, an, the) are stripped from both ("The occupation of X is" → "a
  politician" counts for "politician"). During the prompt's pass, hooks on the grid's blocks take the hidden state at
  the subject's last token (layer l is the output of block l). The grid: layers 1 to 3, then every second layer up to
  70% of the depth (the post's transfer peaks at 22 to 38%).
- **Floors** (`floor`, each unchanged model alone, before registration). On swaps among the model's own recalled
  training facts, at each grid layer: the self-swap, a key that carries nothing (the model's own keys turned by a
  random rotation about their mean) and the no-op. These check that the facts give a usable ceiling, a low chance
  rate and a working hook before anything is paid for; they use no map, no donor and no validation or test fact.
  Since mend 2, only facts with subjects of at most 3 tokens, as the graded swaps will be.
- **A pair** (`pair`, on the recipient). Facts both models recall. Training keys (at most 4,000) fit the map for each
  (donor layer, recipient layer) in the grid; 256 validation swaps score it. A swap takes a recipient fact and a donor
  fact of the same relation with a different answer, writes the mapped donor key into the recipient at the recipient
  subject's last token, and asks whether the recipient now gives the donor fact's answer. The best pair of layers on
  validation is then read on the test swaps (at most 1,500): the rotated key; the self-swap (the recipient's own key for
  the donor subject, at the same layer); a random rotation (the same means and scale); a rotation fit on shuffled pairs;
  and a no-op (the recipient's own key for its own subject written back), which must leave at least 97% of answers
  right or the run is read as nothing. Mutual 10-NN between the two models' validation keys picks a second pair of
  layers, read on the test swaps beside it. Since mend 2, the graded test swaps are among test facts whose subject
  takes at most 3 tokens in both models' tokenizers, while the fit and the layer choice use every length; read beside
  the grade, ungraded: the same five reads on test swaps of every length, and a map fit on a seeded half of the
  training facts.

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

The first draft (commit a9fc8d8, bands as now) used only templates that do not open with the subject, kept relations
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

## Known differences from the post

- Our facts are CounterFact's, one template per relation, not the post's 8,800 facts under 16 relations. Self-swap and
  rotated rates both depend on the facts; retention is expected to depend on them less, which is why it is graded.
- Every prompt starts with a newline (the attention-sink pitfall); the post's handling is unstated.
- The grid is every layer to 3, then every second layer to 70% of depth, not every layer; the post's search range is
  unstated.
- One donor per recipient fact, drawn with a seed; the post's pairing is unstated.
- The answer match is a prefix match on the greedy continuation; the post's rule is unstated.
- Both fit the map only on facts both models recall (the post: "fewer than 5,000 training facts that both LLMs
  recall"); here that is 549 to 773 facts per pair under mend 2. The post's exact number, its recall rule, its subjects'
  lengths and any answers inside subjects are unstated. The half-size fit beside the grade shows how much the number
  matters.

## Cost

A cap of $25 for all of K8 (fetch, smoke, floors and the graded run; $20 until 1 Dec, when an H100 fallback was added
because no L40S came in 15 minutes), and every launch is checked against it at its worst case (its timeout, at the
dearer GPU). Spent by 1 Dec, 15:20 UTC: $1.82 (two fetches, a smoke, three extracts, the floors, their breakdown and
the counts). Expected for the rest: about $3 to $6. Spend goes to the day file (tool k8) and `spend.json` in the results
folder.
