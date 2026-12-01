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

- **Facts.** For each CounterFact relation, the most frequent requested-rewrite template whose subject slot is not at
  the start (a relation with none is dropped). One fact per (relation, subject) under that template, its answer the
  record's true target; a subject seen with two different answers is dropped; a relation needs at least 10 distinct
  answers and keeps at most 600 facts (a seeded sample). The split is by the sha256 of the subject: 70% train, 10%
  validation, 20% test, the same for every pair.
- **Recall and keys** (`extract`, one model at a time). Each prompt runs greedily (bfloat16, left-padded batches of 64,
  up to the longest answer plus 2 tokens). A fact is recalled when the continuation, leading space stripped, starts
  with the answer. During the prompt's pass, hooks on the grid's blocks take the hidden state at the subject's last
  token (layer l is the output of block l). The grid: layers 1 to 3, then every second layer up to 70% of the depth
  (the post's transfer peaks at 22 to 38%).
- **A pair** (`pair`, on the recipient). Facts both models recall. Training keys (at most 4,000) fit the map for each
  (donor layer, recipient layer) in the grid; 256 validation swaps score it. A swap takes a recipient fact and a donor
  fact of the same relation with a different answer, writes the mapped donor key into the recipient at the recipient
  subject's last token, and asks whether the recipient now gives the donor fact's answer. The best pair of layers on
  validation is then read on the test swaps (at most 1,500): the rotated key; the self-swap (the recipient's own key for
  the donor subject, at the same layer); a random rotation (the same means and scale); a rotation fit on shuffled pairs;
  and a no-op (the recipient's own key for its own subject written back), which must leave at least 97% of answers
  right or the run is read as nothing. Mutual 10-NN between the two models' validation keys picks a second pair of
  layers, read on the test swaps beside it.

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

## Known differences from the post

- Our facts are CounterFact's, one template per relation, not the post's 8,800 facts under 16 relations. Self-swap and
  rotated rates both depend on the facts; retention is expected to depend on them less, which is why it is graded.
- Templates that open with the subject are never used (the attention-sink pitfall); the post's handling is unstated.
- The grid is every layer to 3, then every second layer to 70% of depth, not every layer; the post's search range is
  unstated.
- One donor per recipient fact, drawn with a seed; the post's pairing is unstated.
- The answer match is a prefix match on the greedy continuation; the post's rule is unstated.

## Cost

A cap of $20 for all of K8 (fetch, smoke and the graded run), and every launch is checked against it at its worst case
(its timeout). Expected: about $5 to $8 on L40S. Spend goes to the day file (tool k8) and `spend.json` in the results
folder.
