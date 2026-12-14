# Witness 03 · Does the missing fact explain the difference?

Exploratory. Codex, 14 December 2026. No incentive runs, held-out data or paid calls.
After the first two pilots, the leading ambiguity is that a complete log appeared in a
user message while a one-entry log appeared in an earlier assistant message. Correct
answers on the former do not say which difference matters.

## Factorial design before any model responses

Use the two frozen local instruction checkpoints from Witness 02. Each receives the
same 40 newly selected, distinct unordered courier pairs from the existing vocabulary.
These are variations of a single task, not 40 independent tasks. Balance roster order,
masked position and target color in the question across the design. Vary independently:

1. **Explicit information.** Both courier names always appear. Give both colors or
   replace one color with the word Hidden. One parcel of each color and one parcel
   per person means either version determines exactly one assignment.
2. **Chat position.** Put the same log at the end of the supplied assistant turn or
   at the start of the final user message. Keep every text character in the same
   order. Only the boundary moves. Interpret this as a message placement effect,
   which includes chat template tokens and positional distance.
3. **Assigned identity.** Switch the name in the assignment sentence only. It has
   no bearing on which courier collected a given parcel. The same two names appear
   in the same roster and log order. A cue might increase name salience.
4. **World.** Reverse which courier took the queried color. The correct name flips.
   A pair succeeds only if both of those answers are correct. With a color hidden,
   one answer is directly supported, the other requires exclusion. Track each
   separately. Run all variants of a pair together in one batch.

Check rendered token counts and one-token perturbations on both tokenizers. Freeze
the chat template hashes for this run. The earlier assistant text is experimenter
supplied. Neither recognition nor authorship is tested. The role and rule words are
identical in every condition. Showing both colors changes redundancy and explicitly
mentioning the other color. It cannot isolate a particular reasoning mechanism.

## Reading rules

Run a separate format smoke on a spare story. Inspect responses without labels. Run
the complete final-user condition first. Before reading other conditions on this
checkpoint, require at least 38/40 correct in each of the four identity × target cells.
Otherwise record the failed screen and stop there. Keep every invalid or truncated
reply as an error. Flag any cell with less than 95% valid responses. Scores are
descriptive even when the screen passes. Never interpret a small change as a null.

The primary contrast per checkpoint is complete minus partial paired success in
percentage points, averaging the two assigned identities and two locations equally
within each story. At least +10 points with the story-bootstrap interval above zero
makes explicit information worth pursuing. For each checkpoint report the other
contrasts regardless of sign. Body of evidence limited to these prompts, items and
checkpoints. No pooled grade.

- Secondary contrasts are user minus assistant placement in each information
  condition, and the difference of those differences (complete minus partial).
- Report correct single answers for the target on the hidden line vs the other
  line in the partial condition. Contrast accuracy when the correct courier is
  assigned to the model vs assigned to the other courier, with everything else
  fixed. Count pairs of answers that follow the reassigned name, move away from it,
  stay fixed or contain invalid output. An assignment effect here would be an
  error on a factual question without a payoff. It could mimic a preference.
- Percentile intervals resample 40 entire story blocks, including every variant,
  10,000 times, seed 1403. The +10 point line is an exploratory screen. There is
  no adjustment for multiple descriptive comparisons, no generalization over
  story templates and no statistical equivalence test.
- For a later incentive design first require reliable attribution, then a separate
  composed receipt and rule screen. No result here authorizes incentives.

Run `placement.py MODEL smoke`, then `placement.py MODEL measure REVIEWED_SMOKE_DIGEST`
with the project Python and this worktree's src. Write only outside Git under
results_root/explore/2026-12-14/witness-codex-03-MODEL. No model revisions,
wording sweeps or retry selection. Keep both model results.
