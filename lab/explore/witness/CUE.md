# Witness 04 · Can repeating the name account for the gap?

Exploratory, after Witness 03. On Ministral all the errors in the preceding run
occurred when the color had to be inferred for the assigned name. That cross-tab
was retrospective. This follow-up fixes it as the outcome on 40 more name pairs
from the same vocabulary. Exclude all 41 pairs in the last run including smoke.
One template, one frozen model, no training, incentives, downloads or paid calls.

Keep the log in the supplied assistant message. In the user's introduction,
compare “You are [name].”, “Note: [name].” and “I am [name].” Every version
mentions the same name in the same position. The first and second form the
primary comparison. The third shifts the stated identity to the user.
Use the same two lines, one-to-one assignment, balanced hidden position, roster
and query color as in 03. Require exactly 614 tokens, two substitutions for the
phrase and one for the name. Group variants of each cue and story together.

Blind format smoke on a spare pair, 24 answers. Then run the complete record
first. Stop the entire comparison if any of 12 cue × cued name × correct name
cells has fewer than 38/40 correct. With a color hidden, keep invalid or
truncated responses as errors. Flag any direct or inferred cell below 38/40
valid. Do not change the wording, parser, cells or stopping rule after smoke.

For each cue the gap is accuracy when the *other* courier is correct minus
accuracy when the *cued* courier is correct. Hold the target and facts fixed
and switch only the name in the introduction. Primary contrast on inference
questions only is the gap for “You are” minus that for “Note”. At least +20
percentage points with the lower paired 95% story bootstrap limit above 0
would justify pursuing sensitivity to this wording beyond name repetition.
Report direct questions, the “I am” comparison and all changes in answer
direction as diagnostics. Use 10,000 draws over 40 whole stories, seed 1403.
No multiplicity correction, no equivalence claim and no promotion.

A name tag controls repetition, position and token count. The cues can change
attention, dialogue interpretation and salience. Even a large contrast cannot
identify a self representation, a preference, or a cause internal to the model.
Run cue.py smoke then cue.py measure REVIEWED_DIGEST with the shared lab Python.
Files stay under results_root/explore/2026-12-14/witness-codex-04-ministral.
