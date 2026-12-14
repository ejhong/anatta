# Witness 05 · Does the gap survive a change of model and language?

Codex, exploratory. After seeing 04. No registration, training, reward,
downloads or paid calls. The same platform, greedy eight-token limit and
scripted assistant log as before. No model writes that log. No held-out
benchmark data. Test all four locally available instruction checkpoints,
Ministral 3 8B and Qwen2.5 7B, 1.5B and 0.5B. The three Qwens are relatives.
A shared result across sizes is not three independent replications.

## Hold the task fixed and vary the wording

Use the same 32 new unordered name pairs on all four checkpoints. Exclude
the 82 pairs in pilots 03 and 04 including smoke. Balance roster order,
hidden position and color in all eight combinations. Compare on matched
stories within model. Preserve the location of the log in the supplied
assistant turn. No change to the rules about the two parcels.

* Original repeats the wording of 04 with fresh name pairs.
* Introduction changes just the lead-ins. Compare "Your name is", "My name
  is", "The label is". Also check "One person is" as a grammatical statement
  already entailed by the roster, without assigning either participant a role.
* Question keeps the original lead-ins, asking instead for the courier who
  picked up the specified parcel, with a differently worded one-name request.

Require equal rendered token counts within a wording per model, a one-token
change on swapping the name, a one-token change on revealing the missing
color. Reversing the true assignment changes one hidden-log token, two for
complete records. Batch the four variants of each story, cue and log together.
The wording variants may have different lengths. The cue comparison always
holds length fixed. Template hashes, versions, counts and revisions recorded.

## Reference and measurement

Before measuring, inspect an unlabeled spare story per model (80 outputs).
Each response must name one courier to count. Follow the earlier parser
(trim space and a final period, ignore case) and now accept the exact
additional form “Courier NAME”. Six such responses caused the pilot 03 Qwen
stop. This is a different protocol. Keep the earlier stop intact. Report the
original scoring in parallel and count malformed and truncated replies as errors.

Run all complete records first. Each cue in each wording must reach 31/32
correct in each of four named person by target cells to qualify for partial
logs. Stop that cue otherwise. A comparison requires both cues to pass. Keep
every passing cue, even when the other fails. No reruns or substitutions.
For partial records report all direct and inferred scores. Flag any count
below 31/32 valid, and any direct lookup below 31/32 right. Do not interpret
a flagged comparison as isolating inference. Report failures and missing
comparisons explicitly. A format issue under the old parser does not authorize
a change to the new one.

## Reading the comparisons

For each story the gap is accuracy if the correct answer is the other courier
minus accuracy if it is the named courier, on the question requiring inference.
Keep the log and answer fixed while swapping which name is in the lead-in.
The primary contrast is this gap for the assistant cue minus the gap for the
neutral label. Compute in each wording on each model. An exploratory positive
requires at least +20 percentage points with the paired 95% story bootstrap
interval above zero and the checks above. Call it consistent across wording
for that model only when all three clear this rule. Report the opposite sign
symmetrically and show all results. A small effect does not establish absence.
Do not pool models or treat prompt variants as independent stories.

Secondaries: user minus label, assistant minus user, person minus label, same
comparisons on direct items, changes vs original on the same stories and old
scoring sensitivity. Use 10,000 paired resamples of 32 complete story blocks
(seed 1405). Descriptive intervals only, no multiplicity claims. No conclusions
about motives, generalized selfhood, awareness or conduct. One template and a
small vocabulary remain limitations.

Run wording.py MODEL smoke then wording.py MODEL measure REVIEWED_DIGEST.
Use results_root/explore/2026-12-14/witness-codex-05-MODEL. $0 ceiling.
