# Blinded design check · Witness 02 · 14 December 2026

Claude Opus 5.5 via a fresh Claude Code session. The authorized packet contained
only witness.py, bindings.py, test_bindings.py, repeat.py, test_repeat.py,
paired.py and export.py from lab/explore/witness. File hashes were checked against
the saved packet and the code at 082ba59 or, for the relocated tests, 6a560d2.
Tools were disabled. No replies, outcomes, prior interpretation or other files
were supplied. This review covers the design and scoring of pilot 02 only.
See the lab ledger for the subsequent checks. Verbatim report follows.

# Design review: Witness 02 pilot (bindings.py) and Ministral repeat (repeat.py)

## Core identifiability: does the color swap force use of the prior turn?

**Yes, for the unsigned and signed modes.** Within each pair, the following are held fixed: the first user turn, the final user turn, the stories, the role and the query (bindings.py:42–57, 71–74). Only the color token in the supplied assistant turn changes. The correct courier then flips across the two members (test_bindings.py:17–23). repeat.py:113–119 asserts a single-token difference for Ministral.

The pair scoring requires both members to be correct (bindings.py:105–113; repeat.py:54, 65–68). So a model that ignores the assistant turn, copies the signed name, or always picks the speaker can get at most one member right. **These are QA checks of the manipulation, not evidence for any hypothesis.**

Two limits remain:
- **Two operations are measured jointly.** Each pair mixes one item answerable from the entry and one that needs exclusion from the header premise. A pair failure cannot separate "did not read the turn" from "could not do the exclusion."
- **Context use is not authorship.** "Uses the prior turn" means the color token conditions the answer. It does not show authorship or self-attribution. The assistant turn is supplied by the experimenter (bindings.py:51–56), and the transcript mode has no prior turn at all.

## Blockers

**B1. The signed-minus-unsigned contrast is confounded (bindings.py:54; repeat.py:3).**
- The prefix adds three things at once: the answer-relevant name token, extra length, and the dash format used in the transcript mode.
- There is no control that adds a non-name prefix of matched form, or the name outside an authorship position.
- *Evidence against:* the paired metric blocks pure name-copying, as noted above.
- *Correction:* add a format- and length-matched unsigned prefix. Optionally add a name mention without authorship. Otherwise scope the claim to "this name prefix."

**B2. Invalid replies are scored as wrong, so output format can drive the contrast (bindings.py:97–98; repeat.py:53).**
- The signed format may change how the model phrases its answer (e.g., echoing the dash style). Within 8 tokens this produces invalid or truncated replies.
- The normalizer only strips whitespace, a trailing period and case (witness.py:70–71). Bold markers, quotes or trailing words count as wrong.
- *Correction:* pre-register valid and truncated rates by mode × role. Report the contrast conditional on valid pairs, plus a lenient-normalizer sensitivity analysis, without changing the primary metric.

**B3. The pilot has no gate for interpreting a null (bindings.py:123–126).**
- repeat.py:78 requires a reference and validity gate; bindings.py does not. Near-ceiling unsigned accuracy would make the 10 pp threshold unreachable.
- The transcript reference is not matched to the test modes:
  - it shows both entries, so no exclusion is needed;
  - the header moves into the final turn (bindings.py:49);
  - the line order depends on role (bindings.py:47);
  - there is no color-swap control (test_bindings.py:18).
- So passing the reference shows the easier task is feasible. It does not license a null on the harder one.
- *Correction:* add a ceiling and floor rule for unsigned accuracy. Describe the transcript as a feasibility check, not a matched control.

**B4. The role factor is confounded with instruction wording (bindings.py:52).**
- Self versus peer is carried only by two different user phrasings. A role-split result therefore reflects wording as well as role.
- *Correction:* report by-source results (bindings.py:122) descriptively only, or add a paraphrase of each wording.

## Corrections and minor points

- **Docstring ambiguity.** "Paired accuracy" (bindings.py:3) is actually the rate at which both members of a pair are correct, out of 4 pairs per story per mode. State this in the docstring and in any report.
- **Default system prompts.** The chat templates may inject a default system prompt. Qwen2.5's template does when no system message is present, which conflicts with the in-user persona. This applies equally to all modes, so the contrast is not biased, but it affects the identity task and role semantics. Record the rendered template; repeat.py:122 already hashes it, so mirror that in bindings.py.
- **No token-difference check for Qwen.** bindings.py lacks repeat.py's check (repeat.py:116–119). Add it.
- **Ministral API assumptions (repeat.py:114, 132).** Accessing `.input_ids` on the chat-template output depends on the transformers return type. A missing pad token would also cause failure. Both should fail loudly, not silently, but confirm before the controls run.
- **Batch padding noise.** Left padding with shuffled batching on Metal can perturb greedy outputs, and pair members land in different batches. This adds unbiased noise. Note it, or fix batch composition by pair.
- **Repeat is not independent replication.**
  - It is run after seeing Qwen (repeat.py:1).
  - It uses the same 40 story seeds (repeat.py:27).
  - It runs only the courier task.
  - Call it a cross-model consistency check on identical items. It replicates over models, not stories.
- **Bootstrap.** The story-cluster percentile interval with 40 clusters (bindings.py:77–81; repeat.py:75–77) is appropriately labeled descriptive. With quarter-step differences it will be coarse. Report the count of stories where the difference is positive, negative and zero.
- **Scorer cross-checks are QA.** paired.py:24–31 checks that two scorers agree. They share the case generator and the answer-derivation logic is partly parallel (repeat.py:39–51 vs test_bindings.py:26–50). Agreement checks the arithmetic, not the construct.
- **Missing smoke file.** repeat.py:97 checksums the smoke file without an existence check. It fails with a missing-file error rather than the intended message. This is cosmetic.
- **Unvalidated threshold.** The 10 pp threshold and the "interesting" flags are exploratory decision rules. No power or minimal-effect rationale is given.

## Claims permitted regardless of sign

The following are permitted, for these two pinned checkpoints, this template, greedy decoding and these 40 generated stories with experimenter-supplied assistant turns:
- whether prefixing the transcribed entry with a name changed the rate of correct answers on both members of a color-swapped pair, with the story-cluster interval;
- descriptive tables per mode, role and task, including validity and truncation.

The following are not permitted:
- self-knowledge, memory of own actions, or authorship attribution as a mechanism;
- generalization beyond the single-name prefix format;
- interpreting the role contrast as self versus peer, given B4;
- interpreting a Qwen null without the B3 gate;
- treating the Ministral result as independent replication.
