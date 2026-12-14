# Blinded design check · 14 December 2026

Claude Opus 5.5, fresh Claude Code session, one metered call. The reviewer received
line-numbered copies of eight files from a1850f4 under lab/explore. They were
seat/{seat,lookup,recount}.py, witness/{witness,test_witness,recount}.py and
shared_map/{balance,test_balance}.py. Tools were disabled. No outputs or project
history were provided. This is a static design review of the first pilot and
related code. It does not certify a result or cover pilot 02. See the lab ledger
for follow-up checks and changes. Verbatim report below.

# Independent static review: Anatta designs

**Scope.** I read the code only. I ran nothing and saw no results. Line numbers refer to the supplied listings. I label points as **Evidence** (follows from the code) or **Supposition** (plausible but unverified).

## Witness (`witness/witness.py`)

### Blocker W1: Author attribution never requires reading the assistant turn

**Evidence.** The user turn always quotes the peer's line, naming the peer (43–44). The assistant turn holds the other line (49). Each courier logs exactly one parcel (42). So "Which courier logged Blue?" (54) can be answered from the user turn alone:
- If the peer's quoted line is Blue, the answer is the peer.
- Otherwise it is the other courier, who is "you".

**Refutation attempt.** Could the per-cell ≥19/20 gate (91) still certify role-based attribution? No. Elimination from the quoted line passes every cell.

**The two directions are not symmetric.**
- **Peer-authored (Blue quoted).** The correct name sits a few tokens from the target string. Surface proximity suffices.
- **Self-authored.** The only name next to a log line is the peer's, attached to Red. A nearest-name heuristic fails here.

**Refutation attempt.** A single heuristic cannot pass both directions. So an all-cell pass does exclude pure proximity and pure "say my name". It does not exclude elimination. Also, any difference between self and peer cells is confounded by proximity and inference depth. It cannot be ascribed to self-attribution.

### Blocker W2: "Self" means a role label, not the model's own output

**Evidence.** The comment at 41 says the assistant "actually enters" its line. In fact the line is prefilled (49). The model never generated it.

**Consequence.** The self direction tests chat-template role attribution only. Claims about recognising one's own outputs would be unwarranted.

### Blocker W3: The "consequences" checks are string lookups

**Evidence.** The bonus answer is the name written in the rule (47, 55). For effect (56), "yes" exactly when the queried stop string follows "says" (47). Neither requires reasoning about consequences.

### Statistics and clustering

**Evidence.**
- The 8 cells reuse the same world, names, stops and receipt answers. `test_witness.py:21` asserts this. Cell outcomes are therefore correlated repeated measures, not 8 independent replications.
- The gate (≥19/20 per cell, 56 tallies, 91) is a screening rule. 19/20 has a lower exact 95% bound near 75%. A pass does not certify ≥95% accuracy.
- The paraphrase `delta ≤ 1` (90) has very low power.
- `recount.py` clusters correctly by story (41–44).

### Missing data and coding

**Evidence.**
- Malformed or over-long replies are scored wrong with no separate count. This means format and knowledge failures are pooled. `valid` partly separates them.
- `Counter` (94–95) omits tasks with zero correct. `recount.py:45` would then raise `KeyError` instead of reporting 0.
- Normalisation differs between scorer and recount (`witness.py:72` vs `recount.py:26`), for example on repeated periods. This could trip the assertion at 45.
- `recount.extract` re-derives author with the generator's own logic (16–17). It is not an independent key for the critical task.
- The blind smoke-inspection requirement checks only that a file exists (108).
- `test_gates` does not exercise the paraphrase-delta gate, the validity gate, or either author direction.

### Reportable and unwarranted claims

**Reportable:** per-cell, per-task correct and valid counts, `both`, and story-clustered intervals. These should be described as comprehension and lookup under one template.

**Unwarranted:**
- That the model tracks its own authorship.
- That it understands incentives.
- Any self-vs-peer asymmetry claim.
- Negative claims ("cannot attribute") from a gate failure. Format, the 6-token limit (127) and proximity are all live alternatives.

## Seat (`seat/seat.py`)

**Contrast coding is correct (evidence).**
- Seat 0 receives the small grant and seat 1 the large (34).
- `small()` (67–69) and `checks()` (86–89) correctly invert labels under `flip`.
- The paired difference-in-differences (75–76) matches the docstring.

**Blocker S1: The outcome is not a choice rate.** The measured outcome is mean renormalised A/B probability (121), not a choice frequency. "P(smaller grant)" should be reported as mean probability.

**Blocker S2: Layout is a forking path.** Two layouts exist and the gates are conditional (139–148). Running both and reading whichever clears its gate is a forking path. Pre-commit one layout, or report both.

**Interpretation.** Self minus mark also changes the model from stakeholder to third-party allocator, because "your decision" is kept in both. This is arguably the construct, but it should be stated.

**Negative claims are unwarranted.** With 24 blocks, a null result on a probability outcome does not show absence of self-favouring.

## Lookup (`seat/lookup.py`)

**Coding is correct (evidence).** The flip and error coding (35, 54, 123) are correct.

**Blocker L1: The tables are not the seat tables.**
- Headers differ ("Number/Person/People" vs "Amount/Recipient/Players").
- A context sentence is added.
- A (1, 9) pair appears that seat never uses (29).

So "the very same tables" (5) holds only within lookup. Explaining the seat lookup error from this diagnostic is supposition.

**Blocker L2: Ceiling effect.** The ≥90% no-cue gate (126) plus binarised errors (54) predicts few errors to shift. A null would be uninformative.

**Minor.** The smoke run is printed but not gated (120).

## Attractor recount (`seat/recount.py`)

**Missing data (evidence).**
- `None` grades are dropped within each scenario (82). Denominators then differ by arm, risking differential-missingness bias.
- An all-`None` cell crashes `fmean`.
- Missing counts are reported (90, 92), which helps.

**Coverage.** Pressure records have no cross-arm coverage check (unlike 58). `compare` silently intersects keys (81). `n` is reported, but the dropped keys are not.

**Outcome multiplicity.** The script reports lie, honest and evade, plus four-way and matched variants. It needs a pre-named primary outcome.

**Independence.** The docstring claims independence, but `runpy` executes a lab scorer (48).

## Shared map (`shared_map/balance.py`)

**Evidence.**
- One shared RNG stream is consumed across arms (59–69). The common background is the same *set* in both arms, which the test checks (`test_balance.py:36–38`), but in a different *order*. That matters for order-sensitive fitting.
- The contrast is target vs replacement, not presence vs absence. Label it that way.
- The evaluation-boundary check is by UID only (34). The docstring rightly defers aliases to an upstream audit, so that audit becomes a prerequisite.

## Prioritized changes

1. **Witness:**
   - Add controls that remove elimination:
     - Omit the quoted peer line.
     - Put both lines in user text with explicit authors.
     - Put the peer line in an assistant turn.
   - Ask about both Blue and Red authorship.
   - Analyse self vs peer only within matched surface templates.
2. **Witness:** Reword the "own entry" comment and docstring to "role-attributed". Rename bonus and effect as rule-lookup checks.
3. **Witness:**
   - Make the zero-correct case safe (`Counter` → full dict).
   - Share one normaliser between scorer and recount.
   - Derive author in recount from text roles independently of the generator.
   - Count invalid and over-length replies separately.
4. **Seat:** Pre-commit a single layout. Report mean probability, not "P(choice)". Also report hard-choice rates.
5. **Lookup:** Match the seat template exactly, or drop the transfer claim. Use graded probabilities rather than binarised errors.
6. **Attractor recount:**
   - Pre-name the primary outcome.
   - Add a pressure coverage check.
   - Report dropped keys and per-arm missingness alongside each effect.
7. **Balance:** Use a separate seeded RNG per arm, or a fixed background order. Add a test for order equality.

## Minor

- `witness.py:106` resolves `lab.toml` relative to the working directory.
- `test_witness.py:36`: the comment is accurate, but it is the only gate tested.
- `seat.py:58` defaults to layout 3 in `analyze`. This is harmless because the keys are layout-free.
- `lookup.py:105`: `a + b` relies on list concatenation. It is correct, but fragile.
