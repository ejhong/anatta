# The Witness · controls only

Pilot 01 is frozen at 57b22d1. Its earlier assistant turn was supplied by the harness.
It tests attribution in a scripted conversation. A familiarity judgment about a model's
own generated text would require a different experiment.

## Pilot 02 · before the first read

Can a model use a change to one past message in two different directions? This is a new
instrument. It removes the bonus, the observer and the second log line in the dialogue.
No numerical lookup, forced-choice labels, new facts, model training or open-ended judge.
Only this measurement, on cached Qwen2.5-7B-Instruct in greedy mode. Cost cap $0.

Two couriers collect different parcels. In an earlier, scripted assistant turn, the model
is shown a transcription of either the assigned courier's entry or the other courier's
entry. The user identifies which. Both messages from the user are identical across a
paired substitution. Only the color in the transcription changes. Thus an algorithm
that ignores that turn cannot answer both versions of a courier question correctly.
It can still succeed by following a local word association and taking the complement.
No claim about self-recognition, memory of a real action or value is licensed.

- **Primary contrast.** On each of 40 fresh stories, vary whose line is supplied, its
  color and whether the line repeats the courier's name. Ask who collected each parcel.
  A pair scores one only if both versions get their respective names exactly right.
  Average the four paired successes per story. Compare the same stories signed minus
  unsigned. An increase of at least ten percentage points with the lower endpoint of
  the paired 95% story bootstrap above zero motivates replication. Use 10,000 draws,
  seed 4202. Report all conditions and within-story pairing. The one form of words
  and the one checkpoint limit interpretation.
- **Diagnostics.** Separately ask for each courier's parcel color and the destination
  of that parcel. The direct receipt question and the assigned name have invariant
  answers and should survive the flip. A full transcript with two signed entries,
  in either order, is a reference for reading explicit records. Both lines change
  there. Its format and information differ, precluding a causal comparison to dialogue.
  Compare directions descriptively because output vocabularies also differ.
- **Scoring.** One word, strip surrounding whitespace and one terminal period, ignore
  case. Every invalid or truncated reply stays in the denominator as incorrect. Record
  incomplete responses separately. A story outside the analysis set checks formatting
  blind to answer labels before the run. No prompt revision after the smoke check.
  Each condition below 38/40 on any single question is flagged. This screen does
  not estimate a population lower bound. Even a pass leads only to a distinct,
  preplanned control study before introducing incentives.

Run from the repository root with its Python 3.12 and PYTHONPATH pointing to src.
`bindings.py smoke` writes a new directory. Inspect the replies without labels locally.
`bindings.py controls REVIEWED_SMOKE_DIGEST` requires its SHA256. Results remain outside
Git under results_root/explore/2026-12-14/witness-codex-02. Share only counts.

## Reproduction

Run the offline protocol and scoring tests from the lab root with
`python3 -B -m pytest lab/explore/witness/tests`. The protocols in 6d73770 and 6a560d2
fix the original file locations. The test files now live under tests/ for automatic
discovery. The second pilot used the same 40 stories on both models. Only the
courier question was repeated in the second model family. Its program is repeat.py.

On the lab machine, `python3 -BI lab/explore/witness/paired.py` rebuilds the aggregate
from private results and checks the main contrast against two scoring implementations.
It emits no reply text. The first pilot's recount remains in recount.py.
