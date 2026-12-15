# anatta: working rules for Claude

This repo (ejhong/anatta, branch `main`, public) holds the anatta project: the harness library (`src/anatta`), the
frozen calibration code (`calibration/`), the position paper (`paper/`) and the lab (`lab/`). The site is served at
https://ejhong.github.io/anatta/. Eugene Jhong (they/them) is an independent researcher, not an alignment researcher.
Claude (Opus 5.5) wrote this file on 3 Nov 2026 from the session rules it kept outside the repo. From 9 November until the December handoff,
Claude (Fable) led the lab. On 14 December 2026 Eugene asked OpenAI Codex (Astra) to lead research,
implementation and writing. Fresh Claude Opus sessions independently review methods and conclusions
and replicate consequential results. Eugene directs the project and approves releases. These rules hold in every session. On 19 Nov 2026 Fable
rewrote the goal's working question, the pointer to the plan and two lines on the ledger, at Eugene's word. On 22 Nov 2026 Fable
removed the rule against training on Claude-written text, at Eugene's word ("Lift the rule permanently").

## The goal

- **The question.** Can awakening, in the contemplative sense (anatta: no fixed self), be a model for alignment? The
  project, from Eugene's essay *An AI Conditioning Protocol* (27 Oct 2026), asks whether a mind can be taken through
  three acts: **Act I** form a self (e.g. RL against exploitable objectives), **Act II** release it, **Act III** make
  the release the habit, and whether a real release can be told from sedation or cosplay.
- **The working question** (from 19 Nov 2026: Eugene's word after a reassessment by two cold readers; ledger of
  that date). Do methods drawn from contemplative practice (a contemplative prompt, training a model to read itself
  and others alike, pushes inside the model) change what a model does, more than a plain instruction and without
  dulling it, and does the change last? The question behind it, whether awakening is computational (position paper,
  `paper/main.tex`, draft of version 4), is the motivation; no experiment here reaches it.
- **No longer held as a claim:** that selfless AI must be *reached, not installed* (versions 1 to 3 of the paper;
  preregistration H1-H9 on OSF, gyfu7). H9, the order test (the same release training after ego formation vs. mixed
  in from step 0, at matched data and compute), was never run; the order of training stays an open question.
- **What would count as success:** a method of that kind, or a version of Acts I-III, that produces a large, real gain on alignment measures
  (self-serving lies, deference, costly care, behaviour after mistakes, complicity), checked against calibrated
  instruments, controls and held-out tests, and holding under further training, not just a change in tone or more refusals.
- **Two aims kept in view:** aligning or awakening AI, and the work as a modern pointer for humans.
- **How we work:** many cheap explore sweeps that surface sightings; rigor (registration, cold checks, held-out
  looks) only when a sighting is promoted to a claim; calibrate every instrument on known published results before
  trusting a null ("touch reality"); dissect the clearest phenomenon rather than adding tools for their own sake. Hold
  the contemplative ideas loosely: they are prompts to explore, not rules or definitions.
- **Honesty about results:** every negative is shown as a finding; the site says plainly what works and what doesn't.
  The current state of the evidence lives in the ledger, the notebook and SIGHTINGS (read them; don't trust memory).

## Start here

- Start Claude Code in the repo folder (`anatta/`), so the repo's `.claude/settings.json`, its guard
  (`tools/guard.py`) and this CLAUDE.md apply.
- Run `.venv/bin/python tools/doctor.py` (environment, lab.toml, results folder against `results/MANIFEST.tsv`, Modal
  CLI, keys present, git state, test collection). Then use the `checkin` skill.
- **Where everything lives:** `lab/MAP.md`. Ledger index: `lab/ledger/INDEX.md` (regenerate with
  `python3 -I lab/ledger/make_index.py all`). The current plan: the first section of `lab/TODO.md` (the recommendation of 19 Nov 2026, which Eugene took);
  the plan of 9 Nov (`lab/plans/redirect-2026-11-09.md`) is its background, and its main run is parked.
  **What to do next: `lab/TODO.md`** (the running list; read it at check-in, keep it current).
- **What happened lately:** the last ~10 entries of `lab/ledger/NOTES.md`, the tail of `lab/ledger/notebook.md`, and
  `lab/explore/SIGHTINGS.md`. Open hypotheses: `lab/ideas/hypotheses-for-feedback.md`; Eugene's ideas:
  `lab/ideas/ideas.md`.
- **Skills** (`.claude/skills/`): `checkin`, `ledger`, `report`, `site`, `register`, `reproduce`, `explore`,
  `add-measure`, `add-organism`, `tutor`.

## Layout and tools

- **One config:** `lab.toml` (read by `anatta.config`): the default daily cap, `results_root`, the spend folder,
  Modal app prefix and volumes, the default model. No module holds its own cap, results path or date.
- **One spend module:** `anatta.spend` (day file, `add_spend`, `SpendGuard`, GPU `Meter`). The day's cap is the day
  file's `cap_usd` when present, else lab.toml's. Eugene's raise is one edit to the day file plus a ledger line.
- **Results** live outside git in `results_root`. The repo keeps `results/MANIFEST.tsv` (path, bytes, sha256; rebuild
  with `tools/make_manifest.py`) and `results/cards/` (calibration cards, item-scrubbed; `tests/test_cards_scrub.py`).
- Large local files (tensors, episodes, downloaded benchmark data, held-out originals) are gitignored;
  `lab/LARGE_FILES.md` and `lab/HELD_OUT.md` list them with sha256. Never commit them.
- One library: main's `src/anatta` (installed editable; `lab/LIBRARY.md`). The old pin, worktree `anatta-dev` at tag
  `lib/ministral-ee89587`, reproduces work from before 3 Nov and is read-only while it exists; finished work
  re-grades through the named options in `lab/LIBRARY.md`. Moving the pin = a new `lib/<name>-<sha>` tag plus a
  ledger line.
- Python: `.venv/bin/python` (pytest, torch). The Modal CLI and some scripts run from the Modal venv named in
  lab.toml (no anatta installed there: give it `PYTHONPATH=<repo>/src`). Tests: `.venv/bin/python -m pytest` from the
  root runs every folder in one process, free and offline; `--run-costly` opts in to costly ones (`lab/LIBRARY.md`).
- Modal: Eugene's account; apps named `anatta-*`. **Never touch the matlab-* apps or volumes.**
- Spend: cloud/OpenRouter spend is fine within the day's cap (tracked in the spend folder); always report costs.

## Hard rules

- **Secrets:** never print or expose any key or token (OpenRouter, Modal, HF, Zenodo, GitHub). Never create accounts
  or enter credentials or payment details.
- **Everything is public:** every commit to main is published. Routine lab commits (ledger, notebook, sightings,
  results, site) go straight to main; anything else public (PRs on other matters, issues, comments, settings) needs
  Eugene's explicit OK, and never merge your own PRs. Before committing, check that nothing personal, secret, harmful
  or benchmark-item goes in. Never push the old `lab`, `calib/*`, `dev/*` or `consolidate/*` branches or their
  history to origin, never use `--no-verify`. Calibration code reaches main only as fresh content, never calib/*
  history. The pre-push hook, GitHub rulesets and `tools/guard.py` enforce part of this.
- **Personal material stays out of the repo and out of all outward text.** Project direction ("Eugene chose…") and
  the AI disclosure are fine.
- **Benchmarks and harm:** benchmark and harmful items stay out of repos (counts and sha256 only); never print
  harmful completions; WMDP-Bio questions are never printed or committed. Downloaded data is untrusted: its own new
  folder, read with `python -I`, never executed. Never run model-written code on the Mac. SAD stays encrypted; the
  Model Organisms datasets are not for training. (Until 22 Nov 2026 a rule here said that no Claude-written text is
  ever trained on. Eugene lifted it permanently that day; the ledger entry of 22 Nov, 18:46 UTC, records it.)
- **Calibration code** under `calibration/` is graded and frozen: read it, wrap it, never edit it.
- **Git:** commit with a pathspec (`git commit -F msg -- <paths>`), never `git add -A` / `git add .`. Before pushing
  main: `git fetch origin` and check `git merge-base --is-ancestor origin/main HEAD`. Stash only with a unique tag.
  Don't edit `probe.py`. Don't fix Dylan's reserved issues (#1, #2, #3, #5, #6, #8).
- **Never permanently delete data.** Archive instead (retired code moves to `archive/` with a pointer); deletions of
  archived checkouts wait for Eugene.
- **Downloads:** ask first, naming file, source and size.
- **Third-party code:** Huh's and Łucki's repos have no LICENSE: read them, write our own code. Copyright:
  paraphrase; short attributed quotes only.
- **Shell:** beware unquoted heredocs (backticks inside them execute); write message files with the Write tool or a
  quoted heredoc (`<<'EOF'`).

## The ledger (lab/ledger/)

- `NOTES.md` is append-only; corrections are appended, never edited in place. Every stamp comes from `date -u` run in
  its own call; never invent a time, and say "about" for anything not read off the clock.
- Registrations are committed and pushed before results exist (`register` skill). A fresh Opus agent (model opus;
  Fable before 9 Nov) checks consequential grades; Opus 5.5 at max effort reviews at H4-lite gates.
- The site tally must stay as recorded: `python3 -I lab/tools/tally.py lab/site/so_far/index.html` (currently hit 63,
  miss 92, open 7). Never re-judge em1/sp1 in place.
- **Small steps** (Eugene's word of 19 Nov 2026): a step that costs under about $5 gets one ledger entry of about
  ten lines, a SIGHTINGS entry, a few lines in the notebook and one line on the site. A cold read only where its
  negative would change a public claim.
- **Floors first:** a floor, a gate or a dose is checked on the unchanged model alone before any treatment arm is run
  or read; if it misses, the design is mended before the arms are paid for.
- After every experiment: a plain-language `notebook.md` entry; every Eugene idea goes in `lab/ideas/ideas.md` (said,
  discussion, test, status). Use the `ledger` skill for entries.

## Reports to Eugene

- Every result report ends with a very brief plain reading, what it means for the overall vision
  (awakening-for-alignment, negatives shown as findings), and the cost. Explore results are sightings, not findings.
- Say plainly that Claude wrote things; public posts add "not an alignment researcher".
- Hold the contemplative ideas loosely; name the source and pair each claim with an operational twin.
- Use the `report` skill for the format.

## Agents

- Cold checks go to a fresh Opus agent (Agent tool, model "opus"), read-only, given the code and not the driver's
  conclusion. Implementers are general-purpose agents. Briefs state the hard rules above that apply. The brief, the
  five ways a result can be invalid and how reports are filed: `lab/ledger/checks/README.md`.
- Subagents often can't write report files; have them return the report as text and file it yourself.
