# Anatta · interactive edition

This candidate lives beside the complete lab archive. On the Codex branch the proposed GitHub
Pages workflow builds the edition, archived page and papers together. Publication from main is
separate from the local preview.
Build from the repository root with Python 3.11 or newer. No web framework, package installation,
credentials, server or model is needed for the preview.

```sh
python3 -I lab/site/atlas/build.py build/atlas
```

Open `build/atlas/index.html` in a browser. Keep the folder together. The landscape, typography,
four studies, essays, map and searchable library work offline. The archive uses local fallback fonts
and retains external source links except for the former private artifact URL. The new pages make no network requests. The sky diagram is a teaching example.
The results charts use recorded aggregates. Illustrations are procedural artwork.

## Editorial structure

- `page.html` and `edition.css` present the four selected results, with code in `studies.js` and `landscape.js`.
- `philosophy.html` follows a thought experiment through Orch OR, five possible accounts of
  awakening and the distinction between seeing and caring. Print the page for the illustrated essay.
  The controls and figures are in `book.js`, `plates.js` and `book.css`.
- `self.html` uses the earlier ten parts and their proposed binder. `map.html` separates an
  invented constellation from all 24 settings of the 11 December K8-both card. The builder
  exports aggregate counts, chance controls and the recorded grades to `map-counts.json`.
- `lab.html` opens with an index by research question. `library.py` imports the 43 public chapters,
  14 figures, 138 public ideas and 107 scorecard rows (162 calls) from the earlier edition.
  The original idea filtering still applies. Themes and model group labels are editorial aids.
  Counts come from the public sources. New items appear as New ideas or New studies pending
  editorial assignment. Check their assignments when adding to the archive.
- The Papers tab includes the three checked-in PDFs at their established public paths.
  The Archive tab searches the original text by section. The searchable excerpts and homepage
  routing table use only the public rendered page. `record.py` also adds a link card and
  restores the original tab selection on direct links to exhibits. `#map` is an old URL.
  Use `#geometry` for the new introduction to Shared Map. `record/index.html` retains the
  historical text and anchors, with a navigation bar and the old private share URL removed.
- `witness.json` contains aggregate controls only. Check against local saved replies with
  `python3 -BI lab/explore/witness/recount.py | diff - lab/site/atlas/witness.json`.
  There were no incentive trials. The static Opus review is filed under
  `lab/ledger/checks/2026-12-14-anatta-design-opus-check.md`. It covered first-pilot
  code, not outcomes or later pilots. `self.html#witness` covers paired checks on two model
  families. Verify the data on the research machine with
  `python3 -BI lab/explore/witness/paired.py | diff - lab/site/atlas/paired.json`.
  The blind review at `lab/ledger/checks/2026-12-14-witness-02-opus-check.md` covers
  the second design and scoring only. `self.html#placement` shows the later information
  and placement experiment, including the retrospective interaction. Verify it with
  `python3 -BI lab/explore/witness/placement_report.py | diff - lab/site/atlas/placement.json`.
  `self.html#cues` compares three ways of introducing the same name on 40 different
  name pairs. Verify with `python3 -BI lab/explore/witness/cue_report.py | diff - lab/site/atlas/cue.json`.
  `self.html#replication` compares model families, wordings and control outcomes.
  `evidence.html#wording` also reports stopped cues. Verify with
  `python3 -BI lab/explore/witness/wording_report.py | diff - lab/site/atlas/wording.json`.
  These checks require the lab's private results store. Only aggregates enter the edition.
  `map.html#matched` describes the proposed neutral comparison.
- `evidence.html` gives the control counts, audit and limits. The copy under `record/` is rebuilt
  with the original public renderer. This keeps new idea IDs, search and routes in sync even
  if the legacy HTML has not been regenerated. No change to the historical tally.
- `figures.json` includes counts from the table pilot, the recount, and K8-both. The November
  dialogue and activation-steering figures in `studies.js` come from chapters 13 and 19 of the
  original record. The three lookup matrices are regenerated directly from the 14 December
  controls. Their position breakdown was post hoc. No preference task was run.
  On the research machine, verify the aggregates with
  `python3 -I lab/site/atlas/make_figures.py | diff - lab/site/atlas/figures.json`.
- The authors of [Model Spec Midtraining](https://arxiv.org/abs/2605.02087) released
  the document sets for the 32B comparison. The site reports Anatta's runs and dates the
  training separately from the December audit. For dose, separate arms, action rates,
  practice and limitations see the November ledger and the evidence notes.
- The training figure compares the same 84 pressure items across four checkpoints. Differences
  are the mean of the two mixed runs minus the neutral run. The separate pairwise audit uses
  97 pressure items. These are paired intervals over items or scenarios, conditional on the runs.
- For visual checks use `node lab/site/atlas/check.mjs build/atlas` (Node 22+ with Chrome installed,
  set CHROME for a non-default path). Temporary screenshots and an eight-page philosophy
  PDF go to the directory printed at startup. Run `python3 -BI lab/site/atlas/test_book.py` for
  offline content, count and internal link checks. Browser checks exercise the search destinations
  in spaced groups to keep Chromium history updates below its navigation rate limit. To regenerate
  the link illustration, append `--cover` to the Node command and review the resulting 1200 by
  630 pixel screenshot before copying it to `lab/site/atlas/cover.png`.
- Offline tests are in `lab/explore/seat/tests`. For an isolated worktree set PYTHONPATH to its
  src directory before invoking pytest with the lab's existing Python.

## Local review and release scope

This edition covers the research record through Witness 05. The
current build reads the specific files in `build.py`'s METHODS list from `lab/explore/`
as UTF-8 plain text. Review these files with the release. Do not replace that list with
a directory export. The evidence notes include the scripts, protocols and aggregate data
so a reader can inspect them offline. The files do not include private responses.
No consumer of the edition needs a model directory. The publication workflow is for main.

Opus's 03–05 methods review is summarized in
`lab/ledger/checks/2026-12-15-witness-methods.md`. The response includes the sensitivity
of the primary comparisons to excluding a name, requiring all valid replies and splitting
by hidden row and requested color. To verify `sensitivity.json` in the lab, run
`python3 -BI lab/explore/witness/diagnostics05.py` and compare the 03, 04 and 05 sections.
The reviews concern methods. They do not validate outcomes.

The exploration is still a pilot. No conclusion about preferences has been graded. The paired results
are exploratory and still need independent outcome review before any stronger claims.
Keep the existing Pages base URL, the paper URLs and the original record. The builder reads the
site root from `lab/site/so_far/publish.py`.
OpenAI Codex wrote the edition and the audit. Claude created the existing lab and site.
