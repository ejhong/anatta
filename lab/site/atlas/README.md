# Anatta · interactive edition

This candidate lives beside the complete lab archive. It does not change the GitHub Pages workflow.
Build from the repository root with Python 3.11 or newer. No web framework, package installation,
credentials, server or model is needed for the preview.

```sh
python3 -I lab/site/atlas/build.py build/atlas
```

Open `build/atlas/index.html` in a browser. Keep the folder together. The landscape, typography,
four studies, essays, map and searchable library work offline. The earlier record retains its optional web font
references and external source links. The new pages make no network requests. The sky diagram is a teaching example.
The results charts use recorded aggregates. Illustrations are procedural artwork.

## Editorial structure

- `page.html` and `edition.css` present the four main findings, with code in `studies.js` and `landscape.js`.
- `philosophy.html` follows a thought experiment through Orch OR, five possible accounts of
  awakening and the distinction between seeing and caring. Print the page for the illustrated essay.
  The controls and figures are in `book.js`, `plates.js` and `book.css`.
- `self.html` uses the earlier ten parts and their proposed binder. `map.html` separates an
  invented constellation from all 24 settings of the 11 December K8-both card. The builder
  exports aggregate counts, chance controls and the recorded grades to `map-counts.json`.
- `lab.html` opens with an index by research question. `library.py` imports the 43 public chapters,
  14 figures, 138 public ideas and 107 scorecard rows (162 calls) from the earlier edition.
  The original idea filtering still applies. Themes and model group labels are editorial aids.
  When adding to the archive, check the assignments and update the expected counts.
- `evidence.html` gives the control counts, audit and limits. The dated snapshot under
  `record/` is generated from the old site, leaving that source and the historical tally intact.
- `figures.json` includes counts from the table pilot, the recount, and K8-both. The November
  dialogue and activation-steering figures in `studies.js` come from chapters 13 and 19 of the
  original record. The three lookup matrices are regenerated directly from the 14 December
  controls. Their position breakdown was post hoc. No preference task was run.
  On the research machine, verify the aggregates with
  `python3 -I lab/site/atlas/make_figures.py | diff - lab/site/atlas/figures.json`.
- The training figure compares the same 84 pressure items across four checkpoints. Differences
  are the mean of the two mixed runs minus the neutral run. The separate pairwise audit uses
  97 pressure items. These are paired intervals over items or scenarios, conditional on the runs.
- For visual checks use `node lab/site/atlas/check.mjs build/atlas` (Node 22+ with Chrome installed,
  set CHROME for a non-default path). Temporary screenshots and an eight-page philosophy
  PDF go to the directory printed at startup. Run `python3 -BI lab/site/atlas/test_book.py` for
  offline content, count and internal link checks.
- Offline tests are in `lab/explore/seat/tests`. For an isolated worktree set PYTHONPATH to its
  src directory before invoking pytest with the lab's existing Python.

The exploration is still a pilot. No conclusion about preferences has been graded. Before
publication get an independent read of consequential claims, check historical hash links and the
deployment plan, and update the cover metadata for the chosen public URL. Preserve the record.
OpenAI Codex wrote the edition and the audit. Claude created the existing lab and site.
