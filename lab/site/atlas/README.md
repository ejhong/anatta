# Anatta · interactive edition

This candidate lives beside the complete lab archive. It does not change the GitHub Pages workflow.
Build from the repository root with Python 3.11 or newer. No web framework, package installation,
credentials, server or model is needed for the preview.

```sh
python3 -I lab/site/atlas/build.py build/atlas
```

Open `build/atlas/index.html` in a browser. Keep the folder together. The landscape, typography,
four figures and evidence notes work offline. The earlier record retains its optional web font
references and external source links. The new exhibition makes no remote calls. Its switches only
rearrange recorded aggregates. The logo and landscape are procedural artwork.

## Editorial structure

- `page.html` and `edition.css` carry the story, with code in `studies.js` and `landscape.js`.
- `evidence.html` gives the control counts, audit and limits. The dated snapshot under
  `record/` is generated from the old site, leaving that source and the historical tally intact.
- `figures.json` includes counts from the table pilot, the recount, and K8-both. The November
  conversation outcomes in `studies.js` come from the original record, section 13.
  On the research machine, verify the aggregates with
  `python3 -I lab/site/atlas/make_figures.py | diff - lab/site/atlas/figures.json`.
- The comparison in the main figure uses the 84 pressure items in the intersection of four
  arms so the population never changes under the switch. The separate pairwise audit has 97.
- For visual checks use `node lab/site/atlas/check.mjs build/atlas` (Node 22+ with Chrome installed,
  set CHROME for a non-default path). Temporary screenshots go outside the repository.
- Offline tests are in `lab/explore/seat/tests`. For an isolated worktree set PYTHONPATH to its
  src directory before invoking pytest with the lab's existing Python.

The exploration is still a pilot. No conclusion about preferences has been graded. Before
publication get an independent read of consequential claims, check historical hash links and the
deployment plan, and update the cover metadata for the chosen public URL. Preserve the record.
OpenAI Codex wrote the edition and the audit. Claude created the existing lab and site.
