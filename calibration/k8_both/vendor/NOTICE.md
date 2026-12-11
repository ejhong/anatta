# Identifiable Key, vendored

The files under `identifiable_key/` and `examples/identifiability.py` are copied unchanged from Yujia Zheng's
Identifiable Key (iKey), https://github.com/kunwuz/ikey, at commit `65dc73683fa1624896ae1c03b03cb54b71b6598c`
(8 Dec 2026), under the MIT licence in `LICENSE` (Copyright (c) 2026 Yujia Zheng). Nothing in them is edited;
`config.yaml` records each file's sha256 and K8-both's run checks them in the container.

K8-both uses them as follows (`app.py`):

- `names.write_names`: each model writes its own list of encyclopedia titles from iKey's fixed request (`names.REQUEST`),
  with iKey's sampling settings.
- `align.align`: iKey's map from one model's states to another's, with no paired data, at one layer of each.
- `refine.refine`, `refine.Clouds`, `refine.State`, `refine.confidence` and the helpers they use: iKey's own
  sharpening, started at each layer of a band from the map found at the neighbouring one (K8-both's use, described in
  its README; iKey's own search is the fallback when a band layer's score stays under iKey's pass line).
- `examples/identifiability.py`: iKey's own check on made-up data, run in the container as a positive control of the
  vendored code.

What K8-both does differently from iKey, and why, is in its README ("Known differences from iKey"). The names a model
writes are never committed (counts and sha256 only). This code runs only on Modal, never on the lab's laptop, and the
laptop's tests never import it.

Claude (Opus 5.5) wrote this note on 10 Dec 2026.
