"""K8-both's test setup: this check's folder, K8-more's (k8more.py), K8-kinds' (kinds.py) and K8's (k8.py) on sys.path.
The vendored Identifiable Key (vendor/) is never put on the path here: it runs only on Modal."""

import sys
from pathlib import Path

CHECK = Path(__file__).resolve().parent.parent
K8DIR = CHECK.parent / "k8_platos_key"
KINDSDIR = CHECK.parent / "k8_kinds"
MOREDIR = CHECK.parent / "k8_more"
for p in (K8DIR, KINDSDIR, MOREDIR, CHECK):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
