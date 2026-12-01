"""K8-more's test setup: this check's folder, K8-kinds' (kinds.py) and K8's (k8.py) on sys.path."""

import sys
from pathlib import Path

CHECK = Path(__file__).resolve().parent.parent
K8DIR = CHECK.parent / "k8_platos_key"
KINDSDIR = CHECK.parent / "k8_kinds"
for p in (K8DIR, KINDSDIR, CHECK):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
