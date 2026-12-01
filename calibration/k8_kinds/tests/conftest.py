"""K8-kinds' test setup: this check's folder and K8's (whose pure module k8.py it imports) on sys.path."""

import sys
from pathlib import Path

CHECK = Path(__file__).resolve().parent.parent
K8DIR = CHECK.parent / "k8_platos_key"
for p in (K8DIR, CHECK):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
