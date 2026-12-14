"""Recompute the public Witness 02 aggregate from the result directory. No item text."""
import json
import runpy
from pathlib import Path

B = runpy.run_path(str(Path(__file__).with_name("bindings.py")))


def public():
    root = B["destination"]()
    saved = root / "controls"
    meta = json.loads((saved / "meta.json").read_text())
    if meta["smoke_sha256"] != B["checksum"](root / "smoke/replies.json"):
        raise ValueError("Smoke data changed")
    if meta["script"] != B["checksum"](Path(__file__).with_name("bindings.py")):
        raise ValueError("Check the frozen pilot script")
    if meta["revision"] != B["V1"]["REV"]:
        raise ValueError("Different checkpoint")
    summary = B["assess"](json.loads((saved / "replies.json").read_text()))
    if summary != json.loads((saved / "summary.json").read_text()):
        raise ValueError("Recount differs from original")
    return summary


if __name__ == "__main__":
    print(json.dumps(public(), indent=2, sort_keys=True))
