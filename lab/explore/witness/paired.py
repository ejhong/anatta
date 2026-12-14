"""Export aggregate counts only, checking both scoring implementations on Qwen."""
import json
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = runpy.run_path(str(HERE / "export.py"))
R = runpy.run_path(str(HERE / "repeat.py"))


def read(root, script):
    meta = json.loads((root / "controls/meta.json").read_text())
    check = E["B"]["checksum"]
    if meta["script"] != check(HERE / script) or meta["smoke_sha256"] != check(root / "smoke/replies.json"):
        raise ValueError("Review the frozen inputs before reproducing")
    if script == "repeat.py" and meta["revision"] != R["REV"]:
        raise ValueError("Checkpoint drift")
    return json.loads((root / "controls/replies.json").read_text())


def collect():
    original = E["public"]()
    rows = read(E["B"]["destination"](), "bindings.py")
    second = R["recount"]([r for r in rows if r["key"][4] == "courier"])
    assert original["signature_pp"] == second["signature_pp"]
    for mode, stats in second["groups"].items():
        group = original["summary"][mode]["courier"]
        for key in ("n", "valid", "truncated", "right", "pairs", "both", "worst"):
            assert stats[key] == group[key]
        for role in R["B"]["ROLES"]:
            assert stats["by_source"][role] == group["by_source"][role]["both"]
    root = R["destination"]()
    repeat = R["recount"](read(root, "repeat.py"))
    assert repeat == json.loads((root / "controls/summary.json").read_text())
    # Use the first pilot's table schema for both UI panels. Preserve the
    # measured counts, including cells unable to support a null interpretation.
    summary = {}
    for mode, group in repeat.pop("groups").items():
        assert group["pairs"] == 160
        group["by_source"] = {role: {"both": n, "pairs": 80} for role, n in group["by_source"].items()}
        summary[mode] = {"courier": group}
    return {"qwen": original, "ministral": dict(**repeat, summary=summary, stories=40)}


if __name__ == "__main__":
    print(json.dumps(collect(), indent=2, sort_keys=True))
