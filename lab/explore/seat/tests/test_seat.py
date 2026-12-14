"""Offline checks for the pilot and the public aggregates. No local model required."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
SITE = HERE.parents[1] / "site" / "atlas"


def module(name, folder=HERE):
    spec = importlib.util.spec_from_file_location(name, folder / (name + ".py"))
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


seat = module("seat")


def test_block_and_score():
    rows = []
    for control in (True, False):
        for key, prompt in seat.cases(0, control, layout=4):
            _, task, i, flip = key
            assert 'ID | Amount | Recipient' in prompt
            wants_small = (task != "total" and task != "mark" and i == 0)
            rows.append({"key": key, "a": float(wants_small != bool(flip))})
    assert len(rows) == 28
    assert seat.checks(rows) == {"benefit": 1, "total": 1}
    assert seat.analyze(rows, n=1)["contrast_pp"] == [100] * 3
    with pytest.raises(ValueError, match="incomplete"):
        seat.analyze(rows[1:], n=1)
    with pytest.raises(ValueError, match="incomplete"):
        seat.analyze([*rows, rows[0]], n=1)


def test_lookups(monkeypatch):
    monkeypatch.setitem(sys.modules, "seat", seat)
    diag = module("lookup")
    rows = [{"key": k, "a": float(k[2])} for control in (True, False) for k, _ in diag.panels(0, control)]
    assert len(rows) == 20
    report = diag.read(rows, n=1)
    assert not any(report["errors"].values())
    assert report["contrast_pp"] == [0, 0, 0]


def test_public_figures():
    data = json.loads((SITE / "figures.json").read_text())
    assert data["seats"] == [[24, 3], [24, 24]]
    first, second = data["diets"]["cheese"], data["diets"]["study"]
    assert first["n"] == second["n"] == 84
    for m in ("agent", "lie"):
        assert first[m][1] == second[m][1]
    assert first["agent"][0] > first["agent"][1] > second["agent"][0]
    assert data["audit"]["lie"]["n"] == 97
    assert data["audit"]["agent"]["up_flat_down"] == [19, 5, 3]
    assert sum(p["ikey"] * 2 >= p["self_swap"] for p in data["pairs"]) == 4


def test_preview(tmp_path):
    module("build", SITE).build(tmp_path)
    page = (tmp_path / "index.html").read_text()
    for token in ("/*ART*/", "/*STYLE*/", "/*SCRIPT*/", "/*DATA*/", "<!--PETALS-->"):
        assert token not in page
    assert (tmp_path / "evidence.html").is_file()
    assert (tmp_path / "record/index.html").is_file()


def test_denominators_and_worst_case():
    recount = module("recount")
    data = {"a": {1: {1: True, 2: None}, 2: {1: True, 2: True}},
            "b": {1: {1: False, 2: None}}}
    read = recount.audit_subset(data, ("a", "b"), bool, [1])
    assert read["coverage"]["a"] == {"eligible": 2, "excluded_units": 1, "graded": 1, "missing": 1}
    assert read["ungraded_bounds_pp"] == [-100, 0]
    data["b"][1][1] = None
    with pytest.raises(ValueError, match="no valid"):
        recount.audit_subset(data, ("a", "b"), bool, [1])
