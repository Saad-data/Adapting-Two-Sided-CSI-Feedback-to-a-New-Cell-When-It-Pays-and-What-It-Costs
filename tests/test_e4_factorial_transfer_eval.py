"""Smoke tests for factorial cell definitions (A–F)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from csixenv.eval.factorial import (  # noqa: E402
    CELL_B_TENSOR_FIT,
    CELL_F_TENSOR_FIT,
    CELL_ORDER,
    CELLS,
    E1,
    E4,
)


def test_factorial_cell_definitions():
    assert set(CELLS) == set("ABFCDE")
    assert CELL_ORDER == ("A", "B", "F", "C", "D", "E")

    a = CELLS["A"]
    assert a.beam_fit == E1 and a.scale_fit == E1 and a.weight_fit == E1
    assert a.checkpoint == "e1"

    b = CELLS["B"]
    assert b.beam_fit == E4 and b.scale_fit == E1 and b.weight_fit == E1
    assert b.tensor_fit == CELL_B_TENSOR_FIT
    assert b.checkpoint == "e1"

    f = CELLS["F"]
    assert f.beam_fit == E1 and f.scale_fit == E4 and f.weight_fit == E1
    assert f.tensor_fit == CELL_F_TENSOR_FIT
    assert f.slug == "scale_only"
    assert f.checkpoint == "e1"

    c = CELLS["C"]
    assert c.beam_fit == E4 and c.scale_fit == E4 and c.weight_fit == E1
    assert c.tensor_fit == E4
    assert c.slug == "cell_C_target_preproc"
    assert c.checkpoint == "e1"

    d = CELLS["D"]
    assert d.beam_fit == E1 and d.scale_fit == E1 and d.weight_fit == E4
    assert d.checkpoint == "e4"

    e = CELLS["E"]
    assert e.beam_fit == E4 and e.scale_fit == E4 and e.weight_fit == E4
    assert e.checkpoint == "e4"


def test_factorial_script_imports_cells():
    import importlib.util

    path = REPO / "scripts/run_e4_factorial_transfer_eval.py"
    spec = importlib.util.spec_from_file_location("factorial_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from csixenv.eval.factorial import CELLS as shared

    assert mod.CELLS is shared
