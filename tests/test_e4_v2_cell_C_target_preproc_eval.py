"""Smoke tests for E4 v2 Cell C (target-preproc + source weights) eval."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_mod():
    path = REPO / "scripts/run_e4_v2_cell_C_target_preproc_eval.py"
    spec = importlib.util.spec_from_file_location("cell_c", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO / "src"))
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(
    not (REPO / "data/manifests/e4_raymobtime_manifest.json").exists(),
    reason="E4 v2 manifest missing",
)
def test_cell_c_preconditions():
    mod = _load_mod()
    m = json.loads((REPO / "data/manifests/e4_raymobtime_manifest.json").read_text())
    if m.get("protocol_version") != "v2":
        pytest.skip("not v2")
    meta = mod.verify_preconditions(REPO)
    assert meta["fit_id"] == "e4_raymobtime"
    assert meta["subset"] == "test"
    assert meta["num_users"] == len(m["splits"]["test"])
    assert meta["num_users"] > 0
    assert meta["transform_namespace"] == "data/processed/by_fit/e4_raymobtime/e4_raymobtime"
    assert meta["rejected_transform_namespace"] == "data/processed/by_fit/e1_umi/e4_raymobtime"
