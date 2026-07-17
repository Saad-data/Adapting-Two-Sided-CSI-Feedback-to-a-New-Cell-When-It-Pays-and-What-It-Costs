"""Smoke tests for E4 v2 zero-shot eval preconditions."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_eval_module():
    path = REPO / "scripts/run_e4_v2_zeroshot_eval.py"
    spec = importlib.util.spec_from_file_location("e4_v2_zeroshot", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO / "src"))
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(
    not (REPO / "data/manifests/e4_raymobtime_manifest.json").exists(),
    reason="E4 v2 manifest not present",
)
def test_verify_preconditions_v2():
    mod = _load_eval_module()
    m = json.loads((REPO / "data/manifests/e4_raymobtime_manifest.json").read_text())
    if m.get("protocol_version") != "v2":
        pytest.skip("E4 manifest is not v2")
    meta = mod.verify_preconditions(REPO)
    assert meta["eval_env"] == "e4_raymobtime"
    assert meta["fit_id"] == "e1_umi"
    assert meta["subset"] == "test"
    assert meta["num_users"] == len(m["splits"]["test"])
    assert meta["num_users"] > 0
    assert meta["transform_namespace"] == "data/processed/by_fit/e1_umi/e4_raymobtime"
    assert meta["eval_protocol_version"] == "v2"


@pytest.mark.skipif(
    not (REPO / "results/checkpoints").exists(),
    reason="no checkpoints",
)
def test_run_single_checkpoint_smoke():
    mod = _load_eval_module()
    ckpt_dir = REPO / "results/checkpoints"
    ckpts = sorted(ckpt_dir.glob("nmse_aligned_r128_seed42.pt"))
    if not ckpts:
        pytest.skip("nmse_aligned_r128_seed42.pt missing")
    m = json.loads((REPO / "data/manifests/e4_raymobtime_manifest.json").read_text())
    if m.get("protocol_version") != "v2":
        pytest.skip("E4 manifest is not v2")
    mod.verify_preconditions(REPO)
    # scoring is exercised via main in integration; preconditions are the gate here
