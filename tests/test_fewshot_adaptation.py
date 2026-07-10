"""Tests for E4 few-shot adaptation runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.run_e4_fewshot_adaptation import (  # noqa: E402
    FewShotConfig,
    resolve_fit_id,
    run_experiment,
    sample_users,
    verify_protocol,
)


def test_sampling_deterministic():
    pool = list(range(200))
    a = sample_users(pool, k=8, seed=42)
    b = sample_users(pool, k=8, seed=42)
    c = sample_users(pool, k=8, seed=43)
    assert a == b
    assert a != c


def test_finetune_disjoint_from_testpool():
    train_idx, test_idx, _ = verify_protocol(REPO)
    sel = sample_users(train_idx, k=8, seed=42)
    assert set(sel).isdisjoint(set(test_idx))


def test_namespace_resolution_per_condition():
    assert resolve_fit_id("frozen") == "e1_umi"
    assert resolve_fit_id("refit", refit_mode="full") == "e4_raymobtime"
    assert resolve_fit_id("refit", k=8, seed=42, refit_mode="kshot") == "e4_raymobtime_k8_seed42"
    with pytest.raises(ValueError):
        resolve_fit_id("bad")


@pytest.mark.skipif(
    not (REPO / "results/checkpoints/nmse_aligned_r128_seed42.pt").exists(),
    reason="requires E1 r128 checkpoint",
)
def test_smoke_run_k8_writes_valid_json(tmp_path):
    cfg = FewShotConfig(
        budgets=(8,),
        seeds=(42,),
        conditions=("frozen", "refit"),
        device="cpu",
        max_epochs_small_k=2,
        max_epochs_large_k=2,
    )
    report = run_experiment(REPO, cfg)
    out = tmp_path / "fewshot_smoke.json"
    out.write_text(json.dumps(report, indent=2))
    loaded = json.loads(out.read_text())
    assert loaded["experiment"] == "e4_fewshot_adaptation"
    assert isinstance(loaded["manifest_hash"], str) and loaded["manifest_hash"]
    assert len(loaded["results"]) == 2
    for row in loaded["results"]:
        assert row["k"] == 8
        assert row["seed"] == 42
        assert row["condition"] in {"frozen", "refit"}
        assert row["epochs_run"] == 2
        assert isinstance(row["nmse"], float)
