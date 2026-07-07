"""Figure and table generation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from csixenv.figures import (
    ENV_ORDER,
    few_shot_series,
    load_eval_report,
    reproducibility_block,
    series_from_report,
    to_latex_few_shot_table,
    to_latex_zero_shot_table,
    to_latex_zero_shot_transform_table,
    write_macros_tex,
)


def _sample_zero_shot():
    by_loss = {}
    for loss in ("nmse", "precoding"):
        by_loss[loss] = {}
        for i, env in enumerate(ENV_ORDER[:2]):
            by_loss[loss][f"{env}/zero_shot"] = {
                "nmse_mean": {"mean": 0.5 + i * 0.1 + (0.05 if loss == "precoding" else 0), "std": 0.02},
                "zf_se_loss_pct": {"mean": 10.0 + i, "std": 1.0},
            }
    return {"mode": "zero-shot", "by_loss_env": by_loss}


def _sample_few_shot():
    by_loss = {
        "nmse": {
            "e2_uma/few_shot_10": {"nmse_mean": {"mean": 0.4, "std": 0.01}},
            "e2_uma/few_shot_50": {"nmse_mean": {"mean": 0.3, "std": 0.01}},
        }
    }
    return {"mode": "few-shot", "by_loss_env": by_loss, "shots": [10, 50]}


def test_series_from_report():
    rep = _sample_zero_shot()
    s = series_from_report(rep, "nmse_mean")
    assert "e1_umi" in s["nmse"]
    assert s["nmse"]["e1_umi"][0] == pytest.approx(0.5)


def test_few_shot_series_parsing():
    rep = _sample_few_shot()
    fs = few_shot_series(rep, "nmse_mean")
    assert 10 in fs["nmse"]["e2_uma"]
    assert fs["nmse"]["e2_uma"][50][0] == pytest.approx(0.3)


def test_latex_tables_contain_envs():
    zs_tex = to_latex_zero_shot_table(_sample_zero_shot())
    assert "E1 UMi" in zs_tex
    assert r"\begin{table}" in zs_tex
    fs_tex = to_latex_few_shot_table(_sample_few_shot())
    assert "few_shot" not in fs_tex  # formatted shots as numbers
    assert "10" in fs_tex


def test_write_macros(tmp_path):
    out = tmp_path / "macros.tex"
    write_macros_tex(out, {"manifest_sha256": "abc", "git_commit": "deadbeef"})
    text = out.read_text()
    assert "abc" in text
    assert "deadbeef" in text


def test_build_from_real_log(tmp_path):
    real = Path(__file__).resolve().parents[1] / "results/logs"
    logs = list(real.glob("eval_zero-shot_*.json"))
    if not logs:
        pytest.skip("no eval logs on disk")
    rep = load_eval_report(logs[-1])
    tex = to_latex_zero_shot_table(rep)
    assert r"\end{table}" in tex


def test_latex_zero_shot_transform_table(tmp_path):
    rows = []
    for i, env in enumerate(ENV_ORDER[:4]):
        for seed in (42, 43):
            rows.append(
                {
                    "env": env,
                    "subset": "test",
                    "loss": "nmse",
                    "r": 128,
                    "seed": seed,
                    "transform_nmse": 0.5 + i * 0.2 + seed * 1e-6,
                }
            )
    report = {"rows": rows}
    fac = {
        "results": {
            "A": {"nmse": {"bootstrap_95ci": {"lo": 1.0, "hi": 1.2}}},
        }
    }
    tex = to_latex_zero_shot_transform_table(report, factorial_report=fac, r=128)
    assert r"\label{tab:zero_shot_transform}" in tex
    assert "E4 Raymobtime" in tex
    assert "[1.0000, 1.2000]" in tex


def test_plot_smoke(tmp_path):
    pytest.importorskip("matplotlib")
    from csixenv.figures import plot_nmse_transfer

    rep = _sample_zero_shot()
    out = tmp_path / "fig.pdf"
    plot_nmse_transfer(rep, out)
    assert out.exists() and out.stat().st_size > 0
