from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.compute_env_shift_distance import compute_distances  # noqa: E402


def _row(report: dict, env: str) -> dict:
    return next(r for r in report["results"] if r["env"] == env)


def test_distance_e1_to_e1_is_zero():
    rep = compute_distances(REPO)
    e1 = _row(rep, "e1_umi")
    assert abs(e1["beam_profile_l2_to_e1"]) <= 1e-9
    assert abs(e1["linear_mmd2_to_e1"]) <= 1e-9


def test_output_deterministic_across_two_runs(tmp_path):
    rep1 = compute_distances(REPO)
    rep2 = compute_distances(REPO)
    p1 = tmp_path / "a.json"
    p2 = tmp_path / "b.json"
    p1.write_text(json.dumps(rep1, sort_keys=True))
    p2.write_text(json.dumps(rep2, sort_keys=True))
    assert p1.read_text() == p2.read_text()
