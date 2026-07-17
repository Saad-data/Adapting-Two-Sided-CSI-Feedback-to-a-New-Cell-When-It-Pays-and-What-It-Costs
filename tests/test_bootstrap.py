"""Unit tests for user-level and episode-blocked bootstrap."""

from __future__ import annotations

import numpy as np

from csixenv.eval.bootstrap import (
    bootstrap_block_mean_ci,
    bootstrap_mean_ci,
    paired_bootstrap_block_mean_ci,
    paired_bootstrap_mean_ci,
)


def test_user_bootstrap_contains_mean():
    rng = np.random.default_rng(0)
    values = rng.normal(1.0, 0.1, size=200)
    ci = bootstrap_mean_ci(values, n_boot=500, seed=1)
    assert ci["unit"] == "user"
    assert ci["n_units"] == 200
    assert ci["lo"] < values.mean() < ci["hi"]


def test_episode_bootstrap_wider_than_user_when_clustered():
    # 8 episodes × 40 users; strong within-episode shift
    ep = np.repeat(np.arange(8), 40)
    values = np.concatenate([np.full(40, float(i)) for i in range(8)])
    user_ci = bootstrap_mean_ci(values, n_boot=2000, seed=0)
    ep_ci = bootstrap_block_mean_ci(values, ep, n_boot=2000, seed=0)
    assert ep_ci["unit"] == "episode"
    assert ep_ci["n_units"] == 8
    user_width = user_ci["hi"] - user_ci["lo"]
    ep_width = ep_ci["hi"] - ep_ci["lo"]
    assert ep_width > user_width


def test_paired_user_and_episode():
    a = np.array([1.0, 1.1, 1.2, 2.0, 2.1, 2.2])
    b = np.array([0.5, 0.6, 0.7, 1.5, 1.6, 1.7])
    ep = np.array([0, 0, 0, 1, 1, 1])
    u = paired_bootstrap_mean_ci(a, b, n_boot=200, seed=0)
    e = paired_bootstrap_block_mean_ci(a, b, ep, n_boot=200, seed=0)
    assert u["unit"] == "user"
    assert e["unit"] == "episode"
    assert abs(u["lo"]) < 10 and abs(e["hi"]) < 10
