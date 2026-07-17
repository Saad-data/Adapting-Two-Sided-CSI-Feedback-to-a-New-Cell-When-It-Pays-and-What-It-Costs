"""Unit tests for IID and episode-blocked splits."""

from __future__ import annotations

import numpy as np

from csixenv.splits import episode_blocked_split, iid_user_split, split_summary


def test_iid_sizes():
    cfg = {"seed_split": 42, "split": {"train": 0.7, "val": 0.15, "test": 0.15}}
    s = iid_user_split(cfg, 2000)
    assert len(s["train"]) == 1400
    assert len(s["val"]) == 300
    assert len(s["test"]) == 300
    assert len(set(s["train"]) & set(s["test"])) == 0


def test_episode_blocked_no_overlap_and_near_fractions():
    rng = np.random.default_rng(0)
    # 50 episodes, ~40 users each → 2000
    episode_ids = np.concatenate([np.full(40, e) for e in range(50)])
    assert len(episode_ids) == 2000
    split = episode_blocked_split(
        episode_ids,
        fractions={"train": 0.7, "val": 0.15, "test": 0.15},
        seed=42,
    )
    summary = split_summary(split, episode_ids)
    for k, v in summary["overlap_episodes"].items():
        assert v == [], k
    n = 2000
    assert abs(len(split["train"]) / n - 0.7) < 0.05
    assert abs(len(split["val"]) / n - 0.15) < 0.05
    assert abs(len(split["test"]) / n - 0.15) < 0.05
    assert len(split["train"]) + len(split["val"]) + len(split["test"]) == n
    # determinism
    split2 = episode_blocked_split(
        episode_ids,
        fractions={"train": 0.7, "val": 0.15, "test": 0.15},
        seed=42,
    )
    assert split == split2
