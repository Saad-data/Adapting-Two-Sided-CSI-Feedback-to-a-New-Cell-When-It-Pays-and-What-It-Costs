"""Unit tests for IID and episode-blocked splits."""

from __future__ import annotations

import numpy as np

from csixenv.splits import (
    draw_episode_blocked_subset,
    episode_blocked_split,
    episode_count_blocked_split,
    iid_user_split,
    max_episode_blocked_k,
    split_summary,
)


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


def test_episode_count_blocked_exact_counts():
    episode_ids = np.concatenate([np.full(40, e) for e in range(50)])
    split = episode_count_blocked_split(
        episode_ids,
        n_episodes={"train": 30, "val": 4, "test": 16},
        seed=42,
    )
    summary = split_summary(split, episode_ids)
    assert summary["splits"]["train"]["n_episodes"] == 30
    assert summary["splits"]["val"]["n_episodes"] == 4
    assert summary["splits"]["test"]["n_episodes"] == 16
    for v in summary["overlap_episodes"].values():
        assert v == []
    assert len(split["train"]) + len(split["val"]) + len(split["test"]) == 2000


def test_draw_subset_exact_k_with_sparse_episodes():
    # ~10 users/episode (included-E4-like), not the old 40-user hint.
    episode_ids = np.concatenate([np.full(10, e) for e in range(20)])
    pool = list(range(len(episode_ids)))
    holdout = {0, 1}
    users = draw_episode_blocked_subset(
        pool, episode_ids, k=25, seed=100, holdout_episodes=holdout
    )
    assert len(users) == 25
    assert not any(int(episode_ids[u]) in holdout for u in users)


def test_max_episode_blocked_k_respects_holdout():
    episode_ids = np.concatenate([np.full(10, e) for e in range(10)])
    pool = list(range(len(episode_ids)))
    k_max = max_episode_blocked_k(pool, episode_ids, n_holdout_episodes=2, holdout_seed=0)
    assert k_max == 80  # 100 - 2*10
    # Cannot request more than k_max with that holdout.
    holdout = set(
        int(e)
        for e in np.random.default_rng(0).choice(
            np.unique(episode_ids), size=2, replace=False
        )
    )
    try:
        draw_episode_blocked_subset(
            pool, episode_ids, k=k_max + 1, seed=1, holdout_episodes=holdout
        )
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
