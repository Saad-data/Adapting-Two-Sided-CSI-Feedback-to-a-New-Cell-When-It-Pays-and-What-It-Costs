"""Phase 3 subset seeds must draw different episode-blocked user sets."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from csixenv.splits import draw_episode_blocked_subset  # noqa: E402


def test_draw_subset_independent_seeds():
    rng = np.random.default_rng(0)
    n = 200
    # 10 episodes × 20 users
    episode_ids = np.repeat(np.arange(10), 20)
    pool = list(range(n))
    a = draw_episode_blocked_subset(pool, episode_ids, k=32, seed=100)
    b = draw_episode_blocked_subset(pool, episode_ids, k=32, seed=101)
    assert len(a) == 32 and len(b) == 32
    assert a != b
    # holdout respected
    c = draw_episode_blocked_subset(
        pool, episode_ids, k=32, seed=100, holdout_episodes={0, 1}
    )
    assert all(int(episode_ids[u]) not in {0, 1} for u in c)


@pytest.mark.skipif(
    not (REPO / "data/raw/e4_raymobtime/positions.npy").exists(),
    reason="E4 raw data not present",
)
def test_episode_blocked_dataset_differs_across_subset_seeds():
    from csixenv.datasets import EpisodeBlockedSubsetDataset

    a = EpisodeBlockedSubsetDataset(REPO, "e4_raymobtime", k=32, subset_seed=100)
    b = EpisodeBlockedSubsetDataset(REPO, "e4_raymobtime", k=32, subset_seed=101)
    assert a.indices != b.indices
    assert a.mode == "episode_blocked_train"
