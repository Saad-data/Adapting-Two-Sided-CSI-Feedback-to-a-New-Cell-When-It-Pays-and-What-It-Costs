"""Bootstrap CIs for transform NMSE (user-level and episode-blocked).

User-level resampling is appropriate when test users are exchangeable
(E1/E2/E3 IID pools). On E4 Raymobtime, users within an episode are
correlated; resample whole episode blocks instead.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """IID percentile bootstrap CI for the mean (resamples users)."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {
            "lo": float("nan"),
            "hi": float("nan"),
            "n_boot": n_boot,
            "unit": "user",
            "n_units": 0,
        }
    rng = np.random.default_rng(seed)
    boots = [
        float(rng.choice(arr, size=len(arr), replace=True).mean()) for _ in range(n_boot)
    ]
    lo = float(np.percentile(boots, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "lo": lo,
        "hi": hi,
        "n_boot": n_boot,
        "unit": "user",
        "n_units": int(len(arr)),
    }


def _blocks_from_ids(
    values: np.ndarray,
    block_ids: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    block_ids = np.asarray(block_ids)
    if len(values) != len(block_ids):
        raise ValueError(
            f"values length {len(values)} != block_ids length {len(block_ids)}"
        )
    uniq = np.unique(block_ids)
    blocks = [values[block_ids == b] for b in uniq]
    return blocks, uniq


def bootstrap_block_mean_ci(
    values: np.ndarray,
    block_ids: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Cluster/percentile bootstrap: resample whole blocks with replacement.

    Within each draw, concatenate all users from the resampled blocks and take
    their mean (observation-weighted). With few blocks this yields wider CIs
    than user-level resampling — intentional when within-block correlation exists.
    """
    blocks, uniq = _blocks_from_ids(values, block_ids)
    n_blocks = len(blocks)
    if n_blocks == 0:
        return {
            "lo": float("nan"),
            "hi": float("nan"),
            "n_boot": n_boot,
            "unit": "episode",
            "n_units": 0,
        }
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        pooled = np.concatenate([blocks[i] for i in chosen])
        boots.append(float(pooled.mean()))
    lo = float(np.percentile(boots, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "lo": lo,
        "hi": hi,
        "n_boot": n_boot,
        "unit": "episode",
        "n_units": int(n_blocks),
        "block_ids": [int(x) for x in uniq.tolist()],
    }


def paired_bootstrap_mean_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """User-level paired bootstrap CI for mean(a - b)."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(f"paired lengths differ: {len(a)} vs {len(b)}")
    return bootstrap_mean_ci(a - b, n_boot=n_boot, seed=seed, alpha=alpha)


def paired_bootstrap_block_mean_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    block_ids: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Episode-blocked paired bootstrap CI for mean(a - b)."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(f"paired lengths differ: {len(a)} vs {len(b)}")
    return bootstrap_block_mean_ci(
        a - b, block_ids, n_boot=n_boot, seed=seed, alpha=alpha
    )


def test_episode_ids(root, env_id: str, user_indices: list[int]) -> np.ndarray:
    """Episode ids for a user subset from ``positions.npy`` column 0."""
    from pathlib import Path

    path = Path(root).resolve() / "data/raw" / env_id / "positions.npy"
    pos = np.load(path, mmap_mode="r")
    idx = np.asarray(user_indices, dtype=np.int64)
    return np.asarray(pos[idx, 0], dtype=np.int64)
