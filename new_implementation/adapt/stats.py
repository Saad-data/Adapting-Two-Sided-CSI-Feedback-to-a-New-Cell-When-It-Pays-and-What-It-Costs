"""Episode-blocked bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np


def episode_means(values: np.ndarray, episode_ids: np.ndarray) -> dict[int, float]:
    values = np.asarray(values, dtype=np.float64)
    episode_ids = np.asarray(episode_ids)
    out = {}
    for e in np.unique(episode_ids):
        out[int(e)] = float(np.mean(values[episode_ids == e]))
    return out


def bootstrap_episode_ci(
    values: np.ndarray,
    episode_ids: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Resample episodes with replacement; CI on the mean of episode means."""
    em = episode_means(values, episode_ids)
    eps = np.array(sorted(em))
    means = np.array([em[int(e)] for e in eps])
    if len(means) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_episodes": 0}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(means), size=len(means))
        boots.append(float(np.mean(means[idx])))
    boots = np.sort(boots)
    lo_i = int(np.floor(alpha / 2 * n_boot))
    hi_i = int(np.ceil((1 - alpha / 2) * n_boot)) - 1
    return {
        "mean": float(np.mean(means)),
        "lo": float(boots[max(lo_i, 0)]),
        "hi": float(boots[min(hi_i, n_boot - 1)]),
        "n_episodes": int(len(means)),
        "weighting": "episode_weighted",
    }


def paired_episode_delta_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    episode_ids: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Bootstrap CI for mean_ep(a) - mean_ep(b) (negative ⇒ a better if lower-is-better).

    Weighting: episode-weighted (mean of episode means). Paper Table I uses this.
    """
    ea = episode_means(values_a, episode_ids)
    eb = episode_means(values_b, episode_ids)
    eps = np.array(sorted(set(ea) & set(eb)))
    deltas = np.array([ea[int(e)] - eb[int(e)] for e in eps])
    if len(deltas) == 0:
        return {
            "mean": float("nan"),
            "lo": float("nan"),
            "hi": float("nan"),
            "n_episodes": 0,
            "weighting": "episode_weighted",
        }
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(deltas), size=len(deltas))
        boots.append(float(np.mean(deltas[idx])))
    boots = np.sort(boots)
    lo_i = int(np.floor(alpha / 2 * n_boot))
    hi_i = int(np.ceil((1 - alpha / 2) * n_boot)) - 1
    return {
        "mean": float(np.mean(deltas)),
        "lo": float(boots[max(lo_i, 0)]),
        "hi": float(boots[min(hi_i, n_boot - 1)]),
        "n_episodes": int(len(deltas)),
        "weighting": "episode_weighted",
    }


def summarize_with_ci(
    per_user: np.ndarray,
    episode_ids: np.ndarray | None,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    per_user = np.asarray(per_user, dtype=np.float64)
    out: dict[str, Any] = {
        "mean": float(np.mean(per_user)),
        "n_users": int(len(per_user)),
    }
    if episode_ids is not None and len(np.unique(episode_ids)) >= 2:
        out["episode_ci"] = bootstrap_episode_ci(per_user, episode_ids, seed=seed)
    else:
        out["episode_ci"] = None
    return out
