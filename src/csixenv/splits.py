"""Train/val/test split helpers (IID and episode-blocked)."""

from __future__ import annotations

from typing import Any

import numpy as np


def iid_user_split(env_cfg: dict, num_users: int) -> dict[str, list[int]]:
    """IID permutation split (legacy). Fractions from env_cfg['split']."""
    rng = np.random.default_rng(env_cfg["seed_split"])
    perm = rng.permutation(num_users)
    n_tr = int(env_cfg["split"]["train"] * num_users)
    n_va = int(env_cfg["split"]["val"] * num_users)
    return {
        "train": sorted(int(i) for i in perm[:n_tr]),
        "val": sorted(int(i) for i in perm[n_tr : n_tr + n_va]),
        "test": sorted(int(i) for i in perm[n_tr + n_va :]),
    }


def episode_blocked_split(
    episode_ids: np.ndarray,
    *,
    fractions: dict[str, float],
    seed: int,
) -> dict[str, list[int]]:
    """Assign whole episodes to train/val/test near target fractions by user count.

    Greedy seeded bin-fill: shuffle episodes, then place each episode into the
    split whose current user count is farthest below its target (ties broken by
    train > val > test priority).
    """
    episode_ids = np.asarray(episode_ids)
    if episode_ids.ndim != 1:
        raise ValueError("episode_ids must be 1-D")
    n = len(episode_ids)
    targets = {
        "train": int(round(fractions["train"] * n)),
        "val": int(round(fractions["val"] * n)),
        "test": n  # residual; adjusted below
        - int(round(fractions["train"] * n))
        - int(round(fractions["val"] * n)),
    }
    # target for test uses residual so totals sum to n
    targets["test"] = n - targets["train"] - targets["val"]

    uniq, counts = np.unique(episode_ids.astype(np.int64), return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))

    bins: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    sizes = {"train": 0, "val": 0, "test": 0}
    priority = ("train", "val", "test")

    for j in order:
        ep = int(uniq[j])
        c = int(counts[j])
        # choose split maximizing (target - current) / target, i.e. most underfilled
        best = None
        best_score = -1e18
        for name in priority:
            if targets[name] <= 0:
                score = -sizes[name]
            else:
                score = (targets[name] - sizes[name]) / targets[name]
            # slight priority tie-break already via iteration order when scores equal
            if score > best_score:
                best_score = score
                best = name
        assert best is not None
        bins[best].append(ep)
        sizes[best] += c

    out: dict[str, list[int]] = {}
    for name in priority:
        ep_set = set(bins[name])
        out[name] = sorted(int(i) for i, e in enumerate(episode_ids) if int(e) in ep_set)
    return out


def split_summary(
    split: dict[str, list[int]],
    episode_ids: np.ndarray,
) -> dict[str, Any]:
    """Per-split user counts, episode counts, and cross-split episode overlap."""
    episode_ids = np.asarray(episode_ids)
    summary: dict[str, Any] = {"splits": {}, "overlap_episodes": {}}
    ep_sets: dict[str, set[int]] = {}
    for name, idxs in split.items():
        eps = {int(episode_ids[i]) for i in idxs}
        ep_sets[name] = eps
        summary["splits"][name] = {
            "n_users": len(idxs),
            "n_episodes": len(eps),
            "episodes": sorted(eps),
        }
    names = list(ep_sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            summary["overlap_episodes"][f"{a}&{b}"] = sorted(ep_sets[a] & ep_sets[b])
    return summary


def make_env_split(
    env_cfg: dict,
    num_users: int,
    *,
    episode_ids: np.ndarray | None = None,
    blocked: bool | None = None,
) -> dict[str, list[int]]:
    """Dispatch IID vs episode-blocked split.

    ``blocked`` defaults to True only when episode_ids is provided AND
    env_cfg.get('episode_blocked_split') is explicitly true.
    """
    use_blocked = blocked
    if use_blocked is None:
        use_blocked = bool(env_cfg.get("episode_blocked_split", False)) and episode_ids is not None
    if use_blocked:
        if episode_ids is None or len(episode_ids) != num_users:
            raise ValueError("episode_blocked split requires episode_ids of length num_users")
        return episode_blocked_split(
            episode_ids,
            fractions=env_cfg["split"],
            seed=int(env_cfg["seed_split"]),
        )
    return iid_user_split(env_cfg, num_users)
