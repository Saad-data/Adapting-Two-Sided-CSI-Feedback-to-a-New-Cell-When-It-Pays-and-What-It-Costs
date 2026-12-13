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


def episode_count_blocked_split(
    episode_ids: np.ndarray,
    *,
    n_episodes: dict[str, int],
    seed: int,
) -> dict[str, list[int]]:
    """Assign whole episodes to train/val/test by exact episode counts.

    Shuffles unique episode ids with ``seed``, then takes contiguous blocks
    train → val → test of sizes ``n_episodes[name]``. Requires
    ``sum(n_episodes.values()) == n_unique_episodes``.
    """
    episode_ids = np.asarray(episode_ids)
    if episode_ids.ndim != 1:
        raise ValueError("episode_ids must be 1-D")
    uniq = np.unique(episode_ids.astype(np.int64))
    n_tr = int(n_episodes["train"])
    n_va = int(n_episodes["val"])
    n_te = int(n_episodes["test"])
    if n_tr + n_va + n_te != len(uniq):
        raise ValueError(
            f"split_episodes sum {n_tr + n_va + n_te} != {len(uniq)} unique episodes"
        )
    rng = np.random.default_rng(seed)
    order = rng.permutation(uniq)
    bins = {
        "train": set(int(e) for e in order[:n_tr]),
        "val": set(int(e) for e in order[n_tr : n_tr + n_va]),
        "test": set(int(e) for e in order[n_tr + n_va :]),
    }
    out: dict[str, list[int]] = {}
    for name in ("train", "val", "test"):
        out[name] = sorted(
            int(i) for i, e in enumerate(episode_ids) if int(e) in bins[name]
        )
    return out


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


def draw_episode_blocked_subset(
    user_indices: list[int] | np.ndarray,
    episode_ids: np.ndarray,
    k: int,
    seed: int,
    *,
    holdout_episodes: set[int] | None = None,
    min_episodes: int = 2,
) -> list[int]:
    """Draw exactly ``k`` users from an episode-blocked pool (Phase 3).

    Permutes eligible episodes, then takes the smallest prefix whose **actual**
    user counts sum to ≥ k (no fixed users-per-episode hint). Samples ``k``
    users without replacement from that pool. Raises if fewer than ``k``
    eligible users exist. Never draws from ``holdout_episodes``.
    """
    user_indices = [int(i) for i in user_indices]
    episode_ids = np.asarray(episode_ids)
    if k <= 0:
        return []
    holdout = holdout_episodes or set()
    eligible = [u for u in user_indices if int(episode_ids[u]) not in holdout]
    if k > len(eligible):
        raise ValueError(f"k={k} exceeds eligible pool size {len(eligible)}")
    rng = np.random.default_rng(seed)
    # Episode order + per-episode counts among eligible users only.
    eps = np.unique([int(episode_ids[u]) for u in eligible])
    eps = rng.permutation(eps)
    counts = {int(e): 0 for e in eps}
    for u in eligible:
        counts[int(episode_ids[u])] += 1
    chosen_eps: set[int] = set()
    n_users = 0
    for e in eps:
        chosen_eps.add(int(e))
        n_users += counts[int(e)]
        if len(chosen_eps) >= min_episodes and n_users >= k:
            break
    pool = [u for u in eligible if int(episode_ids[u]) in chosen_eps]
    if len(pool) < k:
        raise ValueError(
            f"could not form pool of size {k} from episodes "
            f"(got {len(pool)} users in {len(chosen_eps)} episodes)"
        )
    chosen = rng.choice(pool, size=k, replace=False)
    out = sorted(int(i) for i in chosen)
    if len(out) != k:
        raise AssertionError(f"subset size {len(out)} != requested k={k}")
    return out


def max_episode_blocked_k(
    user_indices: list[int] | np.ndarray,
    episode_ids: np.ndarray,
    *,
    n_holdout_episodes: int = 2,
    holdout_seed: int = 0,
) -> int:
    """Largest k drawable after holding out ``n_holdout_episodes`` for val."""
    user_indices = [int(i) for i in user_indices]
    episode_ids = np.asarray(episode_ids)
    if not user_indices:
        return 0
    pool_eps = sorted({int(episode_ids[u]) for u in user_indices})
    n_hold = min(int(n_holdout_episodes), len(pool_eps))
    if n_hold <= 0:
        return len(user_indices)
    rng = np.random.default_rng(holdout_seed)
    holdout = set(int(e) for e in rng.choice(pool_eps, size=n_hold, replace=False))
    return sum(1 for u in user_indices if int(episode_ids[u]) not in holdout)


def assert_subset_disjoint_from_test(
    subset_user_ids: list[int] | np.ndarray,
    test_user_ids: list[int] | np.ndarray,
    episode_ids: np.ndarray,
    *,
    also_train: list[int] | np.ndarray | None = None,
    label: str = "adaptation",
) -> None:
    """Reviewer check: adaptation ∩ test = ∅ (users and episodes).

    Optionally also assert ``also_train ∩ test = ∅`` for a Phase-3 train draw.
    File-hash ``manifest.assert_disjoint`` does not catch same-env user overlap.
    """
    sub = {int(u) for u in subset_user_ids}
    test = {int(u) for u in test_user_ids}
    overlap_u = sub & test
    if overlap_u:
        raise ValueError(
            f"{label}∩test user overlap ({len(overlap_u)} ids), e.g. {sorted(overlap_u)[:5]}"
        )
    ep = np.asarray(episode_ids)
    sub_eps = {int(ep[u]) for u in sub}
    test_eps = {int(ep[u]) for u in test}
    overlap_e = sub_eps & test_eps
    if overlap_e:
        raise ValueError(
            f"{label}∩test episode overlap ({sorted(overlap_e)}) — episode blocking failed"
        )
    if also_train is not None:
        tr = {int(u) for u in also_train}
        ov = tr & test
        if ov:
            raise ValueError(f"train∩test user overlap ({len(ov)} ids)")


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
        if env_cfg.get("split_episodes") is not None:
            return episode_count_blocked_split(
                episode_ids,
                n_episodes=env_cfg["split_episodes"],
                seed=int(env_cfg["seed_split"]),
            )
        return episode_blocked_split(
            episode_ids,
            fractions=env_cfg["split"],
            seed=int(env_cfg["seed_split"]),
        )
    return iid_user_split(env_cfg, num_users)
