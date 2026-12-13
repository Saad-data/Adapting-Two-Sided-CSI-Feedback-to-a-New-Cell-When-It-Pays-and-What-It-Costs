"""Included train/test pools and collection draws (E4 episode-blocked; E2/E3 IID)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from adapt.constants import (
    E1,
    E4,
    HOLDOUT_SEED,
    INCLUSION_LOG10_H2,
    N_HOLDOUT_EPISODES,
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_cfg(root: Path) -> dict:
    return yaml.safe_load((root / "configs/default.yaml").read_text())


def uses_episode_blocking(env: str) -> bool:
    return env == E4


def episode_ids(root: Path, env: str = E4) -> np.ndarray:
    pos_path = root / "data/raw" / env / "positions.npy"
    if not pos_path.exists():
        # Synthetic singleton episode id per user (IID envs)
        n = int(np.load(root / "data/raw" / env / "H.npy", mmap_mode="r").shape[0])
        return np.arange(n, dtype=np.int64)
    pos = np.load(pos_path, mmap_mode="r")
    if pos.ndim == 1 or pos.shape[1] < 1:
        return np.arange(len(pos), dtype=np.int64)
    return np.asarray(pos[:, 0], dtype=np.int64)


def _log10_h2(root: Path, user_ids: list[int], env: str = E4) -> np.ndarray:
    H = np.load(root / "data/raw" / env / "H.npy", mmap_mode="r")
    h2 = np.sum(np.abs(np.asarray(H[user_ids])) ** 2, axis=(1, 2))
    return np.log10(np.maximum(h2, 1e-30))


def manifest_splits(root: Path, env: str = E4) -> dict:
    import csixenv.manifest as man

    return man.load(root, env)["splits"]


def included_ids(root: Path, split: str, env: str = E4) -> list[int]:
    ids = list(manifest_splits(root, env)[split])
    if env != E4:
        # E1–E3 are gain-normalized; inclusion is effectively all users.
        return [int(u) for u in ids]
    log_h2 = _log10_h2(root, ids, env)
    return [u for u, lh in zip(ids, log_h2) if lh >= INCLUSION_LOG10_H2]


def holdout_episodes(root: Path, train_pool: list[int], env: str = E4) -> set[int]:
    ep = episode_ids(root, env)
    pool_eps = sorted({int(ep[u]) for u in train_pool})
    n_hold = min(N_HOLDOUT_EPISODES, len(pool_eps))
    rng = np.random.default_rng(HOLDOUT_SEED)
    return set(int(e) for e in rng.choice(pool_eps, size=n_hold, replace=False))


def holdout_users(root: Path, train_pool: list[int], holdout: set[int], env: str = E4) -> list[int]:
    ep = episode_ids(root, env)
    return [u for u in train_pool if int(ep[u]) in holdout]


def eligible_collect_pool(
    root: Path, env: str = E4
) -> tuple[list[int], set[int], list[int]]:
    """Collection pool, holdout episode set (or sentinel), holdout/val users."""
    train = included_ids(root, "train", env)
    if uses_episode_blocking(env):
        hold = holdout_episodes(root, train, env)
        collect = [u for u in train if int(episode_ids(root, env)[u]) not in hold]
        val = holdout_users(root, train, hold, env)
        return collect, hold, val

    # IID: hold out a fixed fraction of train users as val (seeded).
    rng = np.random.default_rng(HOLDOUT_SEED)
    perm = rng.permutation(train)
    n_val = max(1, int(round(0.2 * len(train))))
    val = sorted(int(u) for u in perm[:n_val])
    collect = sorted(int(u) for u in perm[n_val:])
    # sentinel holdout set unused for episode draws
    return collect, set(), val


def load_x_e1(
    root: Path,
    user_ids: list[int] | np.ndarray,
    *,
    env: str = E4,
) -> np.ndarray:
    """s_fit-normalized beam–DCT tensors under E1 beams, shape (N, 2, 32, 64)."""
    from csixenv.baselines.pca import train_rms
    from csixenv.fitted import resolve_fitted_dir
    from csixenv.transforms import forward

    cfg = load_cfg(root)
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])
    S = np.load(resolve_fitted_dir(root, E1) / "beam_indices.npy")
    s_fit = float(train_rms(root, E1))
    uids = [int(u) for u in user_ids]
    if not uids:
        return np.zeros((0, 2, 32, 64), dtype=np.float32)
    H = np.asarray(np.load(root / "data/raw" / env / "H.npy", mmap_mode="r")[uids])
    x, _ = forward(H, S, k_dct=k_dct, panel=panel)
    return (x / s_fit).astype(np.float32)


def load_H_included_test(
    root: Path, env: str = E4
) -> tuple[np.ndarray, list[int], np.ndarray]:
    """Raw H for included test users + global ids + episode ids."""
    test_ids = included_ids(root, "test", env)
    H_all = np.load(root / "data/raw" / env / "H.npy", mmap_mode="r")
    H = np.asarray(H_all[test_ids], dtype=np.complex128)
    ep = episode_ids(root, env)[test_ids]
    return H, test_ids, ep


def draw_collection(
    root: Path,
    collect_pool: list[int],
    k: int,
    seed: int,
    holdout: set[int],
    *,
    env: str = E4,
) -> list[int]:
    from csixenv.splits import assert_subset_disjoint_from_test, draw_episode_blocked_subset

    if k > len(collect_pool):
        raise ValueError(f"k={k} > collect pool {len(collect_pool)} for {env}")
    test_ids = list(manifest_splits(root, env)["test"])
    ep = episode_ids(root, env)

    if uses_episode_blocking(env):
        users = draw_episode_blocked_subset(
            collect_pool, ep, k, seed, holdout_episodes=holdout
        )
        assert len(users) == k
        assert_subset_disjoint_from_test(
            users,
            test_ids,
            ep,
            also_train=manifest_splits(root, env)["train"],
            label=f"collect_{env}",
        )
        if any(int(ep[u]) in holdout for u in users):
            raise ValueError("collection intersected holdout episodes")
        return users

    # IID sample without replacement
    rng = np.random.default_rng(seed)
    chosen = rng.choice(collect_pool, size=k, replace=False)
    users = sorted(int(u) for u in chosen)
    overlap = set(users) & set(test_ids)
    if overlap:
        raise ValueError(f"IID collect∩test nonempty ({len(overlap)})")
    return users


def pool_summary(root: Path, env: str = E4) -> dict:
    collect, hold, val = eligible_collect_pool(root, env)
    test = included_ids(root, "test", env)
    return {
        "env": env,
        "included_train": len(included_ids(root, "train", env)),
        "collect_pool": len(collect),
        "holdout_episodes": sorted(hold),
        "holdout_users": len(val),
        "included_test": len(test),
        "k_max": len(collect),
        "episode_blocked": uses_episode_blocking(env),
    }


def shift_size(root: Path, V_e1: np.ndarray, env: str) -> dict:
    """Scalar shift diagnostics for Fig. 5 (outside energy + A NMSE on test)."""
    from adapt.subspace_swap import projector_nmse, unit_normalize

    test = included_ids(root, "test", env)
    X = load_x_e1(root, test, env=env)
    Xu = unit_normalize(X)
    outside = 1.0 - np.sum((Xu @ V_e1) ** 2, axis=1)
    nmse = projector_nmse(V_e1, X)
    return {
        "env": env,
        "mean_outside_energy": float(np.mean(outside)),
        "A_transform_nmse": float(np.mean(nmse)),
        "n_test": int(len(X)),
    }
