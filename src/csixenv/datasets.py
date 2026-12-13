"""PyTorch datasets with mandatory manifest verification."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from csixenv import manifest
from csixenv.fitted import DEFAULT_FIT_ID, resolve_processed_env_dir

SubsetName = Literal["train", "val", "test", "adaptation"]


class CSIDataset:
    """Load beam-DCT tensors for a frozen manifest subset.

  Verification runs in ``__init__`` (no torch required). Torch is imported
  lazily inside ``__getitem__``.
    """

    def __init__(
        self,
        root: str | Path,
        env_id: str,
        subset: SubsetName | str,
        *,
        fit_id: str = DEFAULT_FIT_ID,
    ):
        self.root = Path(root).resolve()
        self.env_id = env_id
        self.subset = subset
        self.fit_id = fit_id
        self.manifest = manifest.load(self.root, env_id)
        manifest.verify(self.root, env_id, self.manifest)
        self.indices = manifest.subset_indices(self.manifest, subset)
        proc_dir = resolve_processed_env_dir(self.root, env_id, fit_id)
        x_path = proc_dir / "x.npy"
        self._x = np.load(x_path, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        import torch

        user = self.indices[idx]
        x = np.array(self._x[user], dtype=np.float32, copy=True)
        return torch.from_numpy(x), user

    @property
    def num_users(self) -> int:
        return int(self._x.shape[0])

    def numpy(self) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Return (x, user_scale, indices) for the frozen subset without torch."""
        idx = self.indices
        x = np.array(self._x[idx], dtype=np.float32, copy=True)
        proc_dir = resolve_processed_env_dir(self.root, self.env_id, self.fit_id)
        user_scale = np.array(
            np.load(proc_dir / "user_scale.npy", mmap_mode="r")[idx],
            dtype=np.float64,
            copy=True,
        )
        return x, user_scale, idx


class FewShotDataset(CSIDataset):
    """Legacy IID *k*-shot from the frozen adaptation pool.

    Seeds only reshuffle optimizer noise when the same k users are reused
    across seeds — do **not** use this for Phase 3 paper numbers. Prefer
    ``EpisodeBlockedSubsetDataset`` (guide ``draw_subset``).
    """

    def __init__(
        self,
        root: str | Path,
        env_id: str,
        k: int,
        seed: int,
        *,
        fit_id: str = DEFAULT_FIT_ID,
    ):
        super().__init__(root, env_id, subset="adaptation", fit_id=fit_id)
        pool = self.indices
        if k > len(pool):
            raise ValueError(f"k={k} exceeds adaptation pool size {len(pool)}")
        rng = np.random.default_rng(seed)
        chosen = rng.choice(pool, size=k, replace=False)
        self.indices = sorted(int(i) for i in chosen)
        self.k = k
        self.seed = seed
        self.mode = "iid_adaptation"


class EpisodeBlockedSubsetDataset(CSIDataset):
    """Phase 3 episode-blocked k-user subset (independent subset seeds).

    Draws from the frozen ``train`` split (34 E4 episodes), holding out
    ``n_holdout_episodes`` train episodes for adaptation validation.
    """

    def __init__(
        self,
        root: str | Path,
        env_id: str,
        k: int,
        subset_seed: int,
        *,
        fit_id: str = DEFAULT_FIT_ID,
        pool_subset: SubsetName | str = "train",
        n_holdout_episodes: int = 2,
        holdout_seed: int = 0,
    ):
        from csixenv.splits import draw_episode_blocked_subset

        super().__init__(root, env_id, subset=pool_subset, fit_id=fit_id)
        pos = np.load(self.root / "data/raw" / env_id / "positions.npy", mmap_mode="r")
        # Full-env episode vector so indices into H align.
        episode_ids = np.asarray(pos[:, 0], dtype=np.int64)
        pool = self.indices
        pool_eps = sorted({int(episode_ids[u]) for u in pool})
        rng = np.random.default_rng(holdout_seed)
        holdout = set(int(e) for e in rng.choice(pool_eps, size=min(n_holdout_episodes, len(pool_eps)), replace=False))
        self.indices = draw_episode_blocked_subset(
            pool, episode_ids, k, subset_seed, holdout_episodes=holdout
        )
        self.k = k
        self.seed = subset_seed
        self.subset_seed = subset_seed
        self.holdout_episodes = sorted(holdout)
        self.mode = "episode_blocked_train"


def loader(
    root: str | Path,
    env_id: str,
    subset: SubsetName | str,
    *,
    fit_id: str = DEFAULT_FIT_ID,
    few_shot_k: int | None = None,
    few_shot_seed: int | None = None,
    episode_blocked: bool = False,
):
    """Factory: standard subset or few-shot / episode-blocked adaptation subset."""
    if few_shot_k is not None:
        if few_shot_seed is None:
            raise ValueError("few_shot_seed required when few_shot_k is set")
        if episode_blocked:
            return EpisodeBlockedSubsetDataset(
                root, env_id, k=few_shot_k, subset_seed=few_shot_seed, fit_id=fit_id
            )
        return FewShotDataset(root, env_id, k=few_shot_k, seed=few_shot_seed, fit_id=fit_id)
    return CSIDataset(root, env_id, subset=subset, fit_id=fit_id)


class PrecodingDataset:
    """Manifest-verified dataset returning normalized x, raw H, and user_scale."""

    def __init__(
        self,
        root: str | Path,
        env_id: str,
        subset: SubsetName | str,
        train_rms: float,
        *,
        fit_id: str = DEFAULT_FIT_ID,
    ):
        self.base = CSIDataset(root, env_id, subset, fit_id=fit_id)
        self.train_rms = float(train_rms)
        raw = self.base.root / "data/raw" / env_id / "H.npy"
        proc_dir = resolve_processed_env_dir(self.base.root, env_id, fit_id)
        self._H = np.load(raw, mmap_mode="r")
        self._user_scale = np.load(proc_dir / "user_scale.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        import torch

        x, user = self.base[idx]
        h = np.array(self._H[user], dtype=np.complex64, copy=True)
        us = float(self._user_scale[user])
        return x / self.train_rms, torch.from_numpy(h), us, user


class UserGroupBatchSampler:
    """Yield disjoint user groups of fixed size for multi-user precoding losses."""

    def __init__(self, num_samples: int, group_size: int, seed: int = 0):
        if group_size < 1:
            raise ValueError("group_size must be >= 1")
        if num_samples < group_size:
            raise ValueError("not enough samples for one group")
        self.num_samples = num_samples
        self.group_size = group_size
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples // self.group_size

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(self.num_samples)
        n = self.group_size
        for start in range(0, len(perm) - n + 1, n):
            yield perm[start : start + n].tolist()


def precoding_collate(batch):
    import torch

    xs, hs, scales, users = zip(*batch)
    return (
        torch.stack(xs),
        torch.stack(hs),
        torch.tensor(scales, dtype=torch.float32),
        list(users),
    )
