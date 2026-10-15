"""Data context for the reviewer experiments.

Loads, once, every array the experiments need, through the parent
pipeline's documented APIs (csixenv.manifest, transforms.forward,
fitted / pca.train_rms, eval.bootstrap.test_episode_ids). Nothing here
fits anything on target test data.

Two choices could differ from new_implementation/scripts/02_run_cell_swap.py.
gate.py checks both against the logged numbers before any result is written:

  SOURCE_FIT   how V_s was fitted on E1 train ('unit' rows or 'raw' rows)
  draw_subset  how the k collected users are drawn for a subset seed.
               Default = adapt.pools.draw_collection (episode-blocked on
               E4; IID on E2/E3). Override via DRAW_FN((ctx,k,seed)->pos).

Run from the repo root with PYTHONPATH=src:new_implementation:.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from review.methods import unit_rows, top_right_sv

ROOT = Path(os.environ.get("CSI_ROOT", ".")).resolve()
RANK = 128
K_DCT = 64
INCLUSION_LOG10_H2 = -13.0
HOLDOUT_EPISODES = (34, 41)
# Frozen adapt/ pipeline fits V_s on s_fit-scaled (not unit) rows — same as 'raw'.
SOURCE_FIT = os.environ.get("REVIEW_SOURCE_FIT", "raw")   # or 'unit'
DRAW_FN: Callable | None = None                             # optional override; default = adapt draw

EXPECTED = dict(included_train=2115, collect_pool=2027, holdout_users=88,
                included_test=1007)


@dataclass
class Ctx:
    env: str
    Vs: np.ndarray            # [D, r] source basis
    Xs: np.ndarray            # [n_s, D] E1 train unit rows (for shrinkage)
    X_pool: np.ndarray        # [n_pool, D] collectable target rows (unit)
    ep_pool: np.ndarray
    X_val: np.ndarray         # [88, D] held-out episodes (unit)
    X_test: np.ndarray        # [n_test, D] included test rows (unit)
    rho_test: np.ndarray
    ep_test: np.ndarray
    represent: Callable       # H [n,64,256] -> unit rows [n, D] under E1 prep
    H_pool: Callable          # positions -> H for the pool (lazy, for noise)
    H_val: Callable
    meta: dict = field(default_factory=dict)

    @property
    def D(self):
        return self.Vs.shape[0]

    @property
    def r(self):
        return self.Vs.shape[1]


# ------------------------------------------------------------------ helpers


def _forward_unit(H, S, chunk=256):
    """E1-prep representation, flattened and unit-normalized, plus rho."""
    from csixenv.transforms import forward
    xs, rhos = [], []
    for i in range(0, len(H), chunk):
        Hc = np.asarray(H[i:i + chunk])
        x, s_u = forward(Hc, S, K_DCT)
        x = x.reshape(len(x), -1).astype(np.float64)
        nx2 = (x ** 2).sum(1)
        h2 = (np.abs(Hc) ** 2).sum((1, 2))
        rhos.append(nx2 * np.asarray(s_u, np.float64).reshape(-1) ** 2 / np.maximum(h2, 1e-300))
        xs.append(unit_rows(x))
    return np.vstack(xs), np.concatenate(rhos)


def _log10_h2(H, idx, chunk=512):
    out = np.empty(len(idx))
    for i in range(0, len(idx), chunk):
        Hc = np.asarray(H[idx[i:i + chunk]])
        out[i:i + chunk] = np.log10(np.maximum((np.abs(Hc) ** 2).sum((1, 2)), 1e-300))
    return out


def _episodes(env, idx):
    from csixenv.eval.bootstrap import test_episode_ids
    return np.asarray(test_episode_ids(ROOT, env, list(map(int, idx))))


def _source(S):
    """E1 train rows under E1 prep and the source basis V_s."""
    from csixenv import manifest
    m = manifest.load(ROOT, "e1_umi")
    idx = np.asarray(manifest.subset_indices(m, "train"))
    H = np.load(ROOT / "data/raw/e1_umi/H.npy", mmap_mode="r")
    Xs, _ = _forward_unit(H[idx], S)
    if SOURCE_FIT == "unit":
        Vs = top_right_sv(Xs, RANK)
    elif SOURCE_FIT == "raw":
        from csixenv.transforms import forward
        x, _ = forward(np.asarray(H[idx]), S, K_DCT)
        Vs = top_right_sv(x.reshape(len(x), -1).astype(np.float64), RANK)
    else:
        raise ValueError(SOURCE_FIT)
    return Xs, Vs


def _e1_prep():
    from csixenv.fitted import resolve_fitted_dir
    S = np.load(Path(resolve_fitted_dir(ROOT, "e1_umi")) / "beam_indices.npy")
    return S


# --------------------------------------------------------------- E4 loader


def load_e4() -> Ctx:
    from csixenv import manifest
    env = "e4_raymobtime"
    S = _e1_prep()
    Xs, Vs = _source(S)

    m = manifest.load(ROOT, env)
    tr = np.asarray(manifest.subset_indices(m, "train"))
    te = np.asarray(manifest.subset_indices(m, "test"))
    H = np.load(ROOT / f"data/raw/{env}/H.npy", mmap_mode="r")

    tr = tr[_log10_h2(H, tr) >= INCLUSION_LOG10_H2]
    te = te[_log10_h2(H, te) >= INCLUSION_LOG10_H2]
    ep_tr, ep_te = _episodes(env, tr), _episodes(env, te)
    hold = np.isin(ep_tr, HOLDOUT_EPISODES)
    pool, val = tr[~hold], tr[hold]

    counts = dict(included_train=len(tr), collect_pool=len(pool),
                  holdout_users=len(val), included_test=len(te))
    for key, want in EXPECTED.items():
        if counts[key] != want:
            raise AssertionError(f"{key}={counts[key]} but freeze_status has {want}")

    X_pool, _ = _forward_unit(H[pool], S)
    X_val, _ = _forward_unit(H[val], S)
    X_test, rho = _forward_unit(H[te], S)
    represent = lambda Hn: _forward_unit(Hn, S)[0]
    return Ctx(env=env, Vs=Vs, Xs=Xs, X_pool=X_pool, ep_pool=ep_tr[~hold],
               X_val=X_val, X_test=X_test, rho_test=rho, ep_test=ep_te,
               represent=represent,
               H_pool=lambda pos: np.asarray(H[pool[pos]]),
               H_val=lambda: np.asarray(H[val]),
               meta=dict(counts=counts, pool_ids=pool, test_ids=te, val_ids=val,
                         holdout_episodes=list(HOLDOUT_EPISODES),
                         S=S, source_fit=SOURCE_FIT))


# -------------------------------------------------------------- subset draw


def _guide_draw(ctx: Ctx, k: int, seed: int) -> np.ndarray:
    """Episode-blocked draw, guide Step 3.1 (pandas sample, same seed)."""
    import pandas as pd
    df = pd.DataFrame({"pos": np.arange(len(ctx.ep_pool)), "episode_id": ctx.ep_pool})
    rng = np.random.default_rng(seed)
    eps = rng.permutation(df.episode_id.unique())
    n_eps = max(2, min(len(eps), int(np.ceil(k / 40))))
    sub = df[df.episode_id.isin(eps[:n_eps])]
    return sub.sample(n=min(k, len(sub)), random_state=seed).pos.to_numpy()


def _adapt_draw(ctx: Ctx, k: int, seed: int) -> np.ndarray:
    """Match new_implementation/adapt/pools.draw_collection (frozen Stage-1)."""
    from adapt.pools import draw_collection, repo_root

    root = repo_root()
    pool_ids = [int(u) for u in ctx.meta["pool_ids"]]
    hold = set(int(e) for e in ctx.meta.get("holdout_episodes", HOLDOUT_EPISODES))
    users = draw_collection(root, pool_ids, k, seed, hold, env=ctx.env)
    id2pos = {int(u): i for i, u in enumerate(pool_ids)}
    return np.asarray([id2pos[int(u)] for u in users], dtype=np.int64)


def draw_subset(ctx: Ctx, k: int, seed: int) -> np.ndarray:
    """Positions into ctx.X_pool. Every site uses adapt.pools.draw_collection."""
    n = len(ctx.ep_pool)
    if k >= n:
        return np.arange(n)
    fn = DRAW_FN or _adapt_draw
    return fn(ctx, k, seed)


# ---------------------------------------------------------- synthetic ctx


def load_synthetic(D=4096, r=128, n_spikes=60, seed=0, n_pool=2027) -> Ctx:
    """Spiked toy data with the real shapes. Used only to smoke-test code."""
    rng = np.random.default_rng(seed)
    Bs = np.linalg.qr(rng.standard_normal((D, 200)))[0]
    Xs = unit_rows((rng.standard_normal((1400, 200)) * np.linspace(3, .3, 200)) @ Bs.T
                   + .05 * rng.standard_normal((1400, D)))
    Vs = top_right_sv(Xs, r)
    Bt = np.linalg.qr(np.hstack([Bs[:, :80], rng.standard_normal((D, n_spikes))]))[0]
    def gen(n):
        c = rng.standard_normal((n, Bt.shape[1])) * np.linspace(2.5, .4, Bt.shape[1])
        return c @ Bt.T + .03 * rng.standard_normal((n, D))
    Xp, Xv, Xt = unit_rows(gen(n_pool)), unit_rows(gen(88)), unit_rows(gen(1007))
    ep_pool = rng.integers(0, 30, n_pool)
    return Ctx(env="synthetic", Vs=Vs, Xs=Xs, X_pool=Xp, ep_pool=ep_pool, X_val=Xv,
               X_test=Xt, rho_test=np.full(1007, .947), ep_test=rng.integers(0, 16, 1007),
               represent=unit_rows, H_pool=lambda pos: Xp[pos], H_val=lambda: Xv,
               meta=dict(synthetic=True))


SIONNA = {"e2": "e2_uma", "e3": "e3_rma"}
# outside energy of the test rows under V_s, from headline.md (Fig. 5 shift axis)
LOGGED_OUTSIDE = {"e2_uma": 0.627, "e3_rma": 0.395, "e4_raymobtime": 0.537}


def load_sionna(key: str) -> Ctx:
    """E2/E3 with the Stage-1 split: seeded 20% IID held-out (70), 80% collectable (280).

    Same ``eligible_collect_pool`` as scripts 06/08/09. Bootstrap treats each
    test user as its own cluster (no driving episodes).
    """
    from adapt.pools import eligible_collect_pool
    from csixenv import manifest

    env = SIONNA[key]
    S = _e1_prep()
    Xs, Vs = _source(S)
    m = manifest.load(ROOT, env)
    te = np.asarray(manifest.subset_indices(m, "test"), dtype=np.int64)

    collect, hold, val_users = eligible_collect_pool(ROOT, env)
    pool = np.asarray(collect, dtype=np.int64)
    val = np.asarray(val_users, dtype=np.int64)
    assert len(pool) == 280 and len(val) == 70, (len(pool), len(val))
    assert not set(pool.tolist()) & set(val.tolist())
    assert not set(val.tolist()) & set(te.tolist())
    assert sorted(val.tolist())[:5] == [0, 8, 32, 53, 59], (
        f"held-out ids differ from Stage-1: {sorted(val.tolist())[:5]}"
    )

    H = np.load(ROOT / f"data/raw/{env}/H.npy", mmap_mode="r")
    X_pool, _ = _forward_unit(H[pool], S)
    X_val, _ = _forward_unit(H[val], S)
    X_test, rho = _forward_unit(H[te], S)
    return Ctx(
        env=env, Vs=Vs, Xs=Xs, X_pool=X_pool, ep_pool=np.arange(len(pool)),
        X_val=X_val, X_test=X_test, rho_test=rho, ep_test=np.arange(len(te)),
        represent=lambda Hn: _forward_unit(Hn, S)[0],
        H_pool=lambda pos: np.asarray(H[pool[np.asarray(pos)]]),
        H_val=lambda: np.asarray(H[val]),
        meta=dict(
            counts=dict(pool=len(pool), val=len(val), test=len(te)),
            pool_ids=pool, val_ids=val,
            holdout_episodes=sorted(int(e) for e in hold),
            source_fit=SOURCE_FIT,
        ),
    )


def load(env: str) -> Ctx:
    if env == "e4":
        return load_e4()
    if env in SIONNA:
        return load_sionna(env)
    if env == "synthetic":
        return load_synthetic()
    raise ValueError(env)
