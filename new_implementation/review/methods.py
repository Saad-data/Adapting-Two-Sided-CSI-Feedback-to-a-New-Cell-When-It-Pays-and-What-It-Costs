"""Pure-numpy helpers for the reviewer experiments (paper path).

Completion is implemented once in ``adapt.subspace_swap.fixed_rank_swap``;
this module wraps it. Off-paper extensions (trace spike_rule, shrinkage,
Grassmann) live under ``new_implementation/archive/review_extensions/``.
"""
from __future__ import annotations

import math

import numpy as np

from adapt.subspace_swap import fixed_rank_swap, unit_normalize

# ---------------------------------------------------------------- basics


def unit_rows(X: np.ndarray) -> np.ndarray:
    return unit_normalize(X)


def top_right_sv(M: np.ndarray, q: int) -> np.ndarray:
    """Top-q right singular vectors of M as columns, shape [D, q]."""
    if q <= 0:
        return np.zeros((M.shape[1], 0))
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    return Vt[:q].T.copy()


def eps_tr_basis(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Per-user transform NMSE of the orthonormal codec V on unit rows X."""
    return 1.0 - ((X @ V) ** 2).sum(1)


def eps_tr_codec(X: np.ndarray, E: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Per-user transform NMSE of encoder E, decoder G on unit rows X."""
    Xh = (X @ E) @ G.T
    return ((X - Xh) ** 2).sum(1)


def eps_ant(eps_tr: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Antenna NMSE via the exact identity eps_ant = (1 - rho) + rho * eps_tr."""
    return (1.0 - rho) + rho * eps_tr


# ---------------------------------------------------------- quantization


def quantize_rows(X: np.ndarray, bits: int | None) -> np.ndarray:
    """Symmetric uniform quantizer, one max-abs scale per row."""
    if bits is None:
        return X
    L = 2 ** (bits - 1) - 1
    m = np.abs(X).max(1, keepdims=True)
    m = np.where(m == 0, 1.0, m)
    return np.round(X / m * L) / L * m


# ------------------------------------------------------ the main method


def completion_basis(Vs: np.ndarray, Xc: np.ndarray, q: int,
                     drop: str = "weakest", rng: np.random.Generator | None = None):
    """Source-anchored completion — thin wrapper over adapt.fixed_rank_swap.

    Returns (V_new [D, r], dropped indices, e [r]).
    """
    out = fixed_rank_swap(Vs, Xc, q, unit_norm=True, drop=drop, rng=rng)
    return out["V"], np.asarray(out["dropped_idx"], dtype=int), out["e"]


def q_grid_for(k: int, r: int, grid) -> list[int]:
    return [q for q in grid if q <= min(k, r)]


def select_q_val(Vs, Xc, Xval, grid):
    """q* chosen on held-out rows (ties -> smallest q). Returns q, curve."""
    k, r = Xc.shape[0], Vs.shape[1]
    curve = {}
    for q in q_grid_for(k, r, grid):
        V, _, _ = completion_basis(Vs, Xc, q)
        curve[q] = float(eps_tr_basis(Xval, V).mean())
    q_best = min(curve, key=lambda q: (curve[q], q))
    return q_best, curve


# ------------------------------------------------------------- baselines


def target_pca(Xc: np.ndarray, r: int) -> np.ndarray:
    """Uncentered target PCA at rank min(k, r). Feedback size is min(k, r)."""
    return top_right_sv(Xc, min(Xc.shape[0], r))


# ------------------------------------------------- basis quantization


def quantized_codec(Vs, Xc, q, b_w, decoder: str):
    """Completion basis with the q broadcast columns quantized at b_w bits."""
    V, _, _ = completion_basis(Vs, Xc, q)
    r = Vs.shape[1]
    VK, Q = V[:, : r - q], V[:, r - q:]
    Qh = quantize_rows(Q.T, b_w).T if q > 0 else Q
    E = np.hstack([VK, Qh])
    orth_err = float(np.linalg.norm(E.T @ E - np.eye(r)))
    if decoder == "reorth":
        E = np.linalg.qr(E)[0]
        return E, E, orth_err
    if decoder == "transpose":
        return E, E, orth_err
    raise ValueError(decoder)


# ------------------------------------------------------------ cost model

D_DEFAULT = 4096
P_ENC = 525_010
SCALE_BITS = 0


def bits_collect(n: int, D: int, b_c: int) -> int:
    return n * (D * b_c + SCALE_BITS)


def bits_broadcast(q: int, D: int, b_w: int, r: int, with_index=True) -> int:
    idx = math.ceil(math.log2(r)) if with_index else 0
    return q * (D * b_w + SCALE_BITS + idx)


def cost(protocol: str, *, k: int, D: int, r: int, b_c: int, b_w: int,
         q: int = 0, n_val: int = 0) -> dict:
    """Total cell bits. n_val > 0 charges held-out collection to the method."""
    up = bits_collect(k + n_val, D, b_c)
    if protocol in ("completion", "target_pca"):
        down = bits_broadcast(q, D, b_w, r, with_index=(protocol == "completion"))
    elif protocol in ("full_basis",):
        down = bits_broadcast(r, D, b_w, r, with_index=False)
    elif protocol == "W":
        down = P_ENC * b_w
    elif protocol == "none":
        up, down = 0, 0
    else:
        raise ValueError(protocol)
    return dict(uplink_bits=int(up), downlink_bits=int(down), total_bits=int(up + down),
                n_collected=k + n_val, n_val=int(n_val))


# ------------------------------------------------------- paired bootstrap


def paired_cluster_bootstrap(d: np.ndarray, ep: np.ndarray, B=2000, seed=0) -> dict:
    """Paired difference d_u (method - baseline) per test user.

    Reports both weightings. Paper Table I uses episode_weighted
    (``adapt.stats.paired_episode_delta_ci``). Review tables emphasize
    user_weighted.
    """
    eps = np.unique(ep)
    groups = [np.flatnonzero(ep == e) for e in eps]
    sums = np.array([d[g].sum() for g in groups])
    cnts = np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(eps), size=(B, len(eps)))
    uw = sums[draw].sum(1) / cnts[draw].sum(1)
    em = sums / cnts
    ew = em[draw].mean(1)
    pct = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return dict(
        weighting="both",
        primary_for_review_tables="user_weighted",
        primary_for_paper_table_I="episode_weighted",
        user_weighted=float(d.mean()),
        user_weighted_ci=pct(uw),
        episode_weighted=float(em.mean()),
        episode_weighted_ci=pct(ew),
        n_users=int(len(d)),
        n_episodes=int(len(eps)),
    )
