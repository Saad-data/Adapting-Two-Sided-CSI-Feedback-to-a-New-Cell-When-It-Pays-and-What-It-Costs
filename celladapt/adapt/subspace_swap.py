"""Fixed-rank cell-level subspace swap (closed-form)."""

from __future__ import annotations

from typing import Any

import numpy as np

from adapt.constants import D, RANK


def unit_normalize(X: np.ndarray, eps: float = 1e-30) -> np.ndarray:
    """Row-normalize to unit ℓ2; X is (N, D) or (N, 2, Nb, K)."""
    Xf = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    norms = np.linalg.norm(Xf, axis=1, keepdims=True)
    return Xf / np.maximum(norms, eps)


def orthonormal_basis_from_svd(X: np.ndarray, r: int = RANK) -> np.ndarray:
    """Uncentered economy SVD → V with shape (D, r)."""
    Xf = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    _, _, Vt = np.linalg.svd(Xf, full_matrices=False)
    r = min(int(r), Vt.shape[0], Xf.shape[1])
    return Vt[:r].T.copy()


def source_energies(V: np.ndarray, X_unit: np.ndarray) -> np.ndarray:
    """e_j = mean_u (v_jᵀ x̃_u)² for columns of V."""
    Z = X_unit @ V  # (N, r)
    return np.mean(Z**2, axis=0)


def projector_nmse(V: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Per-user transform NMSE of orthonormal projector VVᵀ on (possibly unnormalized) X."""
    Xf = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    rec = Xf @ V @ V.T
    num = np.sum((Xf - rec) ** 2, axis=1)
    den = np.sum(Xf**2, axis=1) + 1e-30
    return num / den


def fixed_rank_swap(
    V: np.ndarray,
    X_collect: np.ndarray,
    q: int,
    *,
    unit_norm: bool = True,
    drop: str = "weakest",
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Replace q source directions with residual target PCs (canonical completion).

    Parameters
    ----------
    V : (D, r) orthonormal source basis
    X_collect : (k, ...) collected tensors (E1-normalized beam–DCT)
    q : number of directions to swap; 0 returns V unchanged
    unit_norm : if True, estimate covariance on row-normalized tensors
    drop : 'weakest' (default) or 'random' (ablation)
    rng : required for drop='random'
    """
    V = np.asarray(V, dtype=np.float64)
    D_, r = V.shape
    if D_ != D:
        raise ValueError(f"expected D={D}, got {D_}")
    if not (0 <= q <= r):
        raise ValueError(f"q={q} out of range for r={r}")

    Xf = np.asarray(X_collect, dtype=np.float64).reshape(len(X_collect), -1)
    if Xf.shape[0] == 0 and q > 0:
        raise ValueError("empty collection with q>0")
    Xu = unit_normalize(Xf) if unit_norm else Xf

    if q == 0 or Xf.shape[0] == 0:
        return {
            "V": V.copy(),
            "q": 0,
            "dropped_idx": [],
            "e": source_energies(V, Xu) if len(Xu) else np.zeros(r),
            "G_hat": 0.0,
            "singvals_resid": np.zeros(0),
        }

    e = source_energies(V, Xu)
    if drop == "weakest":
        order = np.argsort(e, kind="stable")
    elif drop == "random":
        order = (rng or np.random.default_rng(0)).permutation(r)
    else:
        raise ValueError(drop)
    dropped, keep = order[:q], np.sort(order[q:])
    V_K = V[:, keep]  # (D, r-q)

    # Residual after projecting out kept directions.
    R = Xu - (Xu @ V_K) @ V_K.T  # (k, D)
    if min(R.shape) == 0:
        raise RuntimeError("empty residual")
    _, s, Vt = np.linalg.svd(R, full_matrices=False)
    n_take = min(q, Vt.shape[0])
    Q = Vt[:n_take].T  # (D, n_take)
    Q = Q - V_K @ (V_K.T @ Q)
    Q, _ = np.linalg.qr(Q, mode="reduced")
    Q = Q[:, :n_take]

    V_new = np.concatenate([V_K, Q], axis=1)
    V_new, _ = np.linalg.qr(V_new, mode="reduced")
    if V_new.shape[1] < r:
        raise RuntimeError(f"V' has {V_new.shape[1]} < r={r}")

    g_hat = float(np.sum(s[:n_take] ** 2) / max(len(Xu), 1) - np.sum(e[dropped]))

    return {
        "V": V_new[:, :r],
        "q": int(n_take),
        "dropped_idx": [int(i) for i in dropped],
        "e": e,
        "G_hat": g_hat,
        "singvals_resid": s[:n_take].astype(np.float64),
    }


def make_projector_codec(V: np.ndarray):
    """Numpy codec: x ↦ VVᵀx (matches deployment.make_linear_codec with We=Vᵀ, Wd=V)."""
    V = np.asarray(V, dtype=np.float64)

    def codec(x: np.ndarray) -> np.ndarray:
        shape = x.shape
        flat = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
        rec = (flat @ V) @ V.T
        return rec.reshape(shape).astype(np.float32)

    return codec


def quantize_matrix(M: np.ndarray, bits: int) -> np.ndarray:
    """Uniform per-matrix min/max quantization to `bits` (simulate broadcast/upload)."""
    if bits >= 32:
        return np.asarray(M, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    lo, hi = float(M.min()), float(M.max())
    if hi <= lo:
        return M.copy()
    levels = (1 << bits) - 1
    q = np.round((M - lo) / (hi - lo) * levels)
    return lo + q / levels * (hi - lo)
