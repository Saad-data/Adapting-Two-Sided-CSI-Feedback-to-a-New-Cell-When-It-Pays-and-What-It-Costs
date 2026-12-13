"""Closed-form subspace baselines and cross-validation helpers (pure numpy).

Self-contained on purpose: it uses only the stable helpers of review.methods
(unit_rows, quantize_rows, eps_tr_basis, eps_ant, completion_basis,
top_right_sv) so it does not depend on archived code.

TL-PCA (Hendy & Dar, arXiv 2410.10805), both closed form:
  TL-PCA-P  top-r eigenvectors of  St + alpha * U_m U_m^T,   U_m = top-m source directions
  TL-PCA-D  top-r eigenvectors of  St + alpha * Ss,          Ss = source second moment
St = Xc^T Xc / k and Ss = Xs^T Xs / n_s are uncentered second moments of
unit rows, the quantity the codec error 1 - ||V^T x||^2 measures.

Both are computed exactly inside a small joint basis Z that spans every
matrix involved, so no D x D eigendecomposition is formed. When the matrix
has fewer than r nonzero eigenvalues, the remaining directions are taken
from Z (zero eigenvalue, so any choice is an exact maximizer); Z contains
span(V_s) or span(Xs), which fills them with source directions and favors
TL-PCA rather than penalizing it.
"""
from __future__ import annotations

import math

import numpy as np

from review import methods as M

ALPHA_GRID = [0.01, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0, 1000.0]  # TL-PCA paper grid


def m_grid(r: int) -> list[int]:
    return sorted({math.ceil(0.2 * r), math.ceil(0.5 * r), math.ceil(0.8 * r), r})


def _joint_basis(B: np.ndarray, Xc: np.ndarray) -> np.ndarray:
    """Orthonormal [B, Q] spanning span(B) + row-span(Xc); B orthonormal [D, m]."""
    P = Xc - (Xc @ B) @ B.T
    Q, R = np.linalg.qr(P.T)
    good = np.abs(np.diag(R)) > 1e-10 * max(1.0, np.abs(np.diag(R)).max(initial=0))
    return np.hstack([B, Q[:, good]])


def _top_r(Z: np.ndarray, Mz: np.ndarray, r: int) -> np.ndarray:
    n = Mz.shape[0]
    if n < r:
        raise ValueError(f"joint basis has {n} < r = {r} columns")
    _, U = np.linalg.eigh((Mz + Mz.T) / 2)  # ascending; full solve is robust and n is small
    return Z @ U[:, ::-1][:, :r]


class TLPCA_P:
    """TL-PCA-P for one collected set Xc; reuse across (alpha, m)."""

    def __init__(self, Vs: np.ndarray, Xc: np.ndarray):
        self.r = Vs.shape[1]
        self.Z = _joint_basis(Vs, Xc)  # Vs columns first, ordered by source energy
        C = Xc @ self.Z
        self.St = C.T @ C / Xc.shape[0]

    def basis(self, alpha: float, m: int) -> np.ndarray:
        Mz = self.St.copy()
        idx = np.arange(m)  # U_m = first m columns of Z (= Vs[:, :m])
        Mz[idx, idx] += alpha
        return _top_r(self.Z, Mz, self.r)


class SourceMoment:
    """Eigen-factor of Ss = Xs^T Xs / n_s, computed once per site."""

    def __init__(self, Xs: np.ndarray, tol: float = 1e-12):
        _, s, Wt = np.linalg.svd(Xs, full_matrices=False)
        keep = s ** 2 > tol * s[0] ** 2
        self.W = Wt[keep].T
        self.ls = s[keep] ** 2 / Xs.shape[0]


class TLPCA_D:
    """TL-PCA-D for one collected set Xc; reuse across alpha."""

    def __init__(self, src: SourceMoment, Xc: np.ndarray, r: int):
        self.r = r
        self.Z = _joint_basis(src.W, Xc)
        C = Xc @ self.Z
        self.St = C.T @ C / Xc.shape[0]
        self.m = src.W.shape[1]
        self.ls = src.ls

    def basis(self, alpha: float) -> np.ndarray:
        Mz = self.St.copy()
        idx = np.arange(self.m)
        Mz[idx, idx] += alpha * self.ls
        return _top_r(self.Z, Mz, self.r)


# ----------------------------------------------------------- selection


def mean_err(X: np.ndarray, V: np.ndarray) -> float:
    return float(M.eps_tr_basis(X, V).mean())


def select_heldout(candidates: dict, Xval: np.ndarray):
    """candidates: {key: V}. Returns best key (ties: first in insertion order) and curve."""
    curve = {key: mean_err(Xval, V) for key, V in candidates.items()}
    best = min(curve, key=lambda kk: curve[kk])
    return best, curve


# ---------------------------------------------------- cross-validation


def folds_for(groups: np.ndarray, n_iid: int = 5, seed: int = 0) -> list[np.ndarray]:
    """Test-index folds. groups = episode label per collected user.

    Episodes stay whole (correlated snapshots never split across folds). If all
    users share one episode, or every user is its own group (IID sites, where
    ep_pool = arange), users are split into n_iid random folds instead.
    """
    groups = np.asarray(groups)
    if len(np.unique(groups)) >= 2 and len(np.unique(groups)) < len(groups):
        return [np.flatnonzero(groups == g) for g in np.unique(groups)]
    k = len(groups)
    perm = np.random.default_rng(seed).permutation(k)
    return [f for f in np.array_split(perm, min(n_iid, k)) if len(f)]


def cv_error(fit, Xc: np.ndarray, folds: list[np.ndarray]) -> float:
    """User-weighted CV error of fit(X_train) -> V, evaluated on each left-out fold."""
    tot, n = 0.0, 0
    for te in folds:
        tr = np.setdiff1d(np.arange(len(Xc)), te)
        if len(tr) == 0:
            continue
        V = fit(Xc[tr])
        tot += float(M.eps_tr_basis(Xc[te], V).sum())
        n += len(te)
    return tot / max(n, 1)


def cv_error_grid(factory, params: list, Xc: np.ndarray, folds: list[np.ndarray]) -> dict:
    """CV error for every parameter tuple, building factory(X_train) once per fold.

    factory(X_train) returns an object whose .basis(*param) gives V.
    """
    tot = {pp: 0.0 for pp in params}
    n = 0
    for te in folds:
        tr = np.setdiff1d(np.arange(len(Xc)), te)
        if len(tr) == 0:
            continue
        obj = factory(Xc[tr])
        for pp in params:
            tot[pp] += float(M.eps_tr_basis(Xc[te], obj.basis(*pp)).sum())
        n += len(te)
    return {pp: v / max(n, 1) for pp, v in tot.items()}


# ------------------------------------------------------------- cost


def bits(protocol: str, *, k: int, D: int, r: int, b_c: int, b_w: int,
         q: int = 0, n_val: int = 0, p_enc: int = 525_010) -> int:
    """Total cell bits, same ledger as the paper (index bits only for completion)."""
    up = (k + n_val) * D * b_c
    if protocol == "none":
        return 0
    if protocol == "completion":
        return up + q * (D * b_w + math.ceil(math.log2(r)))
    if protocol == "target_pca":
        return up + q * D * b_w
    if protocol == "full_basis":
        return up + r * D * b_w
    if protocol == "W":
        return up + p_enc * b_w
    raise ValueError(protocol)
