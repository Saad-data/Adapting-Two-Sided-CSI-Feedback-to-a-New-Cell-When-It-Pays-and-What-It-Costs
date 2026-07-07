"""Mismatched-precoding utilities: ZF, MRT, SINR, spectral efficiency.

numpy versions (no prefix) are used for evaluation; torch versions (t_ prefix)
are differentiable and feed the Stage 4 precoding-aware loss.

Convention: H[u, :, s] stores the channel vector h_u; received gain is h_u^H w.
The channel matrix per subcarrier is therefore A = conj(Hs) (rows h_u^H), and
ZF is W = A^H (A A^H + lambda I)^-1 with lambda = sigma2 * Nt / U.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def _to_sc_first(H: np.ndarray) -> np.ndarray:
    """[U, Nt, Nsc] -> [Nsc, U, Nt]"""
    return np.transpose(H, (2, 0, 1))


def zf_precoder(H_hat: np.ndarray, sigma2: float) -> np.ndarray:
    """MMSE-regularized ZF. Returns W [Nsc, Nt, U], unit-power columns."""
    Hs = _to_sc_first(H_hat)                       # [S, U, Nt], rows h_u^T
    u, nt = Hs.shape[1], Hs.shape[2]
    lam = sigma2 * nt / u
    A = np.conj(Hs)                                # rows h_u^H
    G = A @ np.transpose(Hs, (0, 2, 1))            # A A^H, Hermitian [S, U, U]
    G = G + lam * np.eye(u)[None]
    # W = A^H G^-1 = (G^-1 A)^H  (G Hermitian)
    W = np.conj(np.transpose(np.linalg.solve(G, A), (0, 2, 1)))  # [S, Nt, U]
    norm = np.sqrt(np.sum(np.abs(W) ** 2, axis=1, keepdims=True)) + EPS
    return W / norm


def mrt_precoder(H_hat: np.ndarray) -> np.ndarray:
    """MRT: w_k = h_k / ||h_k|| (maximizes |h_k^H w|). Returns [Nsc, Nt, U]."""
    Hs = _to_sc_first(H_hat)
    W = np.transpose(Hs, (0, 2, 1))                # columns h_k
    norm = np.sqrt(np.sum(np.abs(W) ** 2, axis=1, keepdims=True)) + EPS
    return W / norm


def sinr(H_true: np.ndarray, W: np.ndarray, sigma2: float) -> np.ndarray:
    """Per-user, per-subcarrier SINR on the true channel. Returns [U, Nsc]."""
    Hs = _to_sc_first(H_true)                       # rows h_k^T
    R = np.conj(Hs) @ W                             # R[s,k,j] = h_k^H w_j
    P = np.abs(R) ** 2
    sig = np.diagonal(P, axis1=1, axis2=2)          # [S, U]
    interf = P.sum(axis=2) - sig
    return (sig / (interf + sigma2)).T


def spectral_efficiency(H_true: np.ndarray, W: np.ndarray, sigma2: float) -> np.ndarray:
    """Per-user SE averaged over subcarriers. Returns [U]."""
    return np.mean(np.log2(1.0 + sinr(H_true, W, sigma2)), axis=1)


def se_mismatched(H_true, H_hat, sigma2: float, precoder: str) -> np.ndarray:
    """Precoder from H_hat, SINR measured on H_true."""
    if precoder == "zf":
        W = zf_precoder(H_hat, sigma2)
    elif precoder == "mrt":
        W = mrt_precoder(H_hat)
    else:
        raise ValueError(f"unknown precoder '{precoder}'")
    return spectral_efficiency(H_true, W, sigma2)


# ---- torch (differentiable, for the Stage 4 loss) -------------------------


def t_zf_precoder(H_hat, sigma2: float):
    import torch

    Hs = H_hat.permute(2, 0, 1)
    u, nt = Hs.shape[1], Hs.shape[2]
    lam = sigma2 * nt / u
    eye = torch.eye(u, dtype=Hs.dtype, device=Hs.device)
    A = Hs.conj()
    G = A @ Hs.transpose(-1, -2) + lam * eye
    W = torch.linalg.solve(G, A).conj().transpose(-1, -2)   # A^H G^-1
    norm = torch.sqrt(torch.sum(torch.abs(W) ** 2, dim=1, keepdim=True)) + EPS
    return W / norm


def t_mrt_precoder(H_hat):
    import torch

    W = H_hat.permute(2, 0, 1).transpose(-1, -2)             # columns h_k
    norm = torch.sqrt(torch.sum(torch.abs(W) ** 2, dim=1, keepdim=True)) + EPS
    return W / norm


def t_spectral_efficiency(H_true, W, sigma2: float):
    import torch

    Hs = H_true.permute(2, 0, 1).conj()
    P = torch.abs(Hs @ W) ** 2
    sig = torch.diagonal(P, dim1=1, dim2=2)
    interf = P.sum(dim=2) - sig
    return torch.log2(1.0 + sig / (interf + sigma2)).mean(dim=0)


def t_se_mismatched(H_true, H_hat, sigma2: float, precoder: str):
    W = t_zf_precoder(H_hat, sigma2) if precoder == "zf" else t_mrt_precoder(H_hat)
    return t_spectral_efficiency(H_true, W, sigma2)
