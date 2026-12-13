"""Explicit-state deployment evaluation (Phase 0.1).

Every call passes S, s_fit and the codec; the inverse chain reuses the same
forward-chain s_u. No silent defaults for fitted namespaces.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.fft import dct

from csixenv.transforms import inverse, to_beamspace

Codec = Callable[[np.ndarray], np.ndarray]


def make_torch_codec(model, device: str = "cpu", batch: int = 256) -> Codec:
    """Wrap a torch CSIAutoencoder as a numpy codec on s_fit-normalized tensors."""
    import torch

    model.eval().to(device)

    def codec(x: np.ndarray) -> np.ndarray:
        outs: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                xb = torch.from_numpy(x[i : i + batch]).float().to(device)
                x_hat, _ = model(xb)
                outs.append(x_hat.detach().cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    return codec


def make_uncentered_pca_codec(X_train: np.ndarray, r: int) -> tuple[Codec, np.ndarray]:
    """Closed-form uncentered PCA projection (guide Step 1.2 / Eq. 3).

    ``X_train`` is s_fit-normalized beam–DCT tensors ``(N, 2, Nb, K)`` or flat.
    Returns ``(codec, V)`` with ``V`` shape ``(D, r)``.
    """
    Xf = np.asarray(X_train, dtype=np.float64).reshape(len(X_train), -1)
    # Economy SVD on uncentered design matrix; right singular vectors span row space.
    _, _, Vt = np.linalg.svd(Xf, full_matrices=False)
    V = Vt[:r].T.copy()  # (D, r)

    def codec(x: np.ndarray) -> np.ndarray:
        shape = x.shape
        flat = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
        rec = flat @ V @ V.T
        return rec.reshape(shape).astype(np.float32)

    return codec, V


def linear_weights_from_model(model) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(We, be, Wd, bd)`` from a CSIAutoencoder (skip g_φ)."""
    enc = model.encoder_fc[1]
    We = enc.weight.detach().cpu().numpy().astype(np.float64)
    be = enc.bias.detach().cpu().numpy().astype(np.float64)
    Wd = model.decoder.weight.detach().cpu().numpy().astype(np.float64)
    bd = model.decoder.bias.detach().cpu().numpy().astype(np.float64)
    return We, be, Wd, bd


def make_gphi_zero_codec(model) -> Codec:
    """Inference codec with g_φ forced to zero (trained W_e, W_d only)."""
    We, be, Wd, bd = linear_weights_from_model(model)
    return make_linear_codec(We, Wd, bias_e=be, bias_d=bd)


def residual_path_norms(model, x: np.ndarray, device: str = "cpu", batch: int = 256) -> dict[str, np.ndarray]:
    """Per-user ‖g_φ(x)‖, ‖x‖ and ratio ‖g_φ(x)‖/‖x‖ on s_fit-normalized tensors."""
    import torch

    model.eval().to(device)
    g_norms: list[np.ndarray] = []
    x_norms: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i : i + batch]).float().to(device)
            g = model.encoder_conv(xb)
            g_norms.append(torch.linalg.vector_norm(g.reshape(len(xb), -1), dim=1).cpu().numpy())
            x_norms.append(torch.linalg.vector_norm(xb.reshape(len(xb), -1), dim=1).cpu().numpy())
    g_n = np.concatenate(g_norms)
    x_n = np.concatenate(x_norms)
    return {
        "gphi_norm": g_n.astype(np.float64),
        "x_norm": x_n.astype(np.float64),
        "gphi_over_x": (g_n / np.maximum(x_n, 1e-30)).astype(np.float64),
    }


def e1_span_projector(X_train: np.ndarray, energy_frac: float = 0.9999) -> tuple[np.ndarray, int, np.ndarray]:
    """Projector onto the column span of E1 train features (guide Step 1.4).

    Returns ``(P, keep, singular_values)`` with ``P`` shape ``(D, D)``.
    """
    Xf = np.asarray(X_train, dtype=np.float64).reshape(len(X_train), -1)  # (N, D)
    # SVD of X^T (D, N): left singular vectors span feature space.
    U, s, _ = np.linalg.svd(Xf.T, full_matrices=False)
    energy = np.cumsum(s**2) / np.sum(s**2)
    keep = int(np.searchsorted(energy, energy_frac) + 1)
    keep = max(1, min(keep, U.shape[1]))
    P = U[:, :keep] @ U[:, :keep].T
    return P, keep, s


def off_span_fraction(M: np.ndarray, P: np.ndarray) -> float:
    """‖M - P M‖ / ‖M‖ for matrix M with leading dim D."""
    M = np.asarray(M, dtype=np.float64)
    resid = M - P @ M
    denom = np.linalg.norm(M)
    if denom < 1e-30:
        return 0.0
    return float(np.linalg.norm(resid) / denom)


def make_linear_codec(We: np.ndarray, Wd: np.ndarray, bias_e=None, bias_d=None) -> Codec:
    """Linear codec: skip g_φ. We is (r, D), Wd is (D, r) (decoder.weight layout)."""

    We = np.asarray(We, dtype=np.float64)
    Wd = np.asarray(Wd, dtype=np.float64)
    be = np.zeros(We.shape[0], dtype=np.float64) if bias_e is None else np.asarray(bias_e, dtype=np.float64)
    bd = np.zeros(Wd.shape[0], dtype=np.float64) if bias_d is None else np.asarray(bias_d, dtype=np.float64)

    def codec(x: np.ndarray) -> np.ndarray:
        shape = x.shape
        flat = x.reshape(len(x), -1).astype(np.float64)
        z = flat @ We.T + be
        xhat = z @ Wd.T + bd
        return xhat.reshape(shape).astype(np.float32)

    return codec


def evaluate(
    H_test: np.ndarray,
    S: np.ndarray,
    s_fit: float,
    codec: Codec,
    *,
    cell: str,
    env: str,
    ns_prep: str,
    ns_weights: str,
    seed: int,
    k_dct: int = 64,
    panel: tuple[int, int] = (8, 8),
    eps: float = 1e-10,
    den_eps: float = 1e-30,
) -> dict[str, Any]:
    """Evaluate a codec under an explicit deployment state.

    Parameters
    ----------
    H_test:
        Complex antenna-domain channels ``(U, Nt, Nsc)``.
    S:
        Beam indices used for this cell's preprocessing.
    s_fit:
        Global train RMS used to normalize the beam–DCT tensor.
    codec:
        Maps s_fit-normalized ``x`` to reconstruction ``xhat`` (same shape).
    cell, env, ns_prep, ns_weights, seed:
        Provenance fields echoed in the return dict (for the results log).

    Returns
    -------
    dict with per-user ``eps_tr``, ``eps_ant``, ``rho``, and ``s_u``.
    """
    H_test = np.asarray(H_test)
    S = np.asarray(S, dtype=np.int64)
    s_fit = float(s_fit)
    if s_fit <= 0:
        raise ValueError(f"s_fit must be positive, got {s_fit}")

    from csixenv.transforms import per_user_rms

    del eps  # absolute s_u floor removed; use relative guard
    B = to_beamspace(H_test, panel)  # (U, Nt, Nsc)
    BS = B[:, S, :]
    s_u = per_user_rms(BS)
    Bn = BS / s_u[:, None, None]

    Cr = dct(Bn.real, type=2, axis=-1, norm="ortho")[:, :, :k_dct]
    Ci = dct(Bn.imag, type=2, axis=-1, norm="ortho")[:, :, :k_dct]
    x_phys = np.stack([Cr, Ci], axis=1).astype(np.float32)  # (U, 2, Nb, K)
    x = x_phys / s_fit

    xhat = np.asarray(codec(x), dtype=np.float32)
    if xhat.shape != x.shape:
        raise ValueError(f"codec output shape {xhat.shape} != input shape {x.shape}")

    num_tr = np.sum((x - xhat) ** 2, axis=(1, 2, 3))
    den_tr = np.sum(x**2, axis=(1, 2, 3)) + den_eps
    eps_tr = num_tr / den_tr

    # Inverse uses the same S, s_fit, s_u as the forward chain.
    xhat_phys = xhat * s_fit
    nsc = H_test.shape[-1]
    nt = H_test.shape[-2]
    Hhat = inverse(xhat_phys, S, nsc=nsc, nt=nt, panel=panel, scale=s_u)
    # No absolute floor on ||H||^2: antenna_nmse()'s 1e-12 eps dominates weak
    # Raymobtime users and breaks the ε_ant = (1-ρ)+ρ·ε_tr identity.
    h_energy = np.sum(np.abs(H_test) ** 2, axis=(1, 2)) + den_eps
    eps_ant = np.sum(np.abs(H_test - Hhat) ** 2, axis=(1, 2)) / h_energy

    retained = (Cr.astype(np.float64) ** 2 + Ci.astype(np.float64) ** 2).sum(axis=(1, 2))
    rho = retained * (s_u.astype(np.float64) ** 2) / h_energy

    return {
        "cell": cell,
        "env": env,
        "ns_prep": ns_prep,
        "ns_weights": ns_weights,
        "seed": int(seed),
        "eps_tr": eps_tr.astype(np.float64),
        "eps_ant": eps_ant.astype(np.float64),
        "rho": rho.astype(np.float64),
        "s_u": s_u.astype(np.float64),
        "s_fit": s_fit,
    }


def identity_residual(eps_tr: np.ndarray, eps_ant: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Per-user residual of ε_ant = (1-ρ) + ρ·ε_tr."""
    predicted = (1.0 - rho) + rho * eps_tr
    return eps_ant - predicted


def weights_label(train_env: str, prep_env: str) -> str:
    """Canonical notation θ_{train|prep}, e.g. theta_E4|P_E1."""
    return f"theta_{train_env}|P_{prep_env}"
