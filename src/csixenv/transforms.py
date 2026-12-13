"""Beam-frequency transforms and their exact inverses.

Forward chain per user:
  H [64, 256] complex antenna-frequency channel (8x8 UPA, 256 subcarriers)
  -> orthonormal 2D-DFT over the 8x8 antenna grid  -> beamspace [64, 256]
  -> select Nb beams (indices fit on E1 TRAIN ONLY, frozen for all envs)
  -> per-user RMS normalization (scale returned, stored separately)
  -> orthonormal DCT-II over subcarriers, truncate to K coefficients
  -> stack real/imag -> x [2, Nb, K] float32

Inverse chain (used for antenna-domain NMSE and the precoding-aware loss):
  x -> complex [Nb, K] -> zero-pad to Nsc -> inverse DCT
    -> re-embed Nb beams into the 64-beam grid (zeros elsewhere)
    -> inverse 2D-DFT -> H_hat [64, 256]

All transforms are orthonormal, so inverse(forward(H)) equals the
truncation-limited projection of H exactly (up to float precision), and
NMSE in the truncated domain equals NMSE in the beamspace-frequency domain
restricted to the kept components.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dct, idct

# ---------------------------------------------------------------------------
# Beamspace (2D-DFT over the UPA)
# ---------------------------------------------------------------------------


def to_beamspace(H: np.ndarray, panel: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Antenna -> beamspace via orthonormal 2D-DFT.

    Args:
        H: complex array [..., Nt, Nsc] with Nt = panel[0] * panel[1].
        panel: UPA dimensions (rows, cols).

    Returns:
        Complex array [..., Nt, Nsc] of beamspace coefficients.
    """
    p, q = panel
    *lead, nt, nsc = H.shape
    assert nt == p * q, f"Nt={nt} does not match panel {panel}"
    Hg = H.reshape(*lead, p, q, nsc)
    B = np.fft.fft2(Hg, axes=(-3, -2), norm="ortho")
    return B.reshape(*lead, nt, nsc)


def from_beamspace(B: np.ndarray, panel: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Beamspace -> antenna, exact inverse of :func:`to_beamspace`."""
    p, q = panel
    *lead, nt, nsc = B.shape
    assert nt == p * q, f"Nt={nt} does not match panel {panel}"
    Bg = B.reshape(*lead, p, q, nsc)
    H = np.fft.ifft2(Bg, axes=(-3, -2), norm="ortho")
    return H.reshape(*lead, nt, nsc)


# ---------------------------------------------------------------------------
# Beam selection (fit on E1 train only, frozen everywhere else)
# ---------------------------------------------------------------------------


def fit_beam_selection(H_train: np.ndarray, nb: int, panel: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Select the Nb highest-power beams over the fit-env training set.

    Each user is normalized by their own beamspace energy before pooling, so
    strong path-loss users (E4) cannot dominate the average. Equivalent to
    averaging ``|B_u|² / ‖B_u‖_F²`` over users and subcarriers.

    Args:
        H_train: complex [U_train, Nt, Nsc] antenna-domain channels.
        nb: number of beams to keep.

    Returns:
        int64 array [nb] of beam indices, sorted ascending. Save this to disk
        and reuse it unchanged for every environment; refitting per
        environment would leak target-environment statistics into the
        representation and invalidate the zero-shot claim.
    """
    B = to_beamspace(H_train, panel)
    # [U, 1, 1] so strong users cannot dominate when ‖H‖ spans orders of magnitude.
    energy = np.sum(np.abs(B) ** 2, axis=(1, 2), keepdims=True)
    energy = np.maximum(energy, 1e-30)
    frac = np.abs(B) ** 2 / energy
    power = np.mean(frac, axis=(0, 2))  # [Nt]
    idx = np.argsort(power)[::-1][:nb]
    return np.sort(idx).astype(np.int64)


# ---------------------------------------------------------------------------
# Forward / inverse pipeline
# ---------------------------------------------------------------------------


def per_user_rms(Bsel: np.ndarray, *, relative_floor: float = 1e-6) -> np.ndarray:
    """Per-user RMS of selected beamspace coefficients with a relative guard.

    Absolute ``+1e-10`` floors shrink weak Raymobtime users' ‖x‖ and inflate
    NMSE via the centered-PCA mean term. Use ``max(rms, relative_floor · median)``
    over positive users, and 1.0 only for exact-zero rows.
    """
    rms = np.sqrt(np.mean(np.abs(Bsel) ** 2, axis=(1, 2))).astype(np.float64)
    positive = rms[rms > 0]
    if positive.size == 0:
        return np.ones_like(rms)
    floor = float(relative_floor) * float(np.median(positive))
    scale = np.maximum(rms, floor)
    return np.where(rms > 0, scale, 1.0)


def forward(
    H: np.ndarray,
    beam_indices: np.ndarray,
    k_dct: int,
    panel: tuple[int, int] = (8, 8),
) -> tuple[np.ndarray, np.ndarray]:
    """Full forward transform.

    Args:
        H: complex [U, Nt, Nsc].
        beam_indices: frozen indices from :func:`fit_beam_selection`.
        k_dct: number of DCT coefficients kept.

    Returns:
        x: float32 [U, 2, Nb, K] stacked real/imag DCT tensors.
        scale: float64 [U] per-user RMS power removed by normalization
               (needed to denormalize reconstructions for SE evaluation).
    """
    B = to_beamspace(H, panel)                       # [U, Nt, Nsc]
    Bsel = B[:, beam_indices, :]                     # [U, Nb, Nsc]

    nb, nsc = Bsel.shape[1], Bsel.shape[2]
    scale = per_user_rms(Bsel)
    Bn = Bsel / scale[:, None, None]

    # Orthonormal DCT-II along subcarriers, separately on real and imag parts.
    Cr = dct(Bn.real, type=2, axis=-1, norm="ortho")[:, :, :k_dct]
    Ci = dct(Bn.imag, type=2, axis=-1, norm="ortho")[:, :, :k_dct]

    x = np.stack([Cr, Ci], axis=1).astype(np.float32)  # [U, 2, Nb, K]
    return x, scale


def inverse(
    x: np.ndarray,
    beam_indices: np.ndarray,
    nsc: int,
    nt: int = 64,
    panel: tuple[int, int] = (8, 8),
    scale: np.ndarray | None = None,
) -> np.ndarray:
    """Full inverse transform: x [U, 2, Nb, K] -> H_hat [U, Nt, Nsc].

    If ``scale`` is given, the per-user normalization is undone so H_hat is
    comparable to the raw channel; otherwise H_hat stays unit-power
    (sufficient for NMSE, which is scale-invariant per user).
    """
    u, two, nb, k = x.shape
    assert two == 2, "channel axis must stack real/imag"

    Cr = np.zeros((u, nb, nsc), dtype=np.float64)
    Ci = np.zeros((u, nb, nsc), dtype=np.float64)
    Cr[:, :, :k] = x[:, 0].astype(np.float64)
    Ci[:, :, :k] = x[:, 1].astype(np.float64)

    Br = idct(Cr, type=2, axis=-1, norm="ortho")
    Bi = idct(Ci, type=2, axis=-1, norm="ortho")
    Bsel = Br + 1j * Bi                              # [U, Nb, Nsc]

    if scale is not None:
        Bsel = Bsel * np.asarray(scale)[:, None, None]

    B = np.zeros((u, nt, nsc), dtype=np.complex128)
    B[:, beam_indices, :] = Bsel
    return from_beamspace(B, panel)


def truncation_projection(
    H: np.ndarray,
    beam_indices: np.ndarray,
    k_dct: int,
    panel: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """The best channel reachable by the inverse chain: discarded beams and
    DCT coefficients zeroed, everything else kept exactly. inverse(forward(H))
    must equal this array; it also lower-bounds achievable antenna NMSE."""
    x, scale = forward(H, beam_indices, k_dct, panel)
    return inverse(x.astype(np.float64), beam_indices, H.shape[-1], H.shape[-2], panel, scale)


def antenna_nmse(H_true: np.ndarray, H_hat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Per-user antenna-domain NMSE: ||H_hat - H||_F^2 / ||H||_F^2."""
    num = np.sum(np.abs(H_hat - H_true) ** 2, axis=(-2, -1))
    den = np.sum(np.abs(H_true) ** 2, axis=(-2, -1)) + eps
    return num / den
