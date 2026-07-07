"""Differentiable inverse beam-DCT chain for the precoding-aware loss."""

from __future__ import annotations

import numpy as np
import torch
from scipy.fft import dct

_DCT_MATS: dict[int, np.ndarray] = {}


def scipy_dct_matrix(n: int) -> np.ndarray:
    """Row-vector DCT-II matrix: ``dct(x) == x @ D`` for length-*n* rows."""
    if n not in _DCT_MATS:
        eye = np.eye(n, dtype=np.float64)
        _DCT_MATS[n] = np.stack([dct(eye[i], type=2, norm="ortho") for i in range(n)])
    return _DCT_MATS[n]


def t_inverse_to_antenna(
    x: torch.Tensor,
    beam_indices: torch.Tensor,
    *,
    nsc: int,
    nt: int = 64,
    panel: tuple[int, int] = (8, 8),
    k_dct: int,
    user_scale: torch.Tensor | None = None,
    idct_mat: torch.Tensor | None = None,
) -> torch.Tensor:
    """x [B, 2, Nb, K] float -> H_hat [B, Nt, Nsc] complex64."""
    b, two, nb, k = x.shape
    if two != 2:
        raise ValueError("expected real/imag channel axis")

    device = x.device
    dtype = x.dtype
    if idct_mat is None:
        d = scipy_dct_matrix(nsc)
        idct_mat = torch.from_numpy(d.T).to(device=device, dtype=dtype)

    cr_pad = torch.zeros(b, nb, nsc, device=device, dtype=dtype)
    ci_pad = torch.zeros(b, nb, nsc, device=device, dtype=dtype)
    cr_pad[..., :k] = x[:, 0]
    ci_pad[..., :k] = x[:, 1]

    br = torch.matmul(cr_pad, idct_mat)
    bi = torch.matmul(ci_pad, idct_mat)
    bsel = torch.complex(br, bi)

    if user_scale is not None:
        bsel = bsel * user_scale.to(bsel.dtype).unsqueeze(-1).unsqueeze(-1)

    beam_idx = beam_indices.long()
    full = torch.zeros(b, nt, nsc, device=device, dtype=torch.complex64)
    full[:, beam_idx, :] = bsel.to(torch.complex64)

    p, q = panel
    grid = full.reshape(b, p, q, nsc)
    h_grid = torch.fft.ifft2(grid, dim=(1, 2), norm="ortho")
    return h_grid.reshape(b, nt, nsc)


def verify_torch_inverse_matches_numpy(
    x_np: np.ndarray,
    beam_indices: np.ndarray,
    nsc: int,
    panel: tuple[int, int],
    user_scale: np.ndarray | None = None,
    atol: float = 1e-5,
) -> bool:
    """Parity check against csixenv.transforms.inverse."""
    from csixenv.transforms import inverse

    h_np = inverse(x_np, beam_indices, nsc=nsc, panel=panel, scale=user_scale)
    xt = torch.from_numpy(x_np.astype(np.float32))
    bi = torch.from_numpy(beam_indices)
    us = None if user_scale is None else torch.from_numpy(user_scale.astype(np.float32))
    h_t = t_inverse_to_antenna(
        xt, bi, nsc=nsc, panel=panel, k_dct=x_np.shape[-1], user_scale=us
    )
    return np.allclose(h_np, h_t.detach().numpy(), atol=atol)
