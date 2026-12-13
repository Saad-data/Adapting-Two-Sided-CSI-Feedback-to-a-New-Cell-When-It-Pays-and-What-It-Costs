"""Torch and NumPy inverse chains must agree (precoding depends on it)."""

from __future__ import annotations

import numpy as np

from csixenv.torch_transforms import verify_torch_inverse_matches_numpy
from csixenv.transforms import fit_beam_selection, forward, from_beamspace


def _random_channels(u=8, nt=64, nsc=256, seed=0):
    rng = np.random.default_rng(seed)
    B = np.zeros((u, nt, nsc), dtype=np.complex128)
    pool = rng.choice(nt, size=16, replace=False)
    for i in range(u):
        beams = rng.choice(pool, size=5, replace=False)
        t = np.linspace(0, 1, nsc)
        for b in beams:
            amp = rng.standard_normal() + 1j * rng.standard_normal()
            B[i, b] = amp * np.exp(-1j * 2 * np.pi * rng.uniform(0.2, 1.5) * t)
    return from_beamspace(B)


def test_torch_inverse_matches_numpy_1e6():
    H = _random_channels()
    idx = fit_beam_selection(H, nb=32)
    x, scale = forward(H, idx, k_dct=64)
    assert verify_torch_inverse_matches_numpy(
        x, idx, nsc=256, panel=(8, 8), user_scale=scale, atol=1e-6
    )
