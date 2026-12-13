"""Round-trip and orthonormality checks for the transform chain."""
import numpy as np

from csixenv.transforms import (
    antenna_nmse,
    fit_beam_selection,
    forward,
    from_beamspace,
    inverse,
    to_beamspace,
    truncation_projection,
)

RNG = np.random.default_rng(0)


def _random_channels(u=12, nt=64, nsc=256, sparse=True):
    """Synthetic channels; 'sparse' concentrates energy in few beams to mimic
    limited angular spread."""
    if not sparse:
        return RNG.standard_normal((u, nt, nsc)) + 1j * RNG.standard_normal((u, nt, nsc))
    B = np.zeros((u, nt, nsc), dtype=np.complex128)
    # Users share a scattering environment: per-user beams come from a common
    # pool smaller than Nb, so global top-Nb selection can cover all users.
    pool = RNG.choice(nt, size=20, replace=False)
    for i in range(u):
        beams = RNG.choice(pool, size=6, replace=False)
        t = np.linspace(0, 1, nsc)
        for b in beams:
            amp = RNG.standard_normal() + 1j * RNG.standard_normal()
            B[i, b] = amp * np.exp(-1j * 2 * np.pi * RNG.uniform(0.2, 1.5) * t)
    return from_beamspace(B)


def test_beamspace_roundtrip_exact():
    H = _random_channels(sparse=False)
    assert np.allclose(from_beamspace(to_beamspace(H)), H, atol=1e-12)


def test_beamspace_unitary():
    H = _random_channels(sparse=False)
    B = to_beamspace(H)
    assert np.allclose(
        np.sum(np.abs(H) ** 2, axis=(1, 2)),
        np.sum(np.abs(B) ** 2, axis=(1, 2)),
        rtol=1e-10,
    )


def test_inverse_forward_equals_truncation_projection():
    H = _random_channels()
    idx = fit_beam_selection(H, nb=32)
    x, scale = forward(H, idx, k_dct=64)
    H_rt = inverse(x.astype(np.float64), idx, nsc=256, scale=scale)
    H_proj = truncation_projection(H, idx, k_dct=64)
    assert np.allclose(H_rt, H_proj, atol=1e-9)


def test_truncation_projection_is_orthogonal_projection():
    H = _random_channels()
    idx = fit_beam_selection(H, nb=32)
    P1 = truncation_projection(H, idx, k_dct=64)
    P2 = truncation_projection(P1, idx, k_dct=64)
    assert np.allclose(P1, P2, atol=1e-8)
    assert np.all(
        np.sum(np.abs(P1) ** 2, axis=(1, 2)) <= np.sum(np.abs(H) ** 2, axis=(1, 2)) * (1 + 1e-10)
    )


def test_sparse_channels_low_truncation_error():
    H = _random_channels(sparse=True)
    idx = fit_beam_selection(H, nb=32)
    nmse = antenna_nmse(H, truncation_projection(H, idx, k_dct=64))
    assert np.all(nmse < 1e-2), nmse.max()


def test_shapes_and_dtypes():
    H = _random_channels(u=5)
    idx = fit_beam_selection(H, nb=32)
    x, scale = forward(H, idx, k_dct=64)
    assert x.shape == (5, 2, 32, 64) and x.dtype == np.float32
    assert scale.shape == (5,)
    H_hat = inverse(x, idx, nsc=256)
    assert H_hat.shape == (5, 64, 256)


def test_float32_roundtrip_close():
    H = _random_channels()
    idx = fit_beam_selection(H, nb=32)
    x, scale = forward(H, idx, k_dct=64)
    H_f32 = inverse(x, idx, nsc=256, scale=scale)
    H_f64 = truncation_projection(H, idx, k_dct=64)
    assert antenna_nmse(H_f64, H_f32).max() < 1e-9


def test_beam_selection_not_dominated_by_strong_user():
    """Per-user energy normalization: one loud user must not pick all beams."""
    from csixenv.transforms import to_beamspace

    u, nt, nsc = 8, 64, 32
    B = np.zeros((u, nt, nsc), dtype=np.complex128)
    # Users 0..u-2 put unit energy on beams 0..15; user u-1 is 1e6× louder on 48..63.
    for i in range(u - 1):
        B[i, :16, :] = 1.0
    B[-1, 48:, :] = 1e3
    H = from_beamspace(B)
    idx = fit_beam_selection(H, nb=16)
    # With raw pooling the top-16 would be 48..63; with per-user frac they should
    # come from the majority support 0..15.
    assert np.all(idx < 32), idx
    # Sanity: selected beams are among the weak-majority set.
    assert set(idx.tolist()).issubset(set(range(16)))
