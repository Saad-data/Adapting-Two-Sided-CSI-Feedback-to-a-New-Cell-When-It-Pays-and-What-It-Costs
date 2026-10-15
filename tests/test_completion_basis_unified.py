"""Canonical completion lives in adapt/; review wraps it."""

from __future__ import annotations

import numpy as np

from adapt.subspace_swap import fixed_rank_swap
from review.methods import completion_basis


def test_completion_basis_matches_fixed_rank_swap():
    rng = np.random.default_rng(0)
    D, r, k, q = 64, 8, 12, 3
    # Temporarily patch D check by using a small synthetic V in the adapt API:
    # fixed_rank_swap requires D=4096 from constants — use that size.
    from adapt.constants import D as D_FULL, RANK

    D, r = D_FULL, min(16, RANK)
    k, q = 12, 4
    Vs, _ = np.linalg.qr(rng.standard_normal((D, r)))
    Xc = rng.standard_normal((k, D))
    Xc /= np.linalg.norm(Xc, axis=1, keepdims=True)

    out = fixed_rank_swap(Vs, Xc, q, unit_norm=True, drop="weakest")
    V_rev, dropped, e = completion_basis(Vs, Xc, q, drop="weakest")

    assert np.allclose(out["V"], V_rev, atol=1e-10)
    assert list(dropped) == list(out["dropped_idx"])
    assert np.allclose(e, out["e"])
