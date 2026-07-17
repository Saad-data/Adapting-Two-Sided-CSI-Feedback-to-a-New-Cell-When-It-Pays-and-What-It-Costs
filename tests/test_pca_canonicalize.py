"""PCA sign canonicalization and dual-fit stability."""

from __future__ import annotations

import numpy as np

from csixenv.baselines.pca import canonicalize_component_signs, fit_pca


def test_canonicalize_flips_negative_peak():
    comps = np.array([[-2.0, 0.5], [0.1, -3.0]])
    out = canonicalize_component_signs(comps)
    assert out[0, 0] > 0
    assert out[1, 1] > 0


def test_fit_pca_dual_identical():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 32))
    a = fit_pca(x, 8)
    b = fit_pca(x, 8)
    assert np.allclose(a["mu"], b["mu"])
    assert np.allclose(a["components"], b["components"])
