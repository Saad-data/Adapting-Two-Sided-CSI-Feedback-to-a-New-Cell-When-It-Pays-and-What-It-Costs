"""Manifest-verified dataset loading and few-shot sampling."""

from __future__ import annotations

import json

import numpy as np
import pytest

from csixenv import manifest
from csixenv.datasets import CSIDataset, FewShotDataset, loader
from tests.test_manifest import _make_project


def _build_all(root):
    manifest.build(root, "e1_umi")
    manifest.build(root, "e2_uma")


def test_csidataset_len_and_indices(tmp_path):
    root = _make_project(tmp_path)
    _build_all(root)
    ds = CSIDataset(root, "e1_umi", subset="train")
    assert len(ds) == 3
    assert ds.indices == [0, 1, 2]


def test_csidataset_getitem_shape(tmp_path):
    root = _make_project(tmp_path)
    _build_all(root)
    ds = CSIDataset(root, "e1_umi", subset="test")
    x, user = ds[0]
    assert x.shape == (2, 32, 64)
    assert user == 4


def test_csidataset_verify_on_init_catches_tamper(tmp_path):
    root = _make_project(tmp_path)
    _build_all(root)
    x_path = root / "data/processed/e1_umi/x.npy"
    data = np.load(x_path)
    data[0] += 1.0
    np.save(x_path, data)
    with pytest.raises(manifest.ManifestError, match="hash mismatch"):
        CSIDataset(root, "e1_umi", subset="train")


def test_csidataset_unknown_subset(tmp_path):
    root = _make_project(tmp_path)
    _build_all(root)
    with pytest.raises(manifest.ManifestError, match="unknown subset"):
        CSIDataset(root, "e1_umi", subset="adaptation")


def test_few_shot_deterministic_per_seed(tmp_path):
    root = _make_project(tmp_path)
    _build_all(root)
    a = FewShotDataset(root, "e2_uma", k=3, seed=5).indices
    b = FewShotDataset(root, "e2_uma", k=3, seed=5).indices
    c = FewShotDataset(root, "e2_uma", k=3, seed=6).indices
    assert a == b
    assert a != c
    assert len(a) == 3


def test_loader_factory(tmp_path):
    root = _make_project(tmp_path)
    _build_all(root)
    ds = loader(root, "e2_uma", subset="test")
    assert isinstance(ds, CSIDataset)
    assert len(ds) == 40
    fs = loader(root, "e2_uma", subset="adaptation", few_shot_k=3, few_shot_seed=1)
    assert isinstance(fs, FewShotDataset)
    assert len(fs) == 3
