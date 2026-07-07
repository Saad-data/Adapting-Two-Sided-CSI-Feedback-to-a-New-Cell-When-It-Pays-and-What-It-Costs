"""Namespaced fitted-artifact paths and legacy migration helpers."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Iterable

DEFAULT_FIT_ID = "e1_umi"
BY_FIT_DIRNAME = "by_fit"

LEGACY_FITTED_REL_PATHS = (
    "data/processed/_fitted/beam_indices.npy",
    "data/processed/_fitted/scale.json",
    "data/processed/_fitted/e1_split.json",
    "data/processed/_fitted/fit_meta.json",
)

LEGACY_SPLIT_NAME = "e1_split.json"
NAMESPACED_SPLIT_NAME = "split.json"


class FittedError(RuntimeError):
    """Raised when fitted artifacts are missing or inconsistent."""


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def legacy_processed_env_dir(root: str | Path, env_id: str) -> Path:
    return Path(root).resolve() / "data/processed" / env_id


def processed_env_dir(root: str | Path, env_id: str, fit_id: str = DEFAULT_FIT_ID) -> Path:
    """Canonical processed-tensor directory for (fit_id, env_id).

    E1 self-training keeps the legacy flat path for Protocol v1 compatibility.
    All other (fit_id, env_id) pairs use data/processed/by_fit/<fit_id>/<env_id>/.
    """
    root = Path(root).resolve()
    if env_id == fit_id and fit_id == DEFAULT_FIT_ID:
        return legacy_processed_env_dir(root, env_id)
    return root / "data/processed" / BY_FIT_DIRNAME / fit_id / env_id


def resolve_processed_env_dir(
    root: str | Path, env_id: str, fit_id: str = DEFAULT_FIT_ID
) -> Path:
    """Prefer fit-keyed processed dir; fall back to legacy flat path for v1 envs."""
    canonical = processed_env_dir(root, env_id, fit_id)
    if (canonical / "x.npy").exists():
        return canonical
    flat = legacy_processed_env_dir(root, env_id)
    if fit_id == DEFAULT_FIT_ID and (flat / "x.npy").exists():
        return flat
    return canonical


def processed_tensor_paths(root: Path, env_id: str, fit_id: str) -> list[Path]:
    env_dir = resolve_processed_env_dir(root, env_id, fit_id)
    return [env_dir / "x.npy", env_dir / "user_scale.npy"]


def is_by_fit_rel_path(rel_path: str) -> bool:
    rel = rel_path.replace("\\", "/")
    return f"/{BY_FIT_DIRNAME}/" in rel or rel.startswith(f"data/processed/{BY_FIT_DIRNAME}/")


def processed_rel_paths(env_id: str, fit_id: str) -> tuple[str, ...]:
    if env_id == fit_id and fit_id == DEFAULT_FIT_ID:
        base = f"data/processed/{env_id}"
    else:
        base = f"data/processed/{BY_FIT_DIRNAME}/{fit_id}/{env_id}"
    return (f"{base}/x.npy", f"{base}/user_scale.npy")


def legacy_fitted_dir(root: str | Path) -> Path:
    return Path(root).resolve() / "data/processed/_fitted"


def fitted_dir(root: str | Path, fit_id: str = DEFAULT_FIT_ID) -> Path:
    return legacy_fitted_dir(root) / fit_id


def resolve_fitted_dir(root: str | Path, fit_id: str = DEFAULT_FIT_ID) -> Path:
    """Prefer namespaced fitted dir; fall back to legacy global for E1."""
    namespaced = fitted_dir(root, fit_id)
    if (namespaced / "beam_indices.npy").exists():
        return namespaced
    legacy = legacy_fitted_dir(root)
    if fit_id == DEFAULT_FIT_ID and (legacy / "beam_indices.npy").exists():
        return legacy
    raise FittedError(
        f"fitted artifacts missing for fit_id={fit_id!r} "
        f"(expected {namespaced} or legacy {legacy})"
    )


def split_path(fitted_root: Path) -> Path:
    named = fitted_root / NAMESPACED_SPLIT_NAME
    legacy = fitted_root / LEGACY_SPLIT_NAME
    if named.exists():
        return named
    if legacy.exists():
        return legacy
    return named


def fitted_rel_paths(fit_id: str, sweep_r: Iterable[int]) -> tuple[str, ...]:
    base = f"data/processed/_fitted/{fit_id}"
    paths = (
        f"{base}/beam_indices.npy",
        f"{base}/scale.json",
        f"{base}/{NAMESPACED_SPLIT_NAME}",
        f"{base}/fit_meta.json",
    )
    pca_paths = tuple(f"{base}/pca_r{int(r)}.npz" for r in sweep_r)
    return paths + pca_paths


def is_fitted_rel_path(rel_path: str) -> bool:
    rel = rel_path.replace("\\", "/")
    if rel in LEGACY_FITTED_REL_PATHS:
        return True
    if not rel.startswith("data/processed/_fitted/"):
        return False
    name = rel.rsplit("/", 1)[-1]
    if name in {
        "beam_indices.npy",
        "scale.json",
        NAMESPACED_SPLIT_NAME,
        LEGACY_SPLIT_NAME,
        "fit_meta.json",
    }:
        return True
    return name.startswith("pca_r") and name.endswith(".npz")


def canon_sign(components):
    """Canonicalize SVD component signs for stable comparison."""
    import numpy as np

    out = components.copy()
    for i in range(out.shape[0]):
        idx = int(np.argmax(np.abs(out[i])))
        if out[i, idx] < 0:
            out[i] *= -1.0
    return out


def _legacy_files(root: Path) -> dict[str, Path]:
    legacy = legacy_fitted_dir(root)
    return {
        "beam_indices.npy": legacy / "beam_indices.npy",
        "scale.json": legacy / "scale.json",
        LEGACY_SPLIT_NAME: legacy / LEGACY_SPLIT_NAME,
        "fit_meta.json": legacy / "fit_meta.json",
    }


def can_recompute(root: Path, fit_id: str) -> bool:
    raw = root / "data/raw" / fit_id / "H.npy"
    if not raw.exists():
        return False
    namespaced_meta = fitted_dir(root, fit_id) / "fit_meta.json"
    if namespaced_meta.exists():
        meta = json.loads(namespaced_meta.read_text())
        expected = meta.get("raw_h_sha256")
        if expected:
            return sha256_file(raw) == expected
        return True
    if fit_id == DEFAULT_FIT_ID:
        legacy_meta = legacy_fitted_dir(root) / "fit_meta.json"
        if legacy_meta.exists():
            meta = json.loads(legacy_meta.read_text())
            expected = meta.get("raw_h_sha256")
            if expected:
                return sha256_file(raw) == expected
    return True


def copy_legacy_to_namespaced(root: Path, fit_id: str = DEFAULT_FIT_ID) -> Path:
    """Copy legacy global _fitted/* into _fitted/<fit_id>/ (split -> split.json)."""
    if fit_id != DEFAULT_FIT_ID:
        raise FittedError("legacy migration only supported for e1_umi")
    dst = fitted_dir(root, fit_id)
    dst.mkdir(parents=True, exist_ok=True)
    src_files = _legacy_files(root)
    if not src_files["beam_indices.npy"].exists():
        raise FittedError("legacy beam_indices.npy missing — cannot migrate")
    shutil.copy2(src_files["beam_indices.npy"], dst / "beam_indices.npy")
    shutil.copy2(src_files["scale.json"], dst / "scale.json")
    shutil.copy2(src_files[LEGACY_SPLIT_NAME], dst / NAMESPACED_SPLIT_NAME)
    shutil.copy2(src_files["fit_meta.json"], dst / "fit_meta.json")
    legacy = legacy_fitted_dir(root)
    for pca in legacy.glob("pca_r*.npz"):
        shutil.copy2(pca, dst / pca.name)
    return dst


def fitted_files(root: Path, fit_id: str, sweep_r: Iterable[int]) -> list[Path]:
    """Resolved on-disk paths for manifest hashing."""
    fitted_root = resolve_fitted_dir(root, fit_id)
    split = split_path(fitted_root)
    files = [
        fitted_root / "beam_indices.npy",
        fitted_root / "scale.json",
        split,
        fitted_root / "fit_meta.json",
    ]
    missing = [p for p in files if not p.exists()]
    pca_files = [fitted_root / f"pca_r{int(r)}.npz" for r in sweep_r]
    missing.extend(p for p in pca_files if not p.exists())
    if missing:
        rel_root = Path(root).resolve()
        raise FittedError(
            f"missing fitted files for fit_id={fit_id}: "
            + ", ".join(str(p.relative_to(rel_root)) for p in missing)
        )
    return files + pca_files


def rel_path(root: Path, path: Path) -> str:
    return str(path.relative_to(root)).replace("\\", "/")


def fitted_file_sha256(root: Path, fit_id: str, r: int) -> dict[str, str]:
    """SHA-256 digests for the fitted artifacts consumed by one training run."""
    fitted_root = resolve_fitted_dir(root, fit_id)
    split = split_path(fitted_root)
    files = {
        "beam_indices.npy": fitted_root / "beam_indices.npy",
        "scale.json": fitted_root / "scale.json",
        split.name: split,
        "fit_meta.json": fitted_root / "fit_meta.json",
        f"pca_r{int(r)}.npz": fitted_root / f"pca_r{int(r)}.npz",
    }
    return {name: sha256_file(path) for name, path in files.items()}
