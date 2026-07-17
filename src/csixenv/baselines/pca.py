"""Linear PCA baseline: fit on E1 train, zero-shot transfer to held-out envs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from csixenv.datasets import CSIDataset
from csixenv.fitted import DEFAULT_FIT_ID, resolve_fitted_dir, sha256_file

TRAIN_ENV = DEFAULT_FIT_ID
SUBSET_BY_ROLE = {
    "train": "train",
    "val": "val",
    "test": "test",
    "zero_shot_test": "test",
}


def train_rms(root: Path, fit_id: str = DEFAULT_FIT_ID) -> float:
    fitted_root = resolve_fitted_dir(root, fit_id)
    scale = json.loads((fitted_root / "scale.json").read_text())
    return float(scale["train_rms"])


def load_normalized(
    root: str | Path,
    env_id: str,
    subset: str,
    rms: float | None = None,
    fit_id: str = DEFAULT_FIT_ID,
) -> np.ndarray:
    root = Path(root)
    if rms is None:
        rms = train_rms(root, fit_id)
    x, _, _ = CSIDataset(root, env_id, subset, fit_id=fit_id).numpy()
    return (x / rms).reshape(len(x), -1)


def canonicalize_component_signs(components: np.ndarray) -> np.ndarray:
    """Flip each principal axis so its largest-magnitude entry is non-negative.

    SVD left/right singular vectors are unique only up to sign; without this,
    two fits on identical data can write different ``pca_r*.npz`` hashes.
    """
    out = np.array(components, dtype=np.float64, copy=True)
    for i in range(out.shape[0]):
        v = out[i]
        j = int(np.argmax(np.abs(v)))
        if v[j] < 0:
            out[i] = -v
    return out


def fit_pca(train_x: np.ndarray, r: int) -> dict[str, Any]:
    """Fit rank-r PCA on centered train rows [U, D] with sign-canonical components."""
    mu = train_x.mean(axis=0)
    _, _, vt = np.linalg.svd(train_x - mu, full_matrices=False)
    comps = canonicalize_component_signs(vt[:r])
    return {"mu": mu.astype(np.float64), "components": comps, "r": int(r)}

def reconstruct_pca(x: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    mu = model["mu"]
    p = model["components"]
    return (x - mu) @ p.T @ p + mu


def pca_nmse(x_true: np.ndarray, x_rec: np.ndarray, eps: float = 1e-12) -> float:
    num = np.sum((x_rec - x_true) ** 2, axis=1)
    den = np.sum(x_true ** 2, axis=1) + eps
    return float(np.mean(num / den))


def save_pca(model: dict[str, Any], path: str | Path) -> str:
    """Save PCA artifacts; return SHA-256 hex digest."""
    import hashlib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mu=model["mu"], components=model["components"], r=model["r"])
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def pca_artifact_path(root: str | Path, r: int, fit_id: str = DEFAULT_FIT_ID) -> Path:
    return resolve_fitted_dir(root, fit_id) / f"pca_r{int(r)}.npz"


def pca_sha256(root: str | Path, r: int, fit_id: str = DEFAULT_FIT_ID) -> str:
    path = pca_artifact_path(root, r, fit_id=fit_id)
    if not path.exists():
        raise FileNotFoundError(f"PCA artifact missing: {path}")
    return sha256_file(path)


def load_pca(path: str | Path) -> dict[str, Any]:
    data = np.load(path)
    return {"mu": data["mu"], "components": data["components"], "r": int(data["r"])}


def eval_pca_subset(
    root: str | Path,
    env_id: str,
    subset: str,
    model: dict[str, Any],
    rms: float | None = None,
    fit_id: str = DEFAULT_FIT_ID,
) -> dict[str, Any]:
    x = load_normalized(root, env_id, subset, rms=rms, fit_id=fit_id)
    rec = reconstruct_pca(x, model)
    return {
        "env_id": env_id,
        "subset": subset,
        "num_users": int(len(x)),
        "r": model["r"],
        "nmse_mean": pca_nmse(x, rec),
    }


def eval_pca_all_r(
    root: str | Path,
    r_values: tuple[int, ...] = (32, 64, 128, 256, 512),
    envs: tuple[str, ...] | None = None,
    fit_id: str = DEFAULT_FIT_ID,
) -> dict[str, Any]:
    """Fit PCA on fit-env train; score val + zero-shot test pools."""
    root = Path(root)
    rms = train_rms(root, fit_id)
    train_x = load_normalized(root, fit_id, "train", rms=rms, fit_id=fit_id).astype(
        np.float64
    )

    if envs is None:
        envs = tuple(
            sorted(p.stem.replace("_manifest", "")
                   for p in (root / "data/manifests").glob("*_manifest.json"))
        )

    out: dict[str, Any] = {
        "train_env": fit_id,
        "manifest_commit_note": f"fit on {fit_id} train only; zero-shot elsewhere",
        "by_r": {},
    }

    fitted_root = resolve_fitted_dir(root, fit_id)
    out["pca_artifacts"] = {}

    for r in r_values:
        pca_path = fitted_root / f"pca_r{r}.npz"
        if pca_path.exists():
            # Prefer freeze-canonical artifacts; do not silently rewrite hashes.
            model = load_pca(pca_path)
            digest = sha256_file(pca_path)
        else:
            model = fit_pca(train_x, r)
            digest = save_pca(model, pca_path)
        out["pca_artifacts"][str(r)] = {
            "path": str(pca_path.relative_to(root)),
            "sha256": digest,
        }
        entry: dict[str, Any] = {"r": r, "envs": {}}
        for env_id in envs:
            manifest_path = root / "data/manifests" / f"{env_id}_manifest.json"
            if not manifest_path.exists():
                continue
            m = json.loads(manifest_path.read_text())
            if env_id == fit_id:
                subsets = ("val", "test")
            else:
                subsets = ("test",)
            entry["envs"][env_id] = {}
            for subset in subsets:
                if subset not in m.get("splits", {}):
                    continue
                entry["envs"][env_id][subset] = eval_pca_subset(
                    root, env_id, subset, model, rms=rms, fit_id=fit_id
                )
        out["by_r"][str(r)] = entry
    return out
