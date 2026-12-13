"""Checkpoint JSON sidecars (Phase 0.3).

Weights notation: theta_{train_env}|P_{prep_env}. Never a bare theta_E4.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from csixenv.eval.deployment import weights_label


def git_commit(root: str | Path) -> str:
    root = Path(root).resolve()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def sidecar_path(ckpt_path: str | Path) -> Path:
    p = Path(ckpt_path)
    return p.with_suffix(p.suffix + ".json") if p.suffix else Path(str(p) + ".json")


def write_sidecar(
    ckpt_path: str | Path,
    *,
    train_env: str,
    prep_env: str,
    init: str,
    optimizer: str,
    hyperparameters: dict[str, Any] | None = None,
    data_subset_ids: list[int] | None = None,
    manifest_hash: str = "",
    git_commit_hash: str | None = None,
    root: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write / overwrite the JSON sidecar next to a checkpoint."""
    ckpt_path = Path(ckpt_path)
    if root is None:
        root = ckpt_path.parents[2] if len(ckpt_path.parents) >= 2 else ckpt_path.parent
    commit = git_commit_hash if git_commit_hash is not None else git_commit(root)
    payload: dict[str, Any] = {
        "checkpoint": str(ckpt_path.name),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "train_env": train_env,
        "prep_env": prep_env,
        "weights": weights_label(train_env, prep_env),
        "init": init,
        "optimizer": optimizer,
        "hyperparameters": hyperparameters or {},
        "data_subset_ids": data_subset_ids or [],
        "git_commit": commit,
        "manifest_hash": manifest_hash,
    }
    if extra:
        payload.update(extra)
    out = sidecar_path(ckpt_path)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    return out


def load_sidecar(ckpt_path: str | Path) -> dict[str, Any] | None:
    path = sidecar_path(ckpt_path)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def backfill_from_checkpoint(
    ckpt_path: str | Path,
    *,
    root: str | Path,
    prep_env: str | None = None,
    init: str | None = None,
    optimizer: str = "adam",
) -> Path:
    """Create a sidecar from fields already stored inside a .pt payload."""
    import torch

    ckpt_path = Path(ckpt_path)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    train_env = str(payload.get("train_env") or payload.get("fit_id") or "unknown")
    prep = prep_env or str(payload.get("fit_id") or train_env)
    if init is None:
        if payload.get("linear_only"):
            init = f"pca_{prep}|linear_only"
        else:
            init = f"pca_{prep}"
    return write_sidecar(
        ckpt_path,
        train_env=train_env,
        prep_env=prep,
        init=init,
        optimizer=optimizer,
        hyperparameters={
            "latent_dim": payload.get("latent_dim"),
            "loss": payload.get("loss"),
            "best_epoch": payload.get("best_epoch"),
            "best_val_metric": payload.get("best_val_metric"),
            "train_rms": payload.get("train_rms"),
        },
        manifest_hash=str(payload.get("manifest_sha256", "")),
        root=root,
        extra={
            "seed": payload.get("seed"),
            "pca_artifact_sha256": payload.get("pca_artifact_sha256"),
            "fitted_files_sha256": payload.get("fitted_files_sha256"),
        },
    )
