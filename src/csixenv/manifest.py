"""Manifest-locked evaluation: SHA-256 hashes and frozen user splits.

Before any training run, ``build()`` hashes every processed tensor (plus shared
``_fitted`` artifacts) and freezes train/val/test indices for E1 or
adaptation/test pools for E2–E4. Manifests are committed to git; every data
load re-verifies hashes. ``assert_disjoint()`` blocks cross-environment leakage
by comparing file-hash sets (excluding deliberately shared ``_fitted`` files).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from csixenv.fitted import (
    BY_FIT_DIRNAME,
    DEFAULT_FIT_ID,
    LEGACY_FITTED_REL_PATHS,
    fitted_files,
    fitted_rel_paths,
    is_fitted_rel_path,
    legacy_processed_env_dir,
    processed_env_dir,
    processed_tensor_paths,
    rel_path,
    resolve_fitted_dir,
    split_path,
)

ADAPTATION_POOL_SIZE = 100
ADAPTATION_SEED = 2026

# Backward-compatible alias for tests/docs referencing legacy paths.
FITTED_REL_PATHS = LEGACY_FITTED_REL_PATHS

TRAIN_ENV = "e1_umi"
VALID_E1_SUBSETS = frozenset({"train", "val", "test"})
VALID_EVAL_SUBSETS = frozenset({"adaptation", "test"})


class ManifestError(RuntimeError):
    """Raised on hash mismatch, missing files, or leakage violations."""


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _rel(root: Path, path: Path) -> str:
    return rel_path(root, path)


def _processed_files(root: Path, env_id: str) -> list[Path]:
    """Processed tensors for non-v2 envs: prefer by_fit/e1_umi/, else flat legacy."""
    ns = processed_env_dir(root, env_id, DEFAULT_FIT_ID)
    if (ns / "x.npy").exists() and (ns / "user_scale.npy").exists():
        return [ns / "x.npy", ns / "user_scale.npy"]
    env_dir = legacy_processed_env_dir(root, env_id)
    files = [env_dir / "x.npy", env_dir / "user_scale.npy"]
    missing = [p for p in files if not p.exists()]
    if missing:
        raise ManifestError(
            f"[{env_id}] missing processed files: "
            + ", ".join(_rel(root, p) for p in missing)
        )
    return files


def _has_train_val_test_cfg(env_cfg: dict[str, Any]) -> bool:
    return "split" in env_cfg and "seed_split" in env_cfg


def _fitted_env_splits(root: Path, env_id: str) -> dict[str, list[int]]:
    split_file = split_path(resolve_fitted_dir(root, env_id))
    if not split_file.exists():
        raise ManifestError(
            f"[{env_id}] split missing — run preprocess.py --fit-env {env_id} first"
        )
    split = json.loads(split_file.read_text())
    for key in ("train", "val", "test"):
        if key not in split:
            raise ManifestError(f"{split_file.name} missing key '{key}'")
    return {k: [int(i) for i in split[k]] for k in ("train", "val", "test")}


def _discover_transform_fit_ids(root: Path, env_id: str) -> list[str]:
    """Fit namespaces with processed tensors for env_id."""
    found: list[str] = []
    by_fit_root = root / "data/processed" / BY_FIT_DIRNAME
    if by_fit_root.exists():
        for fit_dir in sorted(by_fit_root.iterdir()):
            if fit_dir.is_dir() and (fit_dir / env_id / "x.npy").exists():
                found.append(fit_dir.name)
    flat = legacy_processed_env_dir(root, env_id) / "x.npy"
    if flat.exists() and DEFAULT_FIT_ID not in found:
        found.insert(0, DEFAULT_FIT_ID)
    return found


def _num_users_for_env(root: Path, env_id: str) -> int:
    raw = root / "data/raw" / env_id / "H.npy"
    if raw.exists():
        return int(np.load(raw, mmap_mode="r").shape[0])
    for fit_id in _discover_transform_fit_ids(root, env_id):
        paths = processed_tensor_paths(root, env_id, fit_id)
        if paths[0].exists():
            return int(np.load(paths[0], mmap_mode="r").shape[0])
    raise ManifestError(f"[{env_id}] cannot determine num_users — missing raw and processed data")


def _raw_files(root: Path, env_id: str) -> list[Path]:
    raw_h = root / "data/raw" / env_id / "H.npy"
    if not raw_h.exists():
        raise ManifestError(
            f"[{env_id}] missing raw channel file: {_rel(root, raw_h)}"
        )
    return [raw_h]


def _legacy_fitted_files(root: Path) -> list[Path]:
    fitted = root / "data/processed/_fitted"
    files = [fitted / name.rsplit("/", 1)[-1] for name in LEGACY_FITTED_REL_PATHS]
    missing = [p for p in files if not p.exists()]
    if missing:
        raise ManifestError(
            "missing shared _fitted files (run preprocess.py on E1 first): "
            + ", ".join(_rel(root, p) for p in missing)
        )
    return files


def _default_sweep_r(root: Path) -> tuple[int, ...]:
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    return tuple(int(r) for r in cfg["model"]["sweep_r"])


def _use_namespaced_fitted(root: Path, fit_id: str, sweep_r: tuple[int, ...]) -> bool:
    try:
        fitted_files(root, fit_id, sweep_r)
        return True
    except Exception:
        return False


def _e1_splits(root: Path, fit_id: str = DEFAULT_FIT_ID) -> dict[str, list[int]]:
    split_file = split_path(resolve_fitted_dir(root, fit_id))
    if not split_file.exists():
        raise ManifestError(
            f"E1 split missing — run preprocess.py --fit-env {fit_id} first"
        )
    split = json.loads(split_file.read_text())
    for key in ("train", "val", "test"):
        if key not in split:
            raise ManifestError(f"{split_file.name} missing key '{key}'")
    return {k: [int(i) for i in split[k]] for k in ("train", "val", "test")}


def _eval_splits(num_users: int) -> dict[str, list[int]]:
    """Frozen adaptation + test pools for non-E1 environments."""
    rng = np.random.default_rng(ADAPTATION_SEED)
    perm = [int(i) for i in rng.permutation(num_users)]
    if num_users > ADAPTATION_POOL_SIZE:
        adapt_size = ADAPTATION_POOL_SIZE
    else:
        adapt_size = max(1, num_users // 5)
    adaptation = sorted(perm[:adapt_size])
    test = sorted(perm[adapt_size:])
    return {"adaptation": adaptation, "test": test}


def build(
    root: str | Path,
    env_id: str,
    *,
    fit_id: str = DEFAULT_FIT_ID,
    sweep_r: tuple[int, ...] | None = None,
    force: bool = False,
) -> Path:
    """Hash processed tensors and freeze splits -> data/manifests/<env_id>_manifest.json."""
    root = Path(root).resolve()
    out = root / "data/manifests" / f"{env_id}_manifest.json"
    if out.exists() and not force:
        raise ManifestError(
            f"manifest already exists: {out} (pass force=True to overwrite)"
        )

    env_cfg = yaml.safe_load(
        (root / f"configs/environments/{env_id}.yaml").read_text()
    )
    if sweep_r is None:
        cfg_path = root / "configs/default.yaml"
        sweep_r = _default_sweep_r(root) if cfg_path.exists() else ()

    num_users = _num_users_for_env(root, env_id)
    transform_fit_ids = _discover_transform_fit_ids(root, env_id)
    is_v2 = _has_train_val_test_cfg(env_cfg) and env_id != TRAIN_ENV

    files: dict[str, str] = {}
    for p in _raw_files(root, env_id):
        files[_rel(root, p)] = sha256_file(p)

    transforms: dict[str, Any] = {}
    if is_v2 and transform_fit_ids:
        for tfid in transform_fit_ids:
            for p in processed_tensor_paths(root, env_id, tfid):
                if not p.exists():
                    raise ManifestError(f"[{env_id}] missing v2 transform file: {_rel(root, p)}")
                files[_rel(root, p)] = sha256_file(p)
            transforms[tfid] = {
                "fit_id": tfid,
                "processed_paths": [_rel(root, p) for p in processed_tensor_paths(root, env_id, tfid)],
            }
        oracle_fit = env_id if env_id in transform_fit_ids else fit_id
        if _use_namespaced_fitted(root, oracle_fit, sweep_r):
            for p in fitted_files(root, oracle_fit, sweep_r):
                files[_rel(root, p)] = sha256_file(p)
    else:
        for p in _processed_files(root, env_id):
            files[_rel(root, p)] = sha256_file(p)
        namespaced = _use_namespaced_fitted(root, fit_id, sweep_r)
        if namespaced:
            for p in fitted_files(root, fit_id, sweep_r):
                files[_rel(root, p)] = sha256_file(p)
        else:
            for p in _legacy_fitted_files(root):
                files[_rel(root, p)] = sha256_file(p)

    if env_id == TRAIN_ENV:
        splits = _e1_splits(root, fit_id)
    elif is_v2:
        splits = _fitted_env_splits(root, env_id)
    else:
        splits = _eval_splits(num_users)

    manifest: dict[str, Any] = {
        "env_id": env_id,
        "role": env_cfg.get("role", "unknown"),
        "simulator": env_cfg.get("simulator", "unknown"),
        "scenario": env_cfg.get("scenario", ""),
        "num_users": num_users,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": files,
        "splits": splits,
        "adaptation_pool_size": ADAPTATION_POOL_SIZE,
        "adaptation_seed": ADAPTATION_SEED,
    }

    if is_v2:
        manifest["protocol_version"] = "v2"
        manifest["gen_seed"] = env_cfg.get("gen_seed")
        manifest["seed_split"] = env_cfg.get("seed_split")
        manifest["split_fractions"] = env_cfg.get("split")
        manifest["transforms"] = transforms
        gen_cfg_path = root / "data/raw" / env_id / "gen_config.json"
        if gen_cfg_path.exists():
            manifest["gen_config"] = json.loads(gen_cfg_path.read_text())
        oracle_fit = env_id
        manifest["oracle_fit_id"] = oracle_fit
        if _use_namespaced_fitted(root, oracle_fit, sweep_r):
            manifest["sweep_r"] = list(sweep_r)
            manifest["fitted_rel_paths"] = list(fitted_rel_paths(oracle_fit, sweep_r))
    elif _use_namespaced_fitted(root, fit_id, sweep_r):
        manifest["fit_id"] = fit_id
        manifest["sweep_r"] = list(sweep_r)
        manifest["fitted_rel_paths"] = list(fitted_rel_paths(fit_id, sweep_r))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))
    return out


def load(root: str | Path, env_id: str) -> dict[str, Any]:
    path = Path(root).resolve() / "data/manifests" / f"{env_id}_manifest.json"
    if not path.exists():
        raise ManifestError(f"manifest not found: {path}")
    return json.loads(path.read_text())


def verify(root: str | Path, env_id: str, manifest: dict[str, Any] | None = None) -> None:
    """Recompute SHA-256 for every listed file; raise ManifestError on mismatch."""
    root = Path(root).resolve()
    manifest = manifest or load(root, env_id)
    if manifest.get("env_id") != env_id:
        raise ManifestError(
            f"manifest env_id mismatch: expected {env_id}, got {manifest.get('env_id')}"
        )
    for rel_path, expected in manifest["files"].items():
        path = root / rel_path
        if not path.exists():
            raise ManifestError(f"[{env_id}] missing file listed in manifest: {rel_path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ManifestError(
                f"[{env_id}] hash mismatch for {rel_path}\n"
                f"  expected: {expected}\n"
                f"  actual:   {actual}"
            )


def subset_indices(manifest: dict[str, Any], subset: str) -> list[int]:
    splits = manifest["splits"]
    if subset not in splits:
        valid = ", ".join(sorted(splits))
        raise ManifestError(f"unknown subset '{subset}' (valid: {valid})")
    return list(splits[subset])


def _env_hash_set(manifest: dict[str, Any], *, exclude_fitted: bool) -> set[str]:
    files = manifest["files"]
    if exclude_fitted:
        return {
            h
            for rel, h in files.items()
            if not is_fitted_rel_path(rel.replace("\\", "/"))
        }
    return set(files.values())


def assert_disjoint(
    train_manifest: dict[str, Any],
    eval_manifest: dict[str, Any],
) -> None:
    """Require zero shared content hashes between train and eval environments.

    Deliberately shared ``_fitted`` artifacts are excluded. Evaluating an
    environment against itself is rejected.
    """
    train_id = train_manifest["env_id"]
    eval_id = eval_manifest["env_id"]
    if train_id == eval_id:
        raise ManifestError(
            f"cannot evaluate {eval_id} against itself (train and eval are identical)"
        )

    train_hashes = _env_hash_set(train_manifest, exclude_fitted=True)
    eval_hashes = _env_hash_set(eval_manifest, exclude_fitted=True)
    overlap = train_hashes & eval_hashes
    if overlap:
        raise ManifestError(
            f"shared file content between {train_id} and {eval_id}: "
            f"{len(overlap)} identical hash(es) — possible data leakage"
        )


def _subset_ids_sha256(user_ids: list[int] | list) -> str:
    return hashlib.sha256(
        json.dumps([int(i) for i in user_ids], separators=(",", ":")).encode()
    ).hexdigest()


def assert_fitted_source_isolation(root: str | Path, fit_id: str) -> None:
    """Require ``_fitted/<fit_id>/fit_meta.json`` to record its source env/split.

    An E1 namespace must never list ``source_env=e4_*``. Few-shot / hybrid
    namespaces that store ``train_user_indices`` must hash them into the meta
    (field ``subset_user_ids_sha256``); if missing, this helper writes it only
    when ``repair=False`` raises — call ``hash_fewshot_fitted_namespaces`` to
    backfill.
    """
    root = Path(root).resolve()
    fitted = resolve_fitted_dir(root, fit_id)
    meta_path = fitted / "fit_meta.json"
    if not meta_path.exists():
        raise ManifestError(f"missing fit_meta.json for fit_id={fit_id!r} at {meta_path}")
    meta = json.loads(meta_path.read_text())
    source_env = meta.get("source_env") or meta.get("fit_env")
    if not source_env:
        raise ManifestError(
            f"fit_id={fit_id!r}: fit_meta.json must record fit_env / source_env"
        )
    has_split = any(
        k in meta for k in ("seed_split", "source_split", "seed", "k_shot")
    )
    if not has_split:
        raise ManifestError(
            f"fit_id={fit_id!r}: fit_meta.json must record seed_split, seed, or k_shot"
        )

    # Bare E1 fit id must not claim an E4 source_env field.
    if fit_id == DEFAULT_FIT_ID and str(meta.get("source_env", "")).startswith("e4"):
        raise ManifestError(
            f"fit_id={fit_id!r} claims E1 but source_env={meta.get('source_env')!r}"
        )

    subset_ids = (
        meta.get("subset_user_ids")
        or meta.get("fewshot_user_ids")
        or meta.get("train_user_indices")
    )
    if subset_ids is not None:
        expected = meta.get("subset_user_ids_sha256")
        actual = _subset_ids_sha256(list(subset_ids))
        if expected is None:
            raise ManifestError(
                f"fit_id={fit_id!r}: few-shot namespace missing subset_user_ids_sha256 "
                f"(run archive/diagnostics/hash_fewshot_fitted_namespaces.py)"
            )
        if expected != actual:
            raise ManifestError(
                f"fit_id={fit_id!r}: subset_user_ids_sha256 mismatch"
            )


def hash_fewshot_fitted_namespaces(root: str | Path) -> list[str]:
    """Backfill ``subset_user_ids_sha256`` into few-shot / hybrid fit_meta files."""
    root = Path(root).resolve()
    base = root / "data/processed/_fitted"
    updated: list[str] = []
    if not base.is_dir():
        return updated
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        meta_path = d / "fit_meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        subset_ids = (
            meta.get("subset_user_ids")
            or meta.get("fewshot_user_ids")
            or meta.get("train_user_indices")
        )
        if subset_ids is None:
            continue
        digest = _subset_ids_sha256(list(subset_ids))
        if meta.get("subset_user_ids_sha256") == digest:
            continue
        meta["subset_user_ids_sha256"] = digest
        if "source_env" not in meta:
            # Hybrid namespaces are fitted from E4 raw H under a named condition.
            meta["source_env"] = "e4_raymobtime" if "e4" in d.name else meta.get("fit_env")
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        updated.append(d.name)
    return updated


def assert_all_fitted_sources(root: str | Path) -> list[str]:
    """Run ``assert_fitted_source_isolation`` on every ``_fitted/<fit_id>``."""
    root = Path(root).resolve()
    base = root / "data/processed/_fitted"
    checked: list[str] = []
    if not base.is_dir():
        return checked
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        if (d / "fit_meta.json").exists():
            assert_fitted_source_isolation(root, d.name)
            checked.append(d.name)
    return checked
