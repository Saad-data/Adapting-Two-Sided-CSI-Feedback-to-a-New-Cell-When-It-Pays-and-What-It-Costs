"""Cell C: target-preproc + source-weights (E4 beams+scale, E1 checkpoint weights).

Scores existing E1 checkpoints on E4 Protocol v2 test using:
  transform: data/processed/by_fit/e4_raymobtime/e4_raymobtime/
  weights:   E1-trained checkpoints (fit_id=e1_umi)

Not beam-only — see factorial Cell B for E4 beams + E1 scale + E1 weights.

Usage:
  python scripts/run_e4_v2_cell_C_target_preproc_eval.py
  python scripts/run_e4_v2_cell_C_target_preproc_eval.py --zeroshot-log results/logs/e4_v2_zeroshot_*.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.git_guard import DirtyTreeError, assert_clean_git  # noqa: E402

from csixenv import manifest  # noqa: E402
from csixenv.baselines.pca import (  # noqa: E402
    load_normalized,
    load_pca,
    pca_artifact_path,
    pca_nmse,
    reconstruct_pca,
    train_rms,
)
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.fitted import (  # noqa: E402
    BY_FIT_DIRNAME,
    DEFAULT_FIT_ID,
    fitted_dir,
    processed_env_dir,
    rel_path,
    resolve_fitted_dir,
)
from csixenv.models.losses import nmse_loss  # noqa: E402

CHECKPOINT_SOURCE_ENV = DEFAULT_FIT_ID
EVAL_ENV = "e4_raymobtime"
FIT_ID = EVAL_ENV
SUBSET = "test"
ZEROSHOT_FIT_ID = DEFAULT_FIT_ID
EVAL_TYPE = "e4_v2_cell_C_target_preproc"


class _NormalizedSet(torch.utils.data.Dataset):
    def __init__(self, base: CSIDataset, rms: float):
        self.base = base
        self.rms = rms

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, user = self.base[idx]
        return x / self.rms, user


def manifest_sha256(root: Path, env_id: str) -> str:
    path = root / "data/manifests" / f"{env_id}_manifest.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transform_namespace_rel(env_id: str, fit_id: str) -> str:
    return f"data/processed/{BY_FIT_DIRNAME}/{fit_id}/{env_id}"


def verify_preconditions(root: Path) -> dict:
    manifest.verify(root, CHECKPOINT_SOURCE_ENV)
    manifest.verify(root, EVAL_ENV)
    train_m = manifest.load(root, CHECKPOINT_SOURCE_ENV)
    eval_m = manifest.load(root, EVAL_ENV)
    manifest.assert_disjoint(train_m, eval_m)

    if eval_m.get("protocol_version") != "v2":
        raise SystemExit(
            f"{EVAL_ENV} manifest is not Protocol v2 "
            f"(got {eval_m.get('protocol_version')!r})"
        )

    test_idx = manifest.subset_indices(eval_m, SUBSET)
    if not test_idx:
        raise SystemExit(f"{EVAL_ENV} {SUBSET} split is empty")

    zeroshot_dir = processed_env_dir(root, EVAL_ENV, ZEROSHOT_FIT_ID)
    oracle_dir = processed_env_dir(root, EVAL_ENV, FIT_ID)
    if not (oracle_dir / "x.npy").exists():
        raise SystemExit(
            f"missing target-preproc transform at {oracle_dir.relative_to(root)}\n"
            f"Run: python scripts/preprocess.py --fit-env {FIT_ID} --envs {EVAL_ENV}"
        )
    if str(oracle_dir.resolve()) == str(zeroshot_dir.resolve()):
        raise SystemExit("target-preproc and zero-shot processed paths must differ")

    fitted_root = fitted_dir(root, FIT_ID)
    if not (fitted_root / "beam_indices.npy").exists():
        raise SystemExit(f"missing E4 fitted namespace: {fitted_root.relative_to(root)}")
    resolve_fitted_dir(root, FIT_ID)

    x_rel = f"{transform_namespace_rel(EVAL_ENV, FIT_ID)}/x.npy"
    if x_rel not in eval_m.get("files", {}):
        raise SystemExit(f"v2 manifest missing target-preproc transform file: {x_rel}")

    CSIDataset(root, EVAL_ENV, SUBSET, fit_id=FIT_ID)

    return {
        "checkpoint_source_env": CHECKPOINT_SOURCE_ENV,
        "eval_env": EVAL_ENV,
        "fit_id": FIT_ID,
        "subset": SUBSET,
        "num_users": len(test_idx),
        "transform_namespace": transform_namespace_rel(EVAL_ENV, FIT_ID),
        "transform_namespace_abs": rel_path(root, oracle_dir),
        "fitted_namespace": rel_path(root, fitted_root),
        "rejected_transform_namespace": transform_namespace_rel(EVAL_ENV, ZEROSHOT_FIT_ID),
        "train_manifest_sha256": manifest_sha256(root, CHECKPOINT_SOURCE_ENV),
        "train_protocol_version": train_m.get("protocol_version", "v1"),
        "eval_manifest_sha256": manifest_sha256(root, EVAL_ENV),
        "eval_protocol_version": eval_m.get("protocol_version"),
        "gen_seed": eval_m.get("gen_seed"),
        "seed_split": eval_m.get("seed_split"),
    }


def eval_transform_nmse(model, loader, device: str) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            x_hat, _ = model(x)
            losses.append(float(nmse_loss(x_hat, x)))
    return float(np.mean(losses))


def parse_ckpt(path: Path) -> tuple[str, int, int, str]:
    name = path.stem
    m = re.match(
        r"(nmse|precoding)(?:_aligned(?:_nmsestop)?)?_r(\d+)_seed(\d+)", name
    )
    if not m:
        raise ValueError(f"unexpected checkpoint name: {path.name}")
    loss, r, seed = m.group(1), int(m.group(2)), int(m.group(3))
    if "aligned_nmsestop" in name:
        prov = "aligned_nmsestop"
    elif "aligned" in name:
        prov = "aligned"
    else:
        prov = "sweep"
    return loss, r, seed, prov


def discover_e1_checkpoints(root: Path) -> list[Path]:
    ckpt_dir = root / "results/checkpoints"
    patterns = [
        "nmse_aligned_r32_seed*.pt",
        "nmse_aligned_r128_seed*.pt",
        "nmse_r64_seed*.pt",
        "nmse_r256_seed*.pt",
        "precoding_aligned_nmsestop_r32_seed*.pt",
        "precoding_aligned_r64_seed*.pt",
        "precoding_aligned_r128_seed*.pt",
        "precoding_aligned_r256_seed*.pt",
    ]
    paths: list[Path] = []
    for pat in patterns:
        paths.extend(sorted(ckpt_dir.glob(pat)))
    if not paths:
        raise FileNotFoundError(f"no checkpoints under {ckpt_dir}")
    return paths


def pca_transform_nmse(root: Path, r: int, rms: float) -> float:
    x = load_normalized(root, EVAL_ENV, SUBSET, rms=rms, fit_id=FIT_ID)
    model = load_pca(pca_artifact_path(root, r, fit_id=FIT_ID))
    return pca_nmse(x, reconstruct_pca(x, model))


def aggregate_nmse(rows: list[dict]) -> dict:
    vals = [r["transform_nmse"] for r in rows]
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}


def aggregate_delta(rows: list[dict]) -> dict:
    vals = [r["delta_vs_zeroshot"] for r in rows if r.get("delta_vs_zeroshot") is not None]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}


def load_zeroshot_lookup(root: Path, path: Path | None) -> dict[tuple[str, str, int, int], float]:
    if path is None:
        logs = sorted((root / "results/logs").glob("e4_v2_zeroshot_*.json"))
        if not logs:
            raise FileNotFoundError("no e4_v2_zeroshot_*.json — run run_e4_v2_zeroshot_eval.py first")
        path = logs[-1]
    data = json.loads(path.read_text())
    lookup: dict[tuple[str, str, int, int], float] = {}
    for row in data["rows"]:
        key = (row["checkpoint"], row["loss"], int(row["r"]), int(row["seed"]))
        lookup[key] = float(row["transform_nmse"])
    return lookup


def main() -> None:
    try:
        assert_clean_git(Path(__file__).resolve().parents[1])
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from exc
    ap = argparse.ArgumentParser(
        description="E4 v2 Cell C: target-preproc + source weights (no training)"
    )
    ap.add_argument("--root", default=".")
    ap.add_argument("--checkpoints", nargs="*", default=None)
    ap.add_argument(
        "--zeroshot-log",
        type=Path,
        default=None,
        help="matched zero-shot JSON for transfer deltas (default: latest e4_v2_zeroshot_*.json)",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    meta = verify_preconditions(root)
    print(f"manifest verify OK  eval={meta['eval_protocol_version']}  test_users={meta['num_users']}")
    print(f"transform namespace: {meta['transform_namespace']}")
    print(f"fitted namespace:    {meta['fitted_namespace']}")
    print(f"rejected path:       {meta['rejected_transform_namespace']}")

    zs_lookup = load_zeroshot_lookup(root, args.zeroshot_log)
    rms = train_rms(root, FIT_ID)
    ckpts = [Path(p).resolve() for p in args.checkpoints] if args.checkpoints else discover_e1_checkpoints(root)

    device = args.device
    rows: list[dict] = []
    pca_by_r: dict[int, float] = {}

    for i, ckpt_path in enumerate(ckpts, 1):
        loss, r, seed, prov = parse_ckpt(ckpt_path)
        model, ckpt_meta = load_checkpoint(ckpt_path, device)
        if ckpt_meta.get("fit_id") not in (None, CHECKPOINT_SOURCE_ENV):
            print(f"  skip {ckpt_path.name}: fit_id={ckpt_meta.get('fit_id')!r}")
            continue

        ds = _NormalizedSet(CSIDataset(root, EVAL_ENV, SUBSET, fit_id=FIT_ID), rms)
        loader = DataLoader(ds, batch_size=64, shuffle=False)
        t_nmse = eval_transform_nmse(model, loader, device)

        if r not in pca_by_r:
            pca_by_r[r] = pca_transform_nmse(root, r, rms)

        ckpt_rel = str(ckpt_path.relative_to(root))
        key = (ckpt_rel, loss, r, seed)
        zs_nmse = zs_lookup.get(key)
        delta = float(t_nmse - zs_nmse) if zs_nmse is not None else None

        row = {
            "checkpoint": ckpt_rel,
            "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
            "checkpoint_source_env": CHECKPOINT_SOURCE_ENV,
            "eval_env": EVAL_ENV,
            "fit_id": FIT_ID,
            "subset": SUBSET,
            "loss": loss,
            "r": r,
            "seed": seed,
            "provenance": prov,
            "transform_namespace": meta["transform_namespace"],
            "fitted_namespace": meta["fitted_namespace"],
            "train_manifest_sha256": meta["train_manifest_sha256"],
            "eval_manifest_sha256": meta["eval_manifest_sha256"],
            "eval_protocol_version": meta["eval_protocol_version"],
            "transform_nmse": t_nmse,
            "mse_pca_reference_nmse": pca_by_r[r],
            "pca_transform_nmse": pca_by_r[r],
            "zero_shot_transform_nmse": zs_nmse,
            "delta_vs_zeroshot": delta,
            "best_epoch": int(ckpt_meta.get("best_epoch", 0)),
        }
        rows.append(row)
        delta_s = f"  ΔvsZS={delta:+.4f}" if delta is not None else ""
        print(
            f"[{i}/{len(ckpts)}] {ckpt_path.name}  r={r}  Cell C NMSE={t_nmse:.4f}  "
            f"(MSE-PCA ref {pca_by_r[r]:.4f}{delta_s})",
            flush=True,
        )

    by_r: dict[str, dict] = {}
    for r in sorted({row["r"] for row in rows}):
        r_rows = [row for row in rows if row["r"] == r]
        by_r[str(r)] = {
            "nmse": aggregate_nmse([x for x in r_rows if x["loss"] == "nmse"]),
            "precoding": aggregate_nmse([x for x in r_rows if x["loss"] == "precoding"]),
            "mse_pca_reference_nmse": pca_by_r[r],
            "pca_transform_nmse": pca_by_r[r],
            "delta_vs_zeroshot": {
                "nmse": aggregate_delta([x for x in r_rows if x["loss"] == "nmse"]),
                "precoding": aggregate_delta([x for x in r_rows if x["loss"] == "precoding"]),
            },
        }

    from csixenv.eval.compressibility import METRIC_DEFINITIONS, user_power_cv  # noqa: E402

    report = {
        "eval_type": EVAL_TYPE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metric_definitions": METRIC_DEFINITIONS,
        "user_power_cv": user_power_cv(root, EVAL_ENV, SUBSET, fit_id=FIT_ID),
        "description": (
            "E1 checkpoint weights scored on E4 v2 test with E4 target preprocessing "
            "(by_fit/e4_raymobtime/e4_raymobtime). Factorial Cell C."
        ),
        "factorial_cell": "C",
        "protocol": meta,
        "by_r": by_r,
        "rows": rows,
    }

    log_dir = root / "results/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    out = (
        Path(args.out)
        if args.out
        else log_dir / f"e4_v2_cell_C_target_preproc_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out.relative_to(root)}")
    for r in (32, 64, 128, 256):
        d = by_r.get(str(r), {}).get("delta_vs_zeroshot", {}).get("nmse", {})
        if d.get("n"):
            print(f"  r={r} NMSE Δ(Cell C − zero-shot) mean={d['mean']:+.4f}")


if __name__ == "__main__":
    main()
