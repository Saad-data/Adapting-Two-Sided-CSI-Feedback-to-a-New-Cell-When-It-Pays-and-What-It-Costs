"""Augment full_grid_eval JSON: E1 val rows + reporting metadata.

Usage:
  python scripts/augment_full_grid_report.py results/logs/full_grid_eval_*.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.baselines.pca import load_normalized, load_pca, pca_artifact_path, pca_nmse, reconstruct_pca  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.compressibility import METRIC_DEFINITIONS, user_power_cv_table  # noqa: E402
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.models.losses import nmse_loss  # noqa: E402

E1 = "e1_umi"
NMSE_R = (32, 64, 128, 256)
PREC_R = (32, 64, 128, 256)


class _Norm(torch.utils.data.Dataset):
    def __init__(self, base, rms):
        self.base, self.rms = base, rms

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, u = self.base[i]
        return x / self.rms, u


def train_rms(root: Path) -> float:
    return float(json.loads((root / "data/processed/_fitted/scale.json").read_text())["train_rms"])


def eval_transform_nmse(model, loader, device: str) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            x_hat, _ = model(x)
            losses.append(float(nmse_loss(x_hat, x)))
    return float(np.mean(losses))


def agg(rows, key):
    v = [r[key] for r in rows]
    return {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else max(
        (root / "results/logs").glob("full_grid_eval_*.json"), key=lambda p: p.stat().st_mtime
    )
    payload = json.loads(path.read_text())
    rms = train_rms(root)
    batch = int(yaml.safe_load((root / "configs/default.yaml").read_text())["train"]["batch_size"])
    device = "cpu"

    # Unique checkpoints from existing test rows
    seen = set()
    ckpt_rows = []
    for row in payload["rows"]:
        key = row["checkpoint"]
        if key in seen:
            continue
        seen.add(key)
        ckpt_rows.append(row)

    val_rows = []
    repro = []
    for row in ckpt_rows:
        ckpt_path = root / "results/checkpoints" / row["checkpoint"]
        model, meta = load_checkpoint(ckpt_path, device)
        ds = _Norm(CSIDataset(root, E1, "val"), rms)
        loader = DataLoader(ds, batch_size=batch, shuffle=False)
        v = eval_transform_nmse(model, loader, device)
        val_rows.append(
            {
                **{k: row[k] for k in ("checkpoint", "loss", "r", "seed", "provenance")},
                "env": E1,
                "subset": "val",
                "transform_nmse": v,
                "checkpoint_best_val_metric": float(meta.get("best_val_metric", float("nan"))),
                "best_epoch": int(meta.get("best_epoch", 0)),
            }
        )
        if row["loss"] == "nmse" and row["r"] in (32, 128):
            repro.append(
                {
                    "r": row["r"],
                    "seed": row["seed"],
                    "eval_val": v,
                    "ckpt_best_val": float(meta["best_val_metric"]),
                    "delta": v - float(meta["best_val_metric"]),
                }
            )

    payload["e1_val_rows"] = val_rows
    payload["reporting"] = {
        "convention": "report_test_everywhere",
        "val_usage": "early_stopping_diagnostic_only",
        "metric_definitions": METRIC_DEFINITIONS,
        "user_power_cv": user_power_cv_table(
            root,
            ("e1_umi", "e2_uma", "e3_rma", "e4_raymobtime"),
            "test",
            extra=(("e4_raymobtime", "e4_raymobtime"),),
        ),
        "val_repro_check": {
            "description": "eval path on E1 val must match checkpoint best_val_metric",
            "max_abs_delta": max(abs(x["delta"]) for x in repro),
            "per_seed": repro,
        },
        "nmse_compressibility": {
            "ranks": list(NMSE_R),
            "subset": "test",
            "env": E1,
            "note": "NMSE loss only; all ranks use correct checkpoints (aligned r32/128, sweep r64/256)",
        },
        "precoding_comparison": {
            "ranks": list(PREC_R),
            "subset": "test",
            "env": E1,
            "note": "r32 precoding uses aligned_nmsestop; r64/128/256 use aligned (sigma2=0.015, full 256 SC)",
        },
    }

    # Build compressibility curves on E1 test
    test_e1 = [r for r in payload["rows"] if r["env"] == E1 and r["subset"] == "test"]
    pca_e1_test = {}
    for r in NMSE_R:
        x = load_normalized(root, E1, "test", rms=rms)
        m = load_pca(pca_artifact_path(root, r))
        pca_e1_test[str(r)] = pca_nmse(x, reconstruct_pca(x, m))

    pca_val = {}
    for r in NMSE_R:
        x = load_normalized(root, E1, "val", rms=rms)
        m = load_pca(pca_artifact_path(root, r))
        pca_val[str(r)] = pca_nmse(x, reconstruct_pca(x, m))

    payload["reporting"]["mse_pca_reference_transform_nmse"] = {
        "test": pca_e1_test,
        "val": pca_val,
        "note": METRIC_DEFINITIONS["mse_pca_reference_nmse"],
    }
    payload["reporting"]["e1_pca_transform_nmse"] = payload["reporting"]["mse_pca_reference_transform_nmse"]
    payload["reporting"]["e1_test_transform_nmse"] = {}
    for loss in ("nmse", "precoding"):
        payload["reporting"]["e1_test_transform_nmse"][loss] = {}
        ranks = NMSE_R if loss == "nmse" else PREC_R
        for r in ranks:
            sub = [x for x in test_e1 if x["loss"] == loss and x["r"] == r]
            if sub:
                payload["reporting"]["e1_test_transform_nmse"][loss][str(r)] = agg(
                    sub, "transform_nmse"
                )

    # Val-test gap table for nmse aligned
    payload["reporting"]["e1_val_test_gap_nmse_aligned"] = {}
    for r in (32, 128):
        vt = [
            x
            for x in test_e1
            if x["loss"] == "nmse" and x["r"] == r and x["provenance"] == "aligned"
        ]
        vv = [x for x in val_rows if x["loss"] == "nmse" and x["r"] == r]
        payload["reporting"]["e1_val_test_gap_nmse_aligned"][str(r)] = {
            "val_mean": agg(vv, "transform_nmse")["mean"],
            "test_mean": agg(vt, "transform_nmse")["mean"],
            "gap": agg(vt, "transform_nmse")["mean"] - agg(vv, "transform_nmse")["mean"],
            "mse_pca_val": pca_val[str(r)],
            "mse_pca_test": pca_e1_test[str(r)],
            "pca_val": pca_val[str(r)],
            "pca_test": pca_e1_test[str(r)],
        }

    out = path.with_name(path.stem + "_augmented.json")
    out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out}")
    print("\n=== Val repro (nmse aligned r=32/128) ===")
    for r in (32, 128):
        sub = [x for x in repro if x["r"] == r]
        print(f"r={r}: max |delta|={max(abs(x['delta']) for x in sub):.2e}")
    print("\n=== E1 compressibility (TEST — use in paper) ===")
    print(f"{'r':>4}  {'PCA':>8}  {'NMSE':>8}  {'Prec':>8}")
    for r in NMSE_R:
        nm = payload["reporting"]["e1_test_transform_nmse"]["nmse"].get(str(r), {})
        pr = payload["reporting"]["e1_test_transform_nmse"]["precoding"].get(str(r), {})
        pca = pca_e1_test[str(r)]
        nm_s = f"{nm['mean']:.4f}" if nm else "   —"
        pr_s = f"{pr['mean']:.4f}" if pr else "   —"
        print(f"{r:4d}  {pca:8.4f}  {nm_s:>8}  {pr_s:>8}")
    print("\n(val-only diagnostic: r32 nmse val 0.7344, r128 0.4654)")


if __name__ == "__main__":
    main()
