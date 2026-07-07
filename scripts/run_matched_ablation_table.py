"""Matched aligned ablation table: nmse_aligned vs precoding (nmsestop @ r=32, aligned @ r=128)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.eval.spectral_efficiency import evaluate_se_grouped  # noqa: E402
from csixenv.models.losses import nmse_loss  # noqa: E402


class _NormalizedValSet(torch.utils.data.Dataset):
    def __init__(self, base: CSIDataset, rms: float):
        self.base = base
        self.rms = rms

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, user = self.base[idx]
        return x / self.rms, user


def eval_transform_nmse(model, loader, device: str) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            x_hat, _ = model(x)
            losses.append(float(nmse_loss(x_hat, x)))
    return float(np.mean(losses))


def train_rms(root: Path) -> float:
    scale = json.loads((root / "data/processed/_fitted/scale.json").read_text())
    return float(scale["train_rms"])


def precoding_glob(root: Path, r: int) -> str:
    if r == 32:
        return "precoding_aligned_nmsestop_r32_seed*.pt"
    return f"precoding_aligned_r{r}_seed*.pt"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    ev = cfg["eval"]
    nsc = int(cfg["system"]["nsc"])
    sigma2 = float(ev["se_sigma2"])
    G = int(ev["se_group_size"])
    group_seed = int(ev["se_group_seed"])
    rs = (32, 128)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rms = train_rms(root)
    val_ds = _NormalizedValSet(CSIDataset(root, "e1_umi", "val"), rms)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["train"]["batch_size"]), shuffle=False)

    rows = []
    for r in rs:
        for loss, pattern in (
            ("nmse", f"nmse_aligned_r{r}_seed*.pt"),
            ("precoding", precoding_glob(root, r)),
        ):
            for ckpt in sorted((root / "results/checkpoints").glob(pattern)):
                seed = int(ckpt.stem.split("seed")[-1])
                model, meta = load_checkpoint(ckpt, device)
                val_nmse = eval_transform_nmse(model, val_loader, device)
                se_test = evaluate_se_grouped(
                    root, "e1_umi", "test", model, nsc, sigma2, G, group_seed, device=device
                )
                rows.append(
                    {
                        "loss": loss,
                        "r": r,
                        "seed": seed,
                        "checkpoint": ckpt.name,
                        "val_transform_nmse": val_nmse,
                        "best_epoch": int(meta.get("best_epoch", 0)),
                        "early_stop_metric": meta.get("early_stop_metric"),
                        "zf_loss_pct": se_test["zf"]["se_loss_pct_mean"],
                        "mrt_loss_pct": se_test["mrt"]["se_loss_pct_mean"],
                    }
                )

    out_dir = root / "results/logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"matched_ablation_{stamp}.json"
    out_path.write_text(json.dumps({"rows": rows}, indent=2))

    print(f"wrote {out_path}\n")
    print("=== Matched aligned ablation (E1 val NMSE, E1 test SE-loss-%, n=5) ===")
    print(f"r=32 precoding: aligned_nmsestop  |  r=128 precoding: aligned (loss early-stop)")
    hdr = f"{'loss':<12} {'r':>4} {'val NMSE':>18} {'ZF%':>12} {'MRT%':>12} {'best_ep':>8}"
    print(hdr)
    print("-" * len(hdr))

    for r in rs:
        nmse_rows = [x for x in rows if x["loss"] == "nmse" and x["r"] == r]
        prec_rows = [x for x in rows if x["loss"] == "precoding" and x["r"] == r]
        if len(nmse_rows) < 5 or len(prec_rows) < 5:
            print(f"  r={r}: incomplete ({len(nmse_rows)} nmse, {len(prec_rows)} precoding)")
            continue
        for loss in ("nmse", "precoding"):
            sub = nmse_rows if loss == "nmse" else prec_rows
            nm = float(np.mean([x["val_transform_nmse"] for x in sub]))
            ns = float(np.std([x["val_transform_nmse"] for x in sub]))
            zf = float(np.mean([x["zf_loss_pct"] for x in sub]))
            zs = float(np.std([x["zf_loss_pct"] for x in sub]))
            mrt = float(np.mean([x["mrt_loss_pct"] for x in sub]))
            ms = float(np.std([x["mrt_loss_pct"] for x in sub]))
            ep = float(np.mean([x["best_epoch"] for x in sub]))
            print(
                f"{loss:<12} {r:4d} {nm:6.4f} ± {ns:.4f}   "
                f"{zf:6.2f} ± {zs:.2f}   {mrt:6.2f} ± {ms:.2f}   {ep:5.0f}"
            )
        nm = float(np.mean([x["val_transform_nmse"] for x in nmse_rows]))
        pm = float(np.mean([x["val_transform_nmse"] for x in prec_rows]))
        zf_d = float(np.mean([x["zf_loss_pct"] for x in prec_rows])) - float(
            np.mean([x["zf_loss_pct"] for x in nmse_rows])
        )
        mrt_d = float(np.mean([x["mrt_loss_pct"] for x in prec_rows])) - float(
            np.mean([x["mrt_loss_pct"] for x in nmse_rows])
        )
        pen = 100.0 * (pm - nm) / (nm + 1e-12)
        print(
            f"  → r={r}: transform penalty {pen:+.2f}%  ΔZF {zf_d:+.2f} pp  ΔMRT {mrt_d:+.2f} pp"
        )


if __name__ == "__main__":
    main()
