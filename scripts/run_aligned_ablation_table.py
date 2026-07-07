"""Score aligned-retrain checkpoints: E1 val transform NMSE + grouped SE-loss-%.

Expects checkpoints named ``{nmse|precoding}_aligned_r{r}_seed{s}.pt`` from
``scripts/train.py --aligned``.  Produces a per-r summary table and writes JSON.
"""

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


def discover_aligned(root: Path, r: int, loss: str) -> list[Path]:
    return sorted((root / "results/checkpoints").glob(f"{loss}_aligned_r{r}_seed*.pt"))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    ev = cfg["eval"]
    nsc = int(cfg["system"]["nsc"])
    sigma2 = float(ev["se_sigma2"])
    G = int(ev["se_group_size"])
    group_seed = int(ev["se_group_seed"])
    rs = (32, 128)
    losses = ("nmse", "precoding")
    seeds_expected = tuple(cfg["train"]["seeds"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rms = train_rms(root)
    val_ds = _NormalizedValSet(CSIDataset(root, "e1_umi", "val"), rms)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["train"]["batch_size"]), shuffle=False)

    rows = []
    missing = []
    for loss in losses:
        for r in rs:
            ckpts = discover_aligned(root, r, loss)
            found_seeds = {int(p.stem.split("seed")[-1]) for p in ckpts}
            for s in seeds_expected:
                if s not in found_seeds:
                    missing.append(f"{loss}_aligned_r{r}_seed{s}")
            for ckpt in ckpts:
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
                        "val_transform_nmse": val_nmse,
                        "best_val_metric": float(meta.get("best_val_metric", float("nan"))),
                        "best_epoch": int(meta.get("best_epoch", 0)),
                        "final_epoch": int(meta.get("final_epoch", 0)),
                        "aligned_training": meta.get("aligned_training"),
                        "zf_loss_pct": se_test["zf"]["se_loss_pct_mean"],
                        "mrt_loss_pct": se_test["mrt"]["se_loss_pct_mean"],
                        "num_groups": se_test["num_groups"],
                    }
                )
                print(f"scored {ckpt.name}  val_nmse={val_nmse:.4f}", flush=True)

    out_dir = root / "results/logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"aligned_ablation_{stamp}.json"
    payload = {
        "experiment": "aligned_sigma2_fullband",
        "env": "e1_umi",
        "sigma2": sigma2,
        "group_size": G,
        "group_seed": group_seed,
        "se_subset": "test",
        "nmse_subset": "val",
        "rs": list(rs),
        "seeds_expected": list(seeds_expected),
        "missing_checkpoints": missing,
        "rows": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out_path}")

    if missing:
        print(f"\nMISSING {len(missing)} checkpoints (train not complete):")
        for m in missing:
            print(f"  {m}")

    pca_path = root / "results/logs/pca_baseline.json"
    pca_val: dict[int, float] = {}
    if pca_path.exists():
        by_r = json.loads(pca_path.read_text()).get("by_r", {})
        for r in rs:
            entry = by_r.get(str(r), {}).get("envs", {}).get("e1_umi", {}).get("val", {})
            if entry:
                pca_val[r] = float(entry["nmse_mean"])

    print("\n=== Aligned ablation (E1 val NMSE, E1 test SE-loss-%, mean ± std, n=5) ===")
    print(f"sigma2={sigma2}  G={G}  group_seed={group_seed}")
    hdr = (
        f"{'loss':<12} {'r':>4} {'val NMSE':>18} "
        f"{'ZF loss%':>16} {'MRT loss%':>16} {'best_ep':>8} {'ΔZF':>8}"
    )
    print(hdr)
    print("-" * len(hdr))

    summary = {}
    for r in rs:
        nmse_row = [x for x in rows if x["loss"] == "nmse" and x["r"] == r]
        prec_row = [x for x in rows if x["loss"] == "precoding" and x["r"] == r]
        if not nmse_row or not prec_row:
            continue
        nmse_mean = float(np.mean([x["val_transform_nmse"] for x in nmse_row]))
        prec_mean = float(np.mean([x["val_transform_nmse"] for x in prec_row]))
        zf_nmse = float(np.mean([x["zf_loss_pct"] for x in nmse_row]))
        zf_prec = float(np.mean([x["zf_loss_pct"] for x in prec_row]))
        mrt_nmse = float(np.mean([x["mrt_loss_pct"] for x in nmse_row]))
        mrt_prec = float(np.mean([x["mrt_loss_pct"] for x in prec_row]))
        transform_penalty_pct = 100.0 * (prec_mean - nmse_mean) / (nmse_mean + 1e-12)
        se_delta_zf = zf_prec - zf_nmse
        se_delta_mrt = mrt_prec - mrt_nmse
        nmse_best_ep = float(np.mean([x["best_epoch"] for x in nmse_row]))
        prec_best_ep = float(np.mean([x["best_epoch"] for x in prec_row]))

        for loss, nmse_v, zf_v, mrt_v, best_ep in (
            ("nmse", nmse_mean, zf_nmse, mrt_nmse, nmse_best_ep),
            ("precoding", prec_mean, zf_prec, mrt_prec, prec_best_ep),
        ):
            sub = [x for x in rows if x["loss"] == loss and x["r"] == r]
            nmse_std = float(np.std([x["val_transform_nmse"] for x in sub]))
            zf_std = float(np.std([x["zf_loss_pct"] for x in sub]))
            mrt_std = float(np.std([x["mrt_loss_pct"] for x in sub]))
            ep_std = float(np.std([x["best_epoch"] for x in sub]))
            delta = "" if loss == "nmse" else f"{se_delta_zf:+.2f}"
            print(
                f"{loss:<12} {r:4d} {nmse_v:6.4f} ± {nmse_std:.4f}   "
                f"{zf_v:6.2f} ± {zf_std:4.2f}   "
                f"{mrt_v:6.2f} ± {mrt_std:4.2f}   "
                f"{best_ep:5.0f}±{ep_std:3.0f} {delta:>8}"
            )

        pca_ref = float(pca_val.get(r, float("nan")))
        has_penalty = transform_penalty_pct > 0.5
        se_flat_zf = abs(se_delta_zf) <= 0.2
        se_flat_mrt = abs(se_delta_mrt) <= 0.2
        if has_penalty and not se_flat_zf and not se_flat_mrt:
            outcome = "row1: transform penalty + SE separates (narrow positive)"
        elif has_penalty and se_flat_zf and se_flat_mrt:
            outcome = "row2: transform penalty + SE flat (structural null)"
        elif has_penalty and (not se_flat_zf or not se_flat_mrt):
            outcome = "row1b: transform penalty + partial SE separation (check r/MRT)"
        elif not has_penalty and se_flat_zf:
            outcome = "row3: no transform penalty + SE flat (calibrated inert null)"
        else:
            outcome = "row4: INCOHERENT — investigate bug"
        summary[r] = {
            "transform_penalty_pct": transform_penalty_pct,
            "se_delta_zf_pp": se_delta_zf,
            "se_delta_mrt_pp": se_delta_mrt,
            "best_epoch_nmse_mean": nmse_best_ep,
            "best_epoch_prec_mean": prec_best_ep,
            "outcome": outcome,
            "pca_val_nmse": pca_ref,
        }
        print(
            f"  r={r}: penalty {transform_penalty_pct:+.2f}%  "
            f"ΔZF {se_delta_zf:+.2f} pp  ΔMRT {se_delta_mrt:+.2f} pp  "
            f"best_ep nmse={nmse_best_ep:.0f} prec={prec_best_ep:.0f}  → {outcome}"
        )

    print("\nFour-way interpretation keyed on transform penalty (>0.5%) and |ΔZF|≤0.2 pp flat.")


if __name__ == "__main__":
    main()
