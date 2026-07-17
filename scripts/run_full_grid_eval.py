"""One-pass full-grid eval with auditable checkpoint provenance.

- E1–E3: transform NMSE + grouped SE-loss-% (ZF/MRT, G=8, sigma2=0.015, seed 42)
- E4: transform NMSE + antenna NMSE only (no SE)
- E4 four-cell (r=128, PCA + AE nmse/precoding) embedded from live eval + PCA baseline
- r=32/128: aligned / nmsestop checkpoints; r=64/256: legacy sweep checkpoints
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.git_guard import DirtyTreeError, assert_clean_git  # noqa: E402

from csixenv.baselines.pca import load_normalized, load_pca, pca_artifact_path, pca_nmse, reconstruct_pca, train_rms as pca_train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.nmse import evaluate_antenna_nmse  # noqa: E402
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.eval.spectral_efficiency import evaluate_se_grouped  # noqa: E402
from csixenv.fitted import DEFAULT_FIT_ID, resolve_fitted_dir  # noqa: E402
from csixenv.models.losses import nmse_loss  # noqa: E402

E1_E3 = ("e1_umi", "e2_uma", "e3_rma")
E4 = "e4_raymobtime"
ZERO_SHOT_FIT = DEFAULT_FIT_ID
RS = (32, 64, 128, 256)


class _NormalizedSet(torch.utils.data.Dataset):
    def __init__(self, base: CSIDataset, rms: float):
        self.base = base
        self.rms = rms

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, user = self.base[idx]
        return x / self.rms, user


def train_rms(root: Path) -> float:
    return pca_train_rms(root, ZERO_SHOT_FIT)


def eval_transform_nmse(model, loader, device: str) -> float:
    """Exact mean of per-user transform NMSE (unreduced accumulation)."""
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            x_hat, _ = model(x)
            chunks.append(nmse_loss(x_hat, x, reduction="none").detach().cpu().numpy())
    per_user = np.concatenate(chunks, axis=0)
    return float(np.mean(per_user))


def parse_ckpt(path: Path) -> tuple[str, int, int, str]:
    """Return (loss, r, seed, provenance)."""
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


def discover_full_grid(root: Path) -> list[Path]:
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
    missing = []
    for loss, r, prov in (
        ("nmse", 32, "aligned"),
        ("nmse", 128, "aligned"),
        ("nmse", 64, "sweep"),
        ("nmse", 256, "sweep"),
        ("precoding", 32, "aligned_nmsestop"),
        ("precoding", 128, "aligned"),
        ("precoding", 64, "aligned"),
        ("precoding", 256, "aligned"),
    ):
        glob = {
            ("nmse", 32): "nmse_aligned_r32_seed*.pt",
            ("nmse", 128): "nmse_aligned_r128_seed*.pt",
            ("nmse", 64): "nmse_r64_seed*.pt",
            ("nmse", 256): "nmse_r256_seed*.pt",
            ("precoding", 32): "precoding_aligned_nmsestop_r32_seed*.pt",
            ("precoding", 128): "precoding_aligned_r128_seed*.pt",
            ("precoding", 64): "precoding_aligned_r64_seed*.pt",
            ("precoding", 256): "precoding_aligned_r256_seed*.pt",
        }[(loss, r)]
        if len(list(ckpt_dir.glob(glob))) < 5:
            missing.append(glob)
    if missing:
        raise FileNotFoundError(f"missing checkpoint groups: {missing}")
    return paths


def aggregate(rows: list[dict], key: str) -> dict:
    vals = [r[key] for r in rows]
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}


def pca_transform_nmse(root: Path, env_id: str, subset: str, r: int, rms: float) -> float:
    x = load_normalized(root, env_id, subset, rms=rms, fit_id=ZERO_SHOT_FIT)
    model = load_pca(pca_artifact_path(root, r, fit_id=ZERO_SHOT_FIT))
    return pca_nmse(x, reconstruct_pca(x, model))


def pca_antenna_nmse(root: Path, env_id: str, subset: str, r: int) -> float:
    from csixenv.transforms import antenna_nmse, inverse

    ds = CSIDataset(root, env_id, subset, fit_id=ZERO_SHOT_FIT)
    x_raw, user_scale, idx = ds.numpy()
    u, two, nb, k = x_raw.shape
    x_flat = load_normalized(root, env_id, subset, fit_id=ZERO_SHOT_FIT)
    model = load_pca(pca_artifact_path(root, r, fit_id=ZERO_SHOT_FIT))
    rec = reconstruct_pca(x_flat, model).reshape(u, two, nb, k)
    beam_indices = np.load(resolve_fitted_dir(root, ZERO_SHOT_FIT) / "beam_indices.npy")
    nsc = int(yaml.safe_load((root / "configs/default.yaml").read_text())["system"]["nsc"])
    H_hat = inverse(rec * train_rms(root), beam_indices, nsc=nsc, scale=user_scale)
    H_raw = np.load(root / "data/raw" / env_id / "H.npy", mmap_mode="r")
    H_true = np.array(H_raw[idx])
    return float(np.mean(antenna_nmse(H_true, H_hat)))


def main() -> None:
    try:
        assert_clean_git(Path(__file__).resolve().parents[1])
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from exc
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    ev = cfg["eval"]
    nsc = int(cfg["system"]["nsc"])
    sigma2 = float(ev["se_sigma2"])
    G = int(ev["se_group_size"])
    group_seed = int(ev["se_group_seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rms = train_rms(root)

    ckpts = discover_full_grid(root)
    rows: list[dict] = []

    for i, ckpt_path in enumerate(ckpts, 1):
        loss, r, seed, prov = parse_ckpt(ckpt_path)
        model, meta = load_checkpoint(ckpt_path, device)
        print(f"[{i}/{len(ckpts)}] {ckpt_path.name}", flush=True)

        for env in E1_E3:
            ds = _NormalizedSet(CSIDataset(root, env, "test", fit_id=ZERO_SHOT_FIT), rms)
            loader = DataLoader(ds, batch_size=64, shuffle=False)
            t_nmse = eval_transform_nmse(model, loader, device)
            se = evaluate_se_grouped(
                root,
                env,
                "test",
                model,
                nsc,
                sigma2,
                G,
                group_seed,
                device=device,
                fit_id=ZERO_SHOT_FIT,
            )
            rows.append(
                {
                    "checkpoint": ckpt_path.name,
                    "loss": loss,
                    "r": r,
                    "seed": seed,
                    "provenance": prov,
                    "env": env,
                    "subset": "test",
                    "transform_nmse": t_nmse,
                    "antenna_nmse": None,
                    "zf_loss_pct": se["zf"]["se_loss_pct_mean"],
                    "mrt_loss_pct": se["mrt"]["se_loss_pct_mean"],
                    "best_epoch": int(meta.get("best_epoch", 0)),
                }
            )

        ds4 = _NormalizedSet(CSIDataset(root, E4, "test", fit_id=ZERO_SHOT_FIT), rms)
        loader4 = DataLoader(ds4, batch_size=64, shuffle=False)
        t_nmse_e4 = eval_transform_nmse(model, loader4, device)
        ant_e4 = evaluate_antenna_nmse(
            root, E4, "test", model, nsc, device, fit_id=ZERO_SHOT_FIT
        )
        rows.append(
            {
                "checkpoint": ckpt_path.name,
                "loss": loss,
                "r": r,
                "seed": seed,
                "provenance": prov,
                "env": E4,
                "subset": "test",
                "transform_nmse": t_nmse_e4,
                "antenna_nmse": ant_e4["nmse_mean"],
                "zf_loss_pct": None,
                "mrt_loss_pct": None,
                "best_epoch": int(meta.get("best_epoch", 0)),
            }
        )

    # E4 four-cell at r=128 (PCA + mean over seeds for AE)
    e4_cell: dict[str, dict] = {
        "pca": {
            "method": "pca",
            "r": 128,
            "provenance": "pca_baseline",
            "transform_nmse": pca_transform_nmse(root, E4, "test", 128, rms),
            "antenna_nmse": pca_antenna_nmse(root, E4, "test", 128),
        }
    }
    for loss in ("nmse", "precoding"):
        sub = [x for x in rows if x["env"] == E4 and x["r"] == 128 and x["loss"] == loss]
        prov = sub[0]["provenance"] if sub else "?"
        e4_cell[loss] = {
            "method": f"ae_{loss}",
            "r": 128,
            "provenance": prov,
            "transform_nmse": aggregate(sub, "transform_nmse"),
            "antenna_nmse": aggregate(sub, "antenna_nmse"),
        }

    out_dir = root / "results/logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "experiment": "full_grid_eval",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sigma2": sigma2,
        "se_group_size": G,
        "se_group_seed": group_seed,
        "subset": "test",
        "checkpoint_count": len(ckpts),
        "e4_four_cell_r128": e4_cell,
        "rows": rows,
    }
    out_path = out_dir / f"full_grid_eval_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out_path}")

    # --- printed tables ---
    def env_short(e: str) -> str:
        return {"e1_umi": "E1", "e2_uma": "E2", "e3_rma": "E3", E4: "E4"}[e]

    print("\n=== Transform NMSE (test, mean ± std over seeds) ===")
    hdr = f"{'loss':<10} {'r':>4} {'prov':<16} {'env':<4} {'transform NMSE':>18}"
    print(hdr)
    print("-" * len(hdr))
    for loss in ("nmse", "precoding"):
        for r in RS:
            for env in (*E1_E3, E4):
                sub = [
                    x
                    for x in rows
                    if x["loss"] == loss and x["r"] == r and x["env"] == env
                ]
                if not sub:
                    continue
                prov = sub[0]["provenance"]
                m = aggregate(sub, "transform_nmse")
                print(
                    f"{loss:<10} {r:4d} {prov:<16} {env_short(env):<4} "
                    f"{m['mean']:6.4f} ± {m['std']:.4f}"
                )

    print("\n=== Grouped SE-loss-% (E1–E3 test, ZF / MRT) ===")
    hdr2 = f"{'loss':<10} {'r':>4} {'prov':<16} {'env':<4} {'ZF%':>14} {'MRT%':>14}"
    print(hdr2)
    print("-" * len(hdr2))
    for loss in ("nmse", "precoding"):
        for r in RS:
            for env in E1_E3:
                sub = [
                    x
                    for x in rows
                    if x["loss"] == loss and x["r"] == r and x["env"] == env
                ]
                if not sub:
                    continue
                prov = sub[0]["provenance"]
                zf = aggregate(sub, "zf_loss_pct")
                mrt = aggregate(sub, "mrt_loss_pct")
                print(
                    f"{loss:<10} {r:4d} {prov:<16} {env_short(env):<4} "
                    f"{zf['mean']:6.2f} ± {zf['std']:.2f}   "
                    f"{mrt['mean']:6.2f} ± {mrt['std']:.2f}"
                )

    print("\n=== E4 four-cell transfer (r=128, test) ===")
    print(f"{'method':<14} {'provenance':<16} {'transform':>12} {'antenna':>12}")
    for key, cell in e4_cell.items():
        if key == "pca":
            print(
                f"{'PCA':<14} {cell['provenance']:<16} "
                f"{cell['transform_nmse']:12.4f} {cell['antenna_nmse']:12.4f}"
            )
        else:
            t = cell["transform_nmse"]
            a = cell["antenna_nmse"]
            print(
                f"{key+' AE':<14} {cell['provenance']:<16} "
                f"{t['mean']:12.4f} {a['mean']:12.4f}"
            )


if __name__ == "__main__":
    main()
