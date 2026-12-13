"""Train the autoencoder on E1.

Usage:
  python scripts/train.py --loss nmse --seeds 42 43 44 45 46
  python scripts/train.py --loss nmse --sweep-r 32 64 128 256 --seeds 42
  python scripts/train.py --loss precoding --sweep-r 32 64 128 256 --seeds 42 43 44 45 46
  python scripts/train.py --loss precoding --sweep-r 32 128 --seeds 42 43 44 45 46 --aligned

Refuses to start if manifest verification fails. Each checkpoint embeds the
SHA-256 of the E1 manifest and the rank-r PCA artifact used for warm-start.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv import manifest  # noqa: E402
from csixenv.baselines.pca import (  # noqa: E402
    load_normalized,
    load_pca,
    pca_artifact_path,
    pca_nmse,
    pca_sha256,
    reconstruct_pca,
    train_rms,
)
from csixenv.datasets import (  # noqa: E402
    CSIDataset,
    PrecodingDataset,
    UserGroupBatchSampler,
    precoding_collate,
)
from csixenv.fitted import DEFAULT_FIT_ID, fitted_file_sha256, resolve_fitted_dir  # noqa: E402
from csixenv.models.autoencoder import CSIAutoencoder  # noqa: E402
from csixenv.models.losses import PrecodingLossConfig, nmse_loss, precoding_aware_loss  # noqa: E402

TRAIN_ENV = DEFAULT_FIT_ID
# Documented sanity bounds ≈ closed-form centered-PCA val NMSE at freeze time
# (r=128: pca_val≈0.46919 → 0.469; r=32: 0.737). These are NOT acceptance
# gates: failing them never discards a run unless --enforce-sanity is set.
# See docs/gate_policy.md.
SANITY_THRESHOLDS = {32: 0.737, 128: 0.469}
# Backward-compatible alias
GATE_THRESHOLDS = SANITY_THRESHOLDS


def load_cfg(root: Path) -> dict:
    return yaml.safe_load((root / "configs/default.yaml").read_text())


def manifest_sha256(root: Path, train_env: str) -> str:
    path = root / "data/manifests" / f"{train_env}_manifest.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_beam_indices(root: Path, device: str, fit_id: str) -> torch.Tensor:
    path = resolve_fitted_dir(root, fit_id) / "beam_indices.npy"
    return torch.from_numpy(np.load(path)).to(device)


def load_pca_artifact(root: Path, r: int, fit_id: str) -> dict:
    path = pca_artifact_path(root, r, fit_id=fit_id)
    if not path.exists():
        raise SystemExit(
            f"PCA artifact missing: {path}\n"
            f"Run: python scripts/preprocess.py --fit-env {fit_id} --envs {fit_id}"
        )
    return load_pca(path)


def set_warmup_lr(optimizer, epoch: int, warmup_epochs: int, base_lr: float) -> None:
    scale = min(1.0, epoch / max(warmup_epochs, 1))
    for group in optimizer.param_groups:
        group["lr"] = base_lr * scale


class NormalizedDataset(torch.utils.data.Dataset):
    def __init__(self, base: CSIDataset, rms: float):
        self.base = base
        self.rms = rms

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, user = self.base[idx]
        return x / self.rms, user


def eval_transform_nmse(model, loader, device: str) -> float:
    """Exact mean of per-user transform NMSE (unreduced accumulation)."""
    model.eval()
    chunks = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            x_hat, _ = model(x)
            chunks.append(nmse_loss(x_hat, x, reduction="none").detach().cpu().numpy())
    per_user = np.concatenate(chunks, axis=0)
    return float(np.mean(per_user))


def run_nmse_epoch(model, loader, optimizer, device, train: bool) -> float:
    if train:
        model.train()
    else:
        model.eval()

    losses = []
    for x, _ in loader:
        x = x.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        x_hat, _ = model(x)
        loss = nmse_loss(x_hat, x)
        if train:
            loss.backward()
            optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def run_precoding_epoch(
    model,
    loader,
    optimizer,
    device,
    beam_indices: torch.Tensor,
    loss_cfg: PrecodingLossConfig,
    train: bool,
    sc_indices: torch.Tensor | None = None,
) -> dict[str, float]:
    if train:
        model.train()
    else:
        model.eval()

    totals = {"loss": 0.0, "nmse": 0.0, "se": 0.0}
    n = 0
    for x, h_true, user_scale, _ in loader:
        x = x.to(device)
        h_true = h_true.to(device)
        user_scale = user_scale.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        x_hat, _ = model(x)
        loss, metrics = precoding_aware_loss(
            x_hat, x, h_true, beam_indices, user_scale, loss_cfg, sc_indices=sc_indices
        )
        if train:
            loss.backward()
            optimizer.step()
        totals["loss"] += float(metrics["loss"].cpu())
        totals["nmse"] += float(metrics["nmse"].cpu())
        totals["se"] += float(metrics["se"].cpu())
        n += 1
    return {k: v / max(n, 1) for k, v in totals.items()}


def train_one_seed(
    root: Path,
    cfg: dict,
    seed: int,
    device: str,
    loss_name: str,
    latent_dim: int | None = None,
    aligned: bool = False,
    early_stop_metric: str = "loss",
    fit_id: str = DEFAULT_FIT_ID,
    linear_only: bool = False,
    optimizer_name: str = "adam",
    lr: float | None = None,
    sgd_momentum: float = 0.9,
    ckpt_tag: str = "",
    enforce_gate: bool = False,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_env = fit_id
    manifest.verify(root, train_env)
    rms = train_rms(root, fit_id)

    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    sys_cfg = cfg["system"]
    xform = cfg["transform"]
    pc_cfg = cfg["precoding_loss"]
    in_shape = (2, xform["nb"], xform["k_dct"])
    panel = tuple(sys_cfg["panel"])
    r = int(latent_dim if latent_dim is not None else model_cfg["latent_dim"])
    base_lr = float(lr if lr is not None else train_cfg["lr"])
    warmup_epochs = int(train_cfg.get("warmup_epochs", 5))
    conv_wd = float(train_cfg["weight_decay"])
    optimizer_name = str(optimizer_name).lower()
    if optimizer_name not in ("adam", "sgd"):
        raise SystemExit(f"unknown optimizer {optimizer_name!r}")

    pca_model = load_pca_artifact(root, r, fit_id)
    pca_digest = pca_sha256(root, r, fit_id=fit_id)
    val_x = load_normalized(root, train_env, "val", rms=rms, fit_id=fit_id)
    pca_val = pca_nmse(val_x, reconstruct_pca(val_x, pca_model))
    print(f"  PCA@r={r} val NMSE (gate): {pca_val:.4f}  artifact={pca_digest[:12]}...")

    model = CSIAutoencoder(latent_dim=r, in_shape=in_shape).to(device)
    model.init_from_pca(pca_model["mu"], pca_model["components"])
    if linear_only:
        for p in model.conv_parameters:
            p.requires_grad = False

    if loss_name == "nmse":
        train_ds = NormalizedDataset(
            CSIDataset(root, train_env, "train", fit_id=fit_id), rms
        )
        val_ds = NormalizedDataset(
            CSIDataset(root, train_env, "val", fit_id=fit_id), rms
        )
        train_loader = DataLoader(
            train_ds, batch_size=train_cfg["batch_size"], shuffle=True, drop_last=False
        )
        val_loader = DataLoader(
            val_ds, batch_size=train_cfg["batch_size"], shuffle=False
        )
    else:
        group_size = int(pc_cfg["group_size"])
        train_ds = PrecodingDataset(root, train_env, "train", rms, fit_id=fit_id)
        val_ds = PrecodingDataset(root, train_env, "val", rms, fit_id=fit_id)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=UserGroupBatchSampler(len(train_ds), group_size, seed=seed),
            collate_fn=precoding_collate,
        )
        val_loader = DataLoader(
            val_ds,
            batch_sampler=UserGroupBatchSampler(len(val_ds), group_size, seed=seed + 1),
            collate_fn=precoding_collate,
        )

    t0_val = eval_transform_nmse(model, val_loader, device)
    print(f"  t=0 val NMSE (post PCA-init): {t0_val:.4f}")

    param_groups = [{"params": model.linear_parameters, "weight_decay": 0.0}]
    if not linear_only:
        param_groups.append({"params": model.conv_parameters, "weight_decay": conv_wd})
    opt_lr0 = 0.0 if warmup_epochs > 0 else base_lr
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(param_groups, lr=opt_lr0)
    else:
        optimizer = torch.optim.SGD(
            param_groups, lr=opt_lr0, momentum=float(sgd_momentum)
        )
    print(
        f"  optimizer={optimizer_name} lr={base_lr} linear_only={linear_only} "
        f"momentum={sgd_momentum if optimizer_name == 'sgd' else 'n/a'}",
        flush=True,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=train_cfg["scheduler_patience"],
    )

    beam_indices = load_beam_indices(root, device, fit_id)
    ev_cfg = cfg.get("eval", {})
    if aligned:
        if loss_name == "precoding":
            train_sigma2 = float(ev_cfg.get("se_sigma2", sys_cfg["noise_variance"]))
            subcarrier_subsample = int(sys_cfg["nsc"])
            sc_indices = torch.arange(int(sys_cfg["nsc"]), device=device)
        else:
            train_sigma2 = float(sys_cfg["noise_variance"])
            subcarrier_subsample = int(pc_cfg["subcarrier_subsample"])
            sc_indices = None
    else:
        train_sigma2 = float(sys_cfg["noise_variance"])
        subcarrier_subsample = int(pc_cfg["subcarrier_subsample"])
        sc_indices = None

    loss_cfg = PrecodingLossConfig(
        sigma2=train_sigma2,
        precoder=pc_cfg["precoder"],
        alpha_nmse=float(pc_cfg["alpha_nmse"]),
        nsc=int(sys_cfg["nsc"]),
        nt=int(sys_cfg["nt"]),
        panel=panel,
        k_dct=int(xform["k_dct"]),
        subcarrier_subsample=subcarrier_subsample,
        train_rms=rms,
    )
    if aligned and loss_name == "precoding":
        print(
            f"  aligned precoding: sigma2={train_sigma2}  "
            f"subcarriers=all {subcarrier_subsample} (fixed)  "
            f"alpha={pc_cfg['alpha_nmse']}  G={pc_cfg['group_size']}  precoder={pc_cfg['precoder']}  "
            f"early_stop={early_stop_metric}"
        )

    stop_on_nmse = loss_name == "precoding" and early_stop_metric == "nmse"

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    final_epoch = 0

    for epoch in range(1, train_cfg["max_epochs"] + 1):
        final_epoch = epoch
        set_warmup_lr(optimizer, epoch, warmup_epochs, base_lr)

        if loss_name == "nmse":
            tr = run_nmse_epoch(model, train_loader, optimizer, device, train=True)
            va = run_nmse_epoch(model, val_loader, optimizer, device, train=False)
            history.append({"epoch": epoch, "train": tr, "val": va})
            val_metric = va
            tr_print = f"train NMSE {tr:.6f}  val NMSE {va:.6f}"
        else:
            tr_m = run_precoding_epoch(
                model, train_loader, optimizer, device, beam_indices, loss_cfg, True, sc_indices
            )
            va_m = run_precoding_epoch(
                model, val_loader, optimizer, device, beam_indices, loss_cfg, False, sc_indices
            )
            history.append(
                {
                    "epoch": epoch,
                    **{f"train_{k}": v for k, v in tr_m.items()},
                    **{f"val_{k}": v for k, v in va_m.items()},
                }
            )
            val_metric = va_m["nmse"] if stop_on_nmse else va_m["loss"]
            tr_print = (
                f"train loss {tr_m['loss']:.4f} (nmse {tr_m['nmse']:.4f}, se {tr_m['se']:.4f})  "
                f"val loss {va_m['loss']:.4f} (nmse {va_m['nmse']:.4f})"
            )

        if epoch >= warmup_epochs:
            scheduler.step(val_metric)

        if epoch == 1:
            x_probe = next(iter(val_loader))[0].to(device)
            print(f"  encoder feature std (epoch 1): {model.encoder_feature_std(x_probe):.4f}")
        print(f"  epoch {epoch}: {tr_print}")

        if val_metric < best_val - 1e-8:
            best_val = val_metric
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= train_cfg["early_stop_patience"]:
                print(f"  early stop at epoch {epoch} (best val {best_val:.6f})")
                break

    out_dir = root / "results/checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    if aligned and stop_on_nmse:
        tag = "_aligned_nmsestop"
    elif aligned:
        tag = "_aligned"
    else:
        tag = ""
    env_tag = "" if fit_id == DEFAULT_FIT_ID else f"_{fit_id}"
    linear_tag = "_linear" if linear_only else ""
    opt_tag = "" if optimizer_name == "adam" else f"_{optimizer_name}"
    extra_tag = f"_{ckpt_tag}" if ckpt_tag else ""
    ckpt_path = out_dir / (
        f"{loss_name}{tag}{env_tag}{linear_tag}{opt_tag}{extra_tag}_r{r}_seed{seed}.pt"
    )
    if fit_id == DEFAULT_FIT_ID:
        sanity_threshold = SANITY_THRESHOLDS.get(r, pca_val)
    else:
        sanity_threshold = pca_val * 1.001
    if loss_name == "nmse":
        sanity_ok = best_val <= sanity_threshold + 1e-4
        print(
            f"  sanity val<={sanity_threshold:.3f}: "
            f"{'PASS' if sanity_ok else 'WARN'} "
            f"({best_val:.4f} vs PCA {pca_val:.4f}; "
            f"never discards unless --enforce-sanity)"
        )
        if enforce_gate and not sanity_ok:
            raise SystemExit(f"sanity check failed for r={r} seed={seed}")
    else:
        metric_label = "val NMSE" if stop_on_nmse else "val loss"
        print(f"  best {metric_label} {best_val:.4f} (PCA ref NMSE {pca_val:.4f})")
        sanity_ok = True
        sanity_threshold = float("nan")
    payload = {
        "loss": loss_name,
        "seed": seed,
        "latent_dim": r,
        "fit_id": fit_id,
        "linear_only": linear_only,
        "optimizer": optimizer_name,
        "lr": base_lr,
        "sgd_momentum": float(sgd_momentum) if optimizer_name == "sgd" else None,
        "ckpt_tag": ckpt_tag or None,
        "train_env": train_env,
        "prep_env": fit_id,
        "weights": f"theta_{train_env}|P_{fit_id}",
        "manifest_sha256": manifest_sha256(root, train_env),
        "fitted_files_sha256": fitted_file_sha256(root, fit_id, r),
        "pca_artifact_sha256": pca_digest,
        "pca_artifact_path": str(pca_artifact_path(root, r, fit_id=fit_id).relative_to(root)),
        "best_val_metric": best_val,
        "sanity_threshold": float(sanity_threshold) if loss_name == "nmse" else None,
        "sanity_ok": bool(sanity_ok) if loss_name == "nmse" else None,
        "early_stop_metric": early_stop_metric if loss_name == "precoding" else "nmse",
        "best_epoch": best_epoch,
        "final_epoch": final_epoch,
        "pca_val_nmse": pca_val,
        "t0_val_nmse": t0_val,
        "model_state_dict": best_state,
        "model_config": {
            "latent_dim": r,
            "in_shape": in_shape,
            "architecture": "csinet_linear_pca_init",
        },
        "train_rms": rms,
        "precoding_loss": pc_cfg if loss_name == "precoding" else None,
        "aligned_training": (
            {
                "sigma2": train_sigma2,
                "subcarrier_subsample": subcarrier_subsample,
                "fixed_full_band": bool(aligned and loss_name == "precoding"),
                "alpha_nmse": float(pc_cfg["alpha_nmse"]),
                "precoder": pc_cfg["precoder"],
                "group_size": int(pc_cfg["group_size"]),
                "early_stop_metric": early_stop_metric if loss_name == "precoding" else "nmse",
            }
            if aligned
            else None
        ),
        "history": history,
    }
    torch.save(payload, ckpt_path)
    print(f"  saved {ckpt_path} (best val {best_val:.6f} @ epoch {best_epoch}, stopped {final_epoch})")
    return ckpt_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", default="nmse", choices=["nmse", "precoding"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--latent-dim", type=int, default=None, help="override model.latent_dim")
    ap.add_argument(
        "--sweep-r",
        nargs="+",
        type=int,
        default=None,
        help="train each rank (default: single --latent-dim or config latent_dim)",
    )
    ap.add_argument(
        "--aligned",
        action="store_true",
        help="eval-matched precoding: sigma2=eval.se_sigma2, fixed all subcarriers; "
        "checkpoint suffix _aligned; retrain NMSE with same tag for matched comparison",
    )
    ap.add_argument(
        "--early-stop-metric",
        default="loss",
        choices=["loss", "nmse"],
        help="precoding only: checkpoint/early-stop on val blended loss (loss) or val NMSE (nmse)",
    )
    ap.add_argument(
        "--fit-env",
        default=None,
        help="fit namespace / training environment (default: transform.fit_env)",
    )
    ap.add_argument(
        "--linear-only",
        action="store_true",
        help="freeze conv (PCA-init linear AE control); conv stays at zero init",
    )
    ap.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--lr", type=float, default=None, help="override train.lr")
    ap.add_argument("--sgd-momentum", type=float, default=0.9)
    ap.add_argument("--ckpt-tag", default="", help="extra checkpoint filename tag")
    ap.add_argument(
        "--no-gate",
        action="store_true",
        help="deprecated no-op: sanity checks never discard runs by default",
    )
    ap.add_argument(
        "--enforce-sanity",
        action="store_true",
        help="exit non-zero if val NMSE exceeds documented sanity bound (opt-in)",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    cfg = load_cfg(root)
    fit_id = args.fit_env or cfg["transform"]["fit_env"]

    if args.sweep_r:
        r_values = args.sweep_r
    elif args.latent_dim is not None:
        r_values = [args.latent_dim]
    else:
        r_values = [cfg["model"]["latent_dim"]]

    print(
        f"loss={args.loss}  fit_env={fit_id}  aligned={args.aligned}  "
        f"linear_only={args.linear_only}  "
        f"early_stop={args.early_stop_metric}  device={args.device}  "
        f"manifest={manifest_sha256(root, fit_id)[:12]}..."
    )
    for r in r_values:
        print(f"latent_dim={r}")
        for seed in args.seeds:
            print(f"seed {seed}")
            train_one_seed(
                root,
                cfg,
                seed,
                args.device,
                args.loss,
                latent_dim=r,
                aligned=args.aligned,
                early_stop_metric=args.early_stop_metric,
                fit_id=fit_id,
                linear_only=args.linear_only,
                optimizer_name=args.optimizer,
                lr=args.lr,
                sgd_momentum=args.sgd_momentum,
                ckpt_tag=args.ckpt_tag,
                enforce_gate=bool(args.enforce_sanity),
            )


if __name__ == "__main__":
    main()
