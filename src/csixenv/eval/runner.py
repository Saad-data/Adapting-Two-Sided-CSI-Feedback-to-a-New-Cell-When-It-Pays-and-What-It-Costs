"""Cross-environment evaluation: zero-shot and few-shot."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from csixenv import manifest
from csixenv.datasets import (
    FewShotDataset,
    UserGroupBatchSampler,
    precoding_collate,
)
from csixenv.eval.nmse import evaluate_antenna_nmse, load_fitted
from csixenv.fitted import DEFAULT_FIT_ID, resolve_fitted_dir, resolve_processed_env_dir
from csixenv.eval.spectral_efficiency import evaluate_se
from csixenv.models.autoencoder import CSIAutoencoder
from csixenv.models.losses import PrecodingLossConfig, nmse_loss, precoding_aware_loss

TRAIN_ENV = "e1_umi"

ENV_ALIASES = {
    "e1": "e1_umi",
    "e2": "e2_uma",
    "e3": "e3_rma",
    "e4": "e4_raymobtime",
    "e1_umi": "e1_umi",
    "e2_uma": "e2_uma",
    "e3_rma": "e3_rma",
    "e4_raymobtime": "e4_raymobtime",
    "e4_deepmimo": "e4_deepmimo",
}


@dataclass
class EvalConfig:
    nsc: int
    sigma2: float
    se_group_size: int
    se_group_seed: int
    few_shot_epochs: int
    few_shot_lr: float
    precoding_group_size: int
    precoding_loss: dict


def resolve_env(name: str) -> str:
    if name not in ENV_ALIASES:
        valid = ", ".join(sorted(ENV_ALIASES))
        raise ValueError(f"unknown environment '{name}' (valid: {valid})")
    return ENV_ALIASES[name]


def eval_subset(env_id: str) -> str:
    return "test"


def load_project_cfg(root: Path) -> dict:
    return yaml.safe_load((root / "configs/default.yaml").read_text())


def parse_eval_cfg(cfg: dict) -> EvalConfig:
    ev = cfg.get("eval", {})
    return EvalConfig(
        nsc=int(cfg["system"]["nsc"]),
        sigma2=float(ev.get("se_sigma2", cfg["system"]["noise_variance"])),
        se_group_size=int(ev.get("se_group_size", cfg["precoding_loss"]["group_size"])),
        se_group_seed=int(ev.get("se_group_seed", 42)),
        few_shot_epochs=int(ev.get("few_shot_epochs", 20)),
        few_shot_lr=float(ev.get("few_shot_lr", 1e-4)),
        precoding_group_size=int(cfg["precoding_loss"]["group_size"]),
        precoding_loss=cfg["precoding_loss"],
    )


def discover_checkpoints(root: Path, losses: tuple[str, ...] = ("nmse", "precoding")) -> list[Path]:
    ckpt_dir = root / "results/checkpoints"
    paths: list[Path] = []
    for loss in losses:
        paths.extend(sorted(ckpt_dir.glob(f"{loss}_r*_seed*.pt")))
    return sorted(set(paths))


def load_checkpoint(path: Path, device: str) -> tuple[CSIAutoencoder, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    mcfg = ckpt["model_config"]
    model = CSIAutoencoder(
        latent_dim=mcfg["latent_dim"],
        in_shape=tuple(mcfg["in_shape"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def verify_eval_preconditions(root: Path, eval_env: str) -> None:
    manifest.verify(root, TRAIN_ENV)
    manifest.verify(root, eval_env)
    if eval_env != TRAIN_ENV:
        train_m = manifest.load(root, TRAIN_ENV)
        eval_m = manifest.load(root, eval_env)
        manifest.assert_disjoint(train_m, eval_m)


def finetune_few_shot(
    model: CSIAutoencoder,
    root: Path,
    eval_env: str,
    ckpt: dict,
    k: int,
    seed: int,
    device: str,
    cfg: EvalConfig,
    project_cfg: dict,
) -> None:
    """Fine-tune on *k* adaptation users (disjoint from test) before scoring."""
    train_rms = float(ckpt.get("train_rms") or load_fitted(root, ckpt.get("fit_id", DEFAULT_FIT_ID))[1])
    loss_name = ckpt["loss"]
    fit_id = ckpt.get("fit_id", DEFAULT_FIT_ID)
    torch.manual_seed(seed)
    np.random.seed(seed)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.few_shot_lr)

    if loss_name == "nmse":
        ds = FewShotDataset(root, eval_env, k=k, seed=seed, fit_id=fit_id)
        norm = _NormalizedFewShot(ds, train_rms)
        loader = DataLoader(norm, batch_size=min(k, 32), shuffle=True)
        model.train()
        for _ in range(cfg.few_shot_epochs):
            for x, _ in loader:
                x = x.to(device)
                optimizer.zero_grad(set_to_none=True)
                x_hat, _ = model(x)
                loss = nmse_loss(x_hat, x)
                loss.backward()
                optimizer.step()
    else:
        adapt = FewShotDataset(root, eval_env, k=k, seed=seed, fit_id=fit_id)
        pc_ds = _PrecodingFewShot(root, eval_env, adapt.indices, train_rms, fit_id=fit_id)
        group = min(cfg.precoding_group_size, len(pc_ds))
        if group < 2:
            raise ValueError(f"few-shot k={k} too small for precoding fine-tune")
        loader = DataLoader(
            pc_ds,
            batch_sampler=UserGroupBatchSampler(len(pc_ds), group, seed=seed),
            collate_fn=precoding_collate,
        )
        fit_id = ckpt.get("fit_id", DEFAULT_FIT_ID)
        beam_indices = torch.from_numpy(
            np.load(resolve_fitted_dir(root, fit_id) / "beam_indices.npy")
        ).to(device)
        panel = tuple(project_cfg["system"]["panel"])
        loss_cfg = PrecodingLossConfig(
            sigma2=cfg.sigma2,
            precoder=cfg.precoding_loss["precoder"],
            alpha_nmse=float(cfg.precoding_loss["alpha_nmse"]),
            nsc=cfg.nsc,
            nt=int(project_cfg["system"]["nt"]),
            panel=panel,
            k_dct=int(project_cfg["transform"]["k_dct"]),
            subcarrier_subsample=int(cfg.precoding_loss["subcarrier_subsample"]),
            train_rms=train_rms,
        )
        model.train()
        for _ in range(cfg.few_shot_epochs):
            for x, h_true, user_scale, _ in loader:
                x = x.to(device)
                h_true = h_true.to(device)
                user_scale = user_scale.to(device)
                optimizer.zero_grad(set_to_none=True)
                x_hat, _ = model(x)
                loss, _ = precoding_aware_loss(
                    x_hat, x, h_true, beam_indices, user_scale, loss_cfg
                )
                loss.backward()
                optimizer.step()
    model.eval()


class _NormalizedFewShot(torch.utils.data.Dataset):
    def __init__(self, base: FewShotDataset, rms: float):
        self.base = base
        self.rms = rms

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, user = self.base[idx]
        return x / self.rms, user


class _PrecodingFewShot(torch.utils.data.Dataset):
    def __init__(
        self,
        root: Path,
        env_id: str,
        user_indices: list[int],
        train_rms: float,
        *,
        fit_id: str = DEFAULT_FIT_ID,
    ):
        self.root = root
        self.env_id = env_id
        self.indices = user_indices
        self.train_rms = train_rms
        proc = resolve_processed_env_dir(root, env_id, fit_id)
        self._x = np.load(proc / "x.npy", mmap_mode="r")
        self._H = np.load(root / "data/raw" / env_id / "H.npy", mmap_mode="r")
        self._user_scale = np.load(proc / "user_scale.npy", mmap_mode="r")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        user = self.indices[idx]
        x = torch.from_numpy(np.array(self._x[user], dtype=np.float32, copy=True))
        h = torch.from_numpy(np.array(self._H[user], dtype=np.complex64, copy=True))
        return x / self.train_rms, h, float(self._user_scale[user]), user


def score_checkpoint(
    model: CSIAutoencoder,
    root: Path,
    eval_env: str,
    device: str,
    cfg: EvalConfig,
    *,
    fit_id: str = DEFAULT_FIT_ID,
) -> dict[str, Any]:
    subset = eval_subset(eval_env)
    nmse = evaluate_antenna_nmse(
        root, eval_env, subset, model, cfg.nsc, device, fit_id=fit_id
    )
    se = evaluate_se(
        root,
        eval_env,
        subset,
        model,
        cfg.nsc,
        cfg.sigma2,
        precoders=("zf", "mrt"),
        device=device,
        group_size=cfg.se_group_size,
        group_seed=cfg.se_group_seed,
        fit_id=fit_id,
    )
    return {
        "nmse_mean": nmse["nmse_mean"],
        "nmse_std": nmse["nmse_std"],
        "num_users": nmse["num_users"],
        "zf_se_rec": se["zf"]["rec_se_mean"],
        "zf_se_loss_pct": se["zf"]["se_loss_pct"],
        "mrt_se_rec": se["mrt"]["rec_se_mean"],
        "mrt_se_loss_pct": se["mrt"]["se_loss_pct"],
    }


def aggregate_seed_metrics(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    vals = [r[key] for r in rows]
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}


def to_latex_table(summary: dict[str, Any]) -> str:
    """Compact LaTeX table for paper drafts."""
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Loss & Env/mode & NMSE $\downarrow$ & ZF SE & ZF loss (\%) & MRT loss (\%) \\",
        r"\midrule",
    ]
    for loss_name, env_modes in summary.get("by_loss_env", {}).items():
        for env_mode, stats in env_modes.items():
            nm = stats["nmse_mean"]
            lines.append(
                f"{loss_name} & {env_mode} & {nm['mean']:.4f}$\\pm${nm['std']:.4f} & "
                f"{stats['zf_se_rec']['mean']:.3f} & {stats['zf_se_loss_pct']['mean']:.2f} & "
                f"{stats['mrt_se_loss_pct']['mean']:.2f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def run_evaluation(
    root: Path,
    env_names: list[str],
    mode: str,
    *,
    shots: list[int] | None = None,
    checkpoint_paths: list[Path] | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    root = root.resolve()
    project_cfg = load_project_cfg(root)
    cfg = parse_eval_cfg(project_cfg)
    env_ids = [resolve_env(e) for e in env_names]
    ckpts = checkpoint_paths or discover_checkpoints(root)
    if not ckpts:
        raise FileNotFoundError("no checkpoints found under results/checkpoints/")

    manifest.verify(root, TRAIN_ENV)
    train_manifest = manifest.load(root, TRAIN_ENV)

    run: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "environments": env_ids,
        "train_manifest_sha256": train_manifest.get("created_at"),
        "manifest_file_sha256": None,
        "shots": shots or [],
        "checkpoints": [],
        "by_loss_env": {},
    }
    manifest_path = root / "data/manifests" / f"{TRAIN_ENV}_manifest.json"
    if manifest_path.exists():
        run["manifest_file_sha256"] = manifest.sha256_file(manifest_path)

    for ckpt_path in ckpts:
        model, ckpt = load_checkpoint(ckpt_path, device)
        ckpt_seed = int(ckpt["seed"])
        loss_name = ckpt["loss"]
        entry = {
            "checkpoint": ckpt_path.name,
            "loss": loss_name,
            "seed": ckpt_seed,
            "checkpoint_manifest_sha256": ckpt.get("manifest_sha256"),
            "environments": {},
        }

        fit_id = ckpt.get("fit_id", DEFAULT_FIT_ID)

        for eval_env in env_ids:
            verify_eval_preconditions(root, eval_env)
            if mode == "few-shot":
                if not shots:
                    raise ValueError("few-shot mode requires --shots")
                for k in shots:
                    model_k = CSIAutoencoder(
                        latent_dim=ckpt["model_config"]["latent_dim"],
                        in_shape=tuple(ckpt["model_config"]["in_shape"]),
                    )
                    model_k.load_state_dict(ckpt["model_state_dict"])
                    model_k.to(device)
                    finetune_few_shot(
                        model_k, root, eval_env, ckpt, k, ckpt_seed, device, cfg, project_cfg
                    )
                    metrics = score_checkpoint(
                        model_k, root, eval_env, device, cfg, fit_id=fit_id
                    )
                    entry["environments"].setdefault(eval_env, {})[f"few_shot_{k}"] = metrics
            else:
                metrics = score_checkpoint(
                    model, root, eval_env, device, cfg, fit_id=fit_id
                )
                entry["environments"][eval_env] = {"zero_shot": metrics}

        run["checkpoints"].append(entry)

    # Aggregate across seeds per loss/env/(mode)
    buckets: dict[str, dict[str, list[dict]]] = {}
    for entry in run["checkpoints"]:
        loss = entry["loss"]
        for env_id, modes in entry["environments"].items():
            for mode_key, metrics in modes.items():
                buckets.setdefault(loss, {}).setdefault(f"{env_id}:{mode_key}", []).append(metrics)

    for loss_name, env_modes in buckets.items():
        run["by_loss_env"].setdefault(loss_name, {})
        for key, rows in env_modes.items():
            env_id, mode_key = key.split(":", 1)
            run["by_loss_env"][loss_name].setdefault(f"{env_id}/{mode_key}", {})
            agg = run["by_loss_env"][loss_name][f"{env_id}/{mode_key}"]
            for metric in (
                "nmse_mean",
                "zf_se_rec",
                "zf_se_loss_pct",
                "mrt_se_rec",
                "mrt_se_loss_pct",
            ):
                agg[metric] = aggregate_seed_metrics(rows, metric)

    run["latex_table"] = to_latex_table(run)
    return run
