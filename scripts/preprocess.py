"""Apply the beam-DCT transform to every generated environment.

Usage:
    python scripts/preprocess.py --all
    python scripts/preprocess.py --envs e1_umi e4_raymobtime
    python scripts/preprocess.py --fit-env e1_umi --envs e1_umi --refit-fitted

Leakage-critical ordering, enforced here:
  1. The fit-env train/val/test user split is drawn first (seed from env config)
     and saved under data/processed/_fitted/<fit_id>/split.json.
  2. Beam selection, dataset normalization scale, and PCA bases are fit on the
     fit-env TRAIN USERS ONLY into data/processed/_fitted/<fit_id>/.
  3. Transformed x.npy for each --envs target uses the selected fit namespace.

Outputs per environment (data/processed/<env_id>/):
    x.npy           float32 [U, 2, Nb, K]
    user_scale.npy  float64 [U]  per-user power removed before DCT
Plus per fit_id (data/processed/_fitted/<fit_id>/):
    beam_indices.npy, scale.json, split.json, fit_meta.json, pca_r{r}.npz
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.baselines.pca import fit_pca, save_pca  # noqa: E402
from csixenv.fitted import (  # noqa: E402
    DEFAULT_FIT_ID,
    NAMESPACED_SPLIT_NAME,
    can_recompute,
    copy_legacy_to_namespaced,
    fitted_dir,
    processed_env_dir,
    sha256_file,
)
from csixenv.runtime import pin_blas_threads  # noqa: E402
from csixenv.splits import make_env_split, split_summary  # noqa: E402
from csixenv.transforms import fit_beam_selection, forward  # noqa: E402


def _guard_overwrite(root: Path, out_dir: Path, *, force: bool) -> None:
    """Refuse to overwrite tensors listed in a committed manifest unless --force."""
    if force:
        return
    x_path = out_dir / "x.npy"
    if not x_path.exists():
        return
    # Find any manifest that hashes this path
    rel = str(x_path.relative_to(root)).replace("\\", "/")
    man_dir = root / "data/manifests"
    if not man_dir.exists():
        return
    for man_path in man_dir.glob("*_manifest.json"):
        m = json.loads(man_path.read_text())
        expected = m.get("files", {}).get(rel)
        if expected is None:
            continue
        actual = sha256_file(x_path)
        if actual == expected:
            raise SystemExit(
                f"refusing to overwrite manifest-locked {rel} "
                f"(matches {man_path.name}). Pass --force to regenerate."
            )
        raise SystemExit(
            f"refusing to overwrite {rel}: on-disk hash differs from "
            f"{man_path.name} (run with --force after intentional remanifest)."
        )


def load_cfg(root: Path):
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    envs = {}
    for f in sorted((root / "configs/environments").glob("*.yaml")):
        e = yaml.safe_load(f.read_text())
        envs[e["env_id"]] = e
    return cfg, envs


def env_split(env_cfg: dict, num_users: int, *, root: Path | None = None) -> dict:
    """Draw train/val/test indices. Episode-blocked only when explicitly enabled."""
    episode_ids = None
    use_blocked = bool(env_cfg.get("episode_blocked_split", False))
    if root is not None and use_blocked:
        pos_path = root / "data/raw" / env_cfg["env_id"] / "positions.npy"
        if pos_path.exists():
            pos = np.load(pos_path)
            if len(pos) == num_users:
                episode_ids = pos[:, 0]
    split = make_env_split(
        env_cfg,
        num_users,
        episode_ids=episode_ids,
        blocked=use_blocked and episode_ids is not None,
    )
    if episode_ids is not None and use_blocked:
        summary = split_summary(split, episode_ids)
        print(
            f"episode-blocked split {env_cfg['env_id']}: "
            + ", ".join(
                f"{k}={v['n_users']}u/{v['n_episodes']}ep"
                for k, v in summary["splits"].items()
            )
        )
        overlaps = {k: len(v) for k, v in summary["overlap_episodes"].items()}
        print(f"  episode overlaps: {overlaps}")
    return split


def fit_pca_artifacts(
    root: Path,
    fit_id: str,
    fitted_root: Path,
    sweep_r: list[int],
) -> None:
    x_path = processed_env_dir(root, fit_id, fit_id) / "x.npy"
    split_path = fitted_root / NAMESPACED_SPLIT_NAME
    scale_path = fitted_root / "scale.json"
    if not x_path.exists() or not split_path.exists() or not scale_path.exists():
        raise SystemExit(
            f"cannot fit PCA for {fit_id}: need processed x.npy, split.json, scale.json"
        )
    x = np.load(x_path)
    split = json.loads(split_path.read_text())
    rms = float(json.loads(scale_path.read_text())["train_rms"])
    train_x = (x[split["train"]] / rms).reshape(len(split["train"]), -1).astype(np.float64)
    for r in sweep_r:
        path = fitted_root / f"pca_r{int(r)}.npz"
        save_pca(fit_pca(train_x, int(r)), path)
        print(f"fit PCA r={r} -> {path.relative_to(root)}")


def ensure_fitted_namespace(
    root: Path,
    fit_id: str,
    env_cfg: dict,
    nb: int,
    panel: tuple[int, int],
    sweep_r: list[int],
    *,
    refit: bool,
) -> tuple[Path, np.ndarray]:
    """Fit or load beams/scale/PCA for fit_id; return (fitted_root, beam_indices)."""
    fitted_root = fitted_dir(root, fit_id)
    fitted_root.mkdir(parents=True, exist_ok=True)
    beam_file = fitted_root / "beam_indices.npy"
    split_file = fitted_root / NAMESPACED_SPLIT_NAME
    meta_file = fitted_root / "fit_meta.json"
    scale_file = fitted_root / "scale.json"
    raw = root / "data/raw" / fit_id / "H.npy"

    if refit and beam_file.exists():
        for p in [beam_file, split_file, meta_file, scale_file]:
            if p.exists():
                p.unlink()
        for pca in fitted_root.glob("pca_r*.npz"):
            pca.unlink()

    if not beam_file.exists():
        if can_recompute(root, fit_id):
            if not raw.exists():
                raise SystemExit(f"generate {fit_id} first: {raw} missing")
            if "split" not in env_cfg or "seed_split" not in env_cfg:
                raise SystemExit(f"{fit_id} config missing split/seed_split")
            H = np.load(raw)
            split = env_split(env_cfg, H.shape[0], root=root)
            split_file.write_text(json.dumps(split, indent=2))
            beam_indices = fit_beam_selection(H[split["train"]], nb=nb, panel=panel)
            np.save(beam_file, beam_indices)
            meta_file.write_text(
                json.dumps(
                    {
                        "fit_env": fit_id,
                        "num_train_users": len(split["train"]),
                        "num_users_total": int(H.shape[0]),
                        "seed_split": env_cfg.get("seed_split"),
                        "raw_h_sha256": sha256_file(raw),
                    },
                    indent=2,
                )
            )
            print(f"fit beam indices on {len(split['train'])} {fit_id} train users")
        elif fit_id == DEFAULT_FIT_ID:
            print(f"migrating legacy _fitted/ -> {fitted_root.relative_to(root)}")
            copy_legacy_to_namespaced(root, fit_id)
            beam_indices = np.load(beam_file)
        else:
            raise SystemExit(f"cannot fit {fit_id}: raw missing and no legacy artifacts")
    else:
        if not raw.exists():
            raise SystemExit(f"frozen beams exist but {raw} missing")
        if meta_file.exists():
            meta = json.loads(meta_file.read_text())
            current_hash = sha256_file(raw)
            if meta.get("raw_h_sha256") != current_hash:
                raise SystemExit(
                    f"{fit_id} raw H.npy changed since beam indices were fit "
                    f"(was {meta.get('raw_h_sha256', '')[:12]}…, "
                    f"now {current_hash[:12]}…). "
                    "Run with --refit-fitted"
                )
        beam_indices = np.load(beam_file)
        print(f"loaded frozen beam indices from {beam_file}")

    return fitted_root, beam_indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--envs", nargs="*", default=[])
    ap.add_argument(
        "--fit-env",
        default=None,
        help="fit beams/scale/PCA into _fitted/<fit-env>/ (default: transform.fit_env)",
    )
    ap.add_argument(
        "--refit",
        action="store_true",
        help="delete data/processed/ and refit beams/scale on current fit-env raw H",
    )
    ap.add_argument(
        "--refit-fitted",
        action="store_true",
        help="refit only _fitted/<fit-env>/ without deleting processed env tensors",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="allow overwriting tensors that are listed in committed manifests",
    )
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    pin_blas_threads(1)

    root = Path(args.root).resolve()
    if args.refit and (root / "data/processed").exists():
        shutil.rmtree(root / "data/processed")
        print("removed data/processed/ — will refit beams on current fit-env raw data")

    cfg, envs = load_cfg(root)
    nb, k_dct = cfg["transform"]["nb"], cfg["transform"]["k_dct"]
    panel = tuple(cfg["system"]["panel"])
    fit_id = args.fit_env or cfg["transform"]["fit_env"]
    sweep_r = [int(r) for r in cfg["model"]["sweep_r"]]

    if fit_id not in envs:
        raise SystemExit(f"unknown fit-env {fit_id!r}")

    targets = list(envs) if args.all else args.envs
    if not targets:
        raise SystemExit("pass --all or --envs <ids>")

    fitted_root, beam_indices = ensure_fitted_namespace(
        root,
        fit_id,
        envs[fit_id],
        nb,
        panel,
        sweep_r,
        refit=args.refit or args.refit_fitted,
    )

    for env_id in targets:
        raw = root / "data/raw" / env_id / "H.npy"
        if not raw.exists():
            print(f"skip {env_id}: {raw} missing (run generation first)")
            continue
        out = processed_env_dir(root, env_id, fit_id)
        _guard_overwrite(root, out, force=args.force)
        H = np.load(raw)
        x, scale = forward(H, beam_indices, k_dct=k_dct, panel=panel)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "x.npy", np.asarray(x, dtype=np.float32))
        np.save(out / "user_scale.npy", np.asarray(scale, dtype=np.float64))
        print(f"[{env_id}] x {x.shape} -> {out}")

    scale_file = fitted_root / "scale.json"
    if not scale_file.exists():
        x_fit_path = processed_env_dir(root, fit_id, fit_id) / "x.npy"
        if x_fit_path.exists():
            x_fit = np.load(x_fit_path)
            split = json.loads((fitted_root / NAMESPACED_SPLIT_NAME).read_text())
            rms = float(np.sqrt(np.mean(x_fit[split["train"]].astype(np.float64) ** 2)))
            scale_file.write_text(json.dumps({"train_rms": rms}, indent=2))
            print(f"froze dataset scale ({fit_id} train RMS = {rms:.6f})")

    missing_pca = [
        r
        for r in sweep_r
        if not (fitted_root / f"pca_r{int(r)}.npz").exists()
    ]
    if missing_pca and (processed_env_dir(root, fit_id, fit_id) / "x.npy").exists():
        fit_pca_artifacts(root, fit_id, fitted_root, missing_pca)


if __name__ == "__main__":
    main()
