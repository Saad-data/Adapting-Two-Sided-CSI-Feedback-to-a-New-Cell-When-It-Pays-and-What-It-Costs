#!/usr/bin/env python
"""Identity-codec antenna floors (truncation-only NMSE).

Codec = identity: H_hat = inverse(forward(H)) = truncation_projection(H).
This is the antenna-domain floor with perfect reconstruction in the retained
beam–DCT subspace (no AE compression error).

Usage:
  python scripts/run_identity_antenna_floors.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.git_guard import DirtyTreeError, assert_clean_git  # noqa: E402
from csixenv import manifest  # noqa: E402
from csixenv.eval.bootstrap import bootstrap_block_mean_ci, bootstrap_mean_ci, test_episode_ids  # noqa: E402
from csixenv.fitted import resolve_fitted_dir  # noqa: E402
from csixenv.transforms import antenna_nmse, truncation_projection  # noqa: E402

E4 = "e4_raymobtime"
DEFAULT_ENVS = ("e4_raymobtime", "e2_uma", "e3_rma")
# Beam fits to score: source (E1) and oracle-per-env.
BEAM_FITS = {
    "e4_raymobtime": ("e1_umi", "e4_raymobtime"),
    "e2_uma": ("e1_umi", "e2_uma"),
    "e3_rma": ("e1_umi", "e3_rma"),
}


def _test_idx(root: Path, env: str) -> list[int]:
    m = manifest.load(root, env)
    manifest.verify(root, env, m)
    return manifest.subset_indices(m, "test")


def floor_for(
    root: Path,
    env: str,
    beam_fit: str,
    k_dct: int,
    panel: tuple[int, int],
) -> dict:
    test_idx = _test_idx(root, env)
    H = np.load(root / "data/raw" / env / "H.npy", mmap_mode="r")
    H_test = np.array(H[test_idx], dtype=np.complex128, copy=True)
    beam_idx = np.load(resolve_fitted_dir(root, beam_fit) / "beam_indices.npy")
    H_hat = truncation_projection(H_test, beam_idx, k_dct=k_dct, panel=panel)
    pu = antenna_nmse(H_test, H_hat).astype(np.float64)
    out = {
        "env": env,
        "beam_fit": beam_fit,
        "num_test_users": len(test_idx),
        "antenna_nmse": {
            "mean": float(pu.mean()),
            "std": float(pu.std()),
            "median": float(np.median(pu)),
            "p05": float(np.percentile(pu, 5)),
            "p95": float(np.percentile(pu, 95)),
        },
        "per_user_antenna_nmse": pu.tolist(),
    }
    if env == E4:
        ep = test_episode_ids(root, env, test_idx)
        out["antenna_nmse"]["bootstrap_95ci"] = bootstrap_block_mean_ci(pu, ep, seed=0)
    else:
        out["antenna_nmse"]["bootstrap_95ci"] = bootstrap_mean_ci(pu, seed=0)
    return out


def main() -> None:
    try:
        assert_clean_git(Path(__file__).resolve().parents[1])
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from exc

    ap = argparse.ArgumentParser(description="Identity-codec antenna floors")
    ap.add_argument("--root", default=".")
    ap.add_argument("--envs", nargs="*", default=list(DEFAULT_ENVS))
    args = ap.parse_args()
    root = Path(args.root).resolve()
    cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
    k_dct = int(cfg["transform"]["k_dct"])
    panel = tuple(cfg["system"]["panel"])

    rows = []
    for env in args.envs:
        for beam_fit in BEAM_FITS.get(env, ("e1_umi", env)):
            print(f"=== {env} beams={beam_fit} ===", flush=True)
            row = floor_for(root, env, beam_fit, k_dct, panel)
            rows.append(row)
            ci = row["antenna_nmse"]["bootstrap_95ci"]
            print(
                f"  floor={row['antenna_nmse']['mean']:.4f} "
                f"[{ci['lo']:.4f},{ci['hi']:.4f}]  n={row['num_test_users']}",
                flush=True,
            )

    report = {
        "eval_type": "identity_codec_antenna_floors",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Identity codec: antenna NMSE of truncation_projection "
            "(forward+inverse, no AE). Lower-bounds recoverable antenna NMSE."
        ),
        "results": rows,
    }
    log_dir = root / "results/logs"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = log_dir / f"identity_antenna_floors_{stamp}.json"
    latest = log_dir / "identity_antenna_floors_latest.json"
    text = json.dumps(report, indent=2)
    out.write_text(text)
    latest.write_text(text)
    print(f"wrote {latest.relative_to(root)}")


if __name__ == "__main__":
    main()
