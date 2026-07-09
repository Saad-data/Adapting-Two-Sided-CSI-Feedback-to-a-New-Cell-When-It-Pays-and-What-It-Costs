"""Compute simple environment shift distances under E1 fit namespace."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.datasets import CSIDataset  # noqa: E402

FIT_ID = "e1_umi"
ENVS = ("e1_umi", "e2_uma", "e3_rma", "e4_raymobtime")
SUBSET = "test"
SUBSAMPLE_N = 200


def _subsample(x: np.ndarray, n: int = SUBSAMPLE_N, seed: int = 0) -> np.ndarray:
    if len(x) <= n:
        return x
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=n, replace=False)
    return x[idx]


def beam_energy_profile(x: np.ndarray) -> np.ndarray:
    # x: [U,2,Nb,K] -> per-beam energy profile [Nb]
    return np.mean(np.sum(x.astype(np.float64) ** 2, axis=(1, 3)), axis=0)


def linear_mmd2(x: np.ndarray, y: np.ndarray) -> float:
    mx = np.mean(x.astype(np.float64), axis=0)
    my = np.mean(y.astype(np.float64), axis=0)
    d = mx - my
    return float(np.dot(d, d))


def compute_distances(root: Path) -> dict:
    tensors: dict[str, np.ndarray] = {}
    profiles: dict[str, np.ndarray] = {}
    for env in ENVS:
        ds = CSIDataset(root, env, SUBSET, fit_id=FIT_ID)
        x, _, _ = ds.numpy()
        tensors[env] = _subsample(x.reshape(len(x), -1), SUBSAMPLE_N, seed=0)
        profiles[env] = beam_energy_profile(x)

    ref_env = "e1_umi"
    ref_prof = profiles[ref_env]
    ref_x = tensors[ref_env]
    rows = []
    for env in ENVS:
        prof_dist = float(np.linalg.norm(profiles[env] - ref_prof))
        mmd2 = linear_mmd2(tensors[env], ref_x)
        rows.append(
            {
                "env": env,
                "fit_id": FIT_ID,
                "subset": SUBSET,
                "beam_profile_l2_to_e1": prof_dist,
                "linear_mmd2_to_e1": mmd2,
                "num_users_subsampled": int(len(tensors[env])),
            }
        )
    return {
        "experiment": "env_shift_distance",
        "fit_id": FIT_ID,
        "subset": SUBSET,
        "subsample_n": SUBSAMPLE_N,
        "seed": 0,
        "results": rows,
    }


def main() -> None:
    root = Path(".").resolve()
    report = compute_distances(root)
    out = root / "results/logs/env_shift_distance_latest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
