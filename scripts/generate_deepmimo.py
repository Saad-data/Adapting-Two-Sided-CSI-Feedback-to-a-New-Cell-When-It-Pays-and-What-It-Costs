"""Extract E4 channels from the downloaded Boston5G_3p5 DeepMIMO scenario.

Prerequisites:
    pip install DeepMIMO          (generation env)
    boston5g_3p5/ scenario folder present (path set in e4_deepmimo.yaml)

Usage:
    python scripts/generate_deepmimo.py --env e4_deepmimo

Exports the same layout as generate_sionna.py so preprocess.py is
environment-agnostic:
    data/raw/e4_deepmimo/H.npy          complex64 [U, 64, 256]
    data/raw/e4_deepmimo/positions.npy  float32   [U, 3]
    data/raw/e4_deepmimo/gen_config.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

import DeepMIMO


def generate(env_cfg: dict, sys_cfg: dict, seed: int):
    scenario_path = Path(env_cfg["scenario_path"])
    params = DeepMIMO.default_params()
    params["scenario"] = scenario_path.name
    params["dataset_folder"] = str(scenario_path.parent)
    params["num_paths"] = 25
    params["active_BS"] = np.array(env_cfg.get("active_bs", [1]))
    # 8x8 UPA at the BS to match E1-E3 exactly (DeepMIMO shape is [x, y, z]).
    params["bs_antenna"]["shape"] = np.array([1, 8, 8])
    params["ue_antenna"]["shape"] = np.array([1, 1, 1])
    params["OFDM_channels"] = 1
    params["OFDM"]["subcarriers"] = int(sys_cfg["nsc"])
    params["OFDM"]["subcarriers_limit"] = int(sys_cfg["nsc"])
    params["OFDM"]["bandwidth"] = float(sys_cfg["bandwidth_hz"]) / 1e9  # GHz
    if "user_rows" in env_cfg:
        params["user_rows"] = np.arange(*env_cfg["user_rows"])

    dataset = DeepMIMO.generate_data(params)
    bs = dataset[0]["user"]
    H = np.squeeze(np.asarray(bs["channel"]))  # -> [U_all, 64, nsc]
    pos = np.asarray(bs["location"], dtype=np.float32)

    # Remove users with no paths (all-zero channels).
    keep = np.sum(np.abs(H) ** 2, axis=(1, 2)) > 0
    H, pos = H[keep], pos[keep]

    # Fixed-seed subsample to the configured user count.
    num_users = int(env_cfg["num_users"])
    if H.shape[0] > num_users:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(H.shape[0], size=num_users, replace=False))
        H, pos = H[sel], pos[sel]

    return H.astype(np.complex64), pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="e4_deepmimo")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    sys_cfg = yaml.safe_load((root / "configs/default.yaml").read_text())["system"]
    env_cfg = yaml.safe_load(
        (root / f"configs/environments/{args.env}.yaml").read_text()
    )
    scenario_path = Path(env_cfg["scenario_path"])
    if not scenario_path.is_absolute():
        scenario_path = (root / scenario_path).resolve()
    env_cfg = {**env_cfg, "scenario_path": str(scenario_path)}
    if not scenario_path.exists():
        raise FileNotFoundError(
            f"scenario_path not found: {scenario_path} — "
            "check e4_deepmimo.yaml points at your boston5g_3p5 folder"
        )

    H, pos = generate(env_cfg, sys_cfg, seed=args.seed)

    out = root / "data/raw" / env_cfg["env_id"]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "H.npy", H)
    np.save(out / "positions.npy", pos)
    (out / "gen_config.json").write_text(
        json.dumps(
            {
                "env_id": env_cfg["env_id"],
                "simulator": "deepmimo",
                "scenario": "boston5g_3p5",
                "num_users": int(H.shape[0]),
                "nt": int(H.shape[1]),
                "nsc": int(H.shape[2]),
                "seed": args.seed,
            },
            indent=2,
        )
    )
    print(f"[{env_cfg['env_id']}] wrote H {H.shape} -> {out}")


if __name__ == "__main__":
    main()
