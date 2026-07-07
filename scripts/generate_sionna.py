"""Generate E1/E2/E3 channels with Sionna 38.901 models and export .npy.

Run inside the SIONNA environment (TensorFlow), not the PyTorch training env:
    python scripts/generate_sionna.py --env e1_umi
    python scripts/generate_sionna.py --env e2_uma
    python scripts/generate_sionna.py --env e3_rma

Output per environment (data/raw/<env_id>/):
    H.npy          complex64 [U, 64, 256]
    positions.npy  float32   [U, 3]   (analysis plots only; no graphs anywhere)
    gen_config.json

Sionna 1.x moved modules under sionna.phy; 0.x used sionna.channel. The
imports below try both so the script works with whichever version you install.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

try:  # Sionna >= 1.0
    from sionna.phy.channel.tr38901 import UMi, UMa, RMa, PanelArray
    from sionna.phy.channel import (
        gen_single_sector_topology,
        subcarrier_frequencies,
        cir_to_ofdm_channel,
    )
except ImportError:  # Sionna 0.x
    from sionna.channel.tr38901 import UMi, UMa, RMa, PanelArray
    from sionna.channel import (
        gen_single_sector_topology,
        subcarrier_frequencies,
        cir_to_ofdm_channel,
    )

SCENARIOS = {"umi": UMi, "uma": UMa, "rma": RMa}


def build_arrays(carrier_hz: float):
    bs_array = PanelArray(
        num_rows_per_panel=8,
        num_cols_per_panel=8,
        polarization="single",
        polarization_type="V",
        antenna_pattern="omni",
        carrier_frequency=carrier_hz,
    )
    ut_array = PanelArray(
        num_rows_per_panel=1,
        num_cols_per_panel=1,
        polarization="single",
        polarization_type="V",
        antenna_pattern="omni",
        carrier_frequency=carrier_hz,
    )
    return bs_array, ut_array


def generate(env_cfg: dict, sys_cfg: dict, seed: int, batch_users: int = 100):
    import tensorflow as tf

    tf.random.set_seed(seed)
    np.random.seed(seed)

    scenario_key = env_cfg["sionna_scenario"]  # "umi" | "uma" | "rma"
    carrier = float(env_cfg["carrier_hz"])
    nsc = int(sys_cfg["nsc"])
    bandwidth = float(sys_cfg["bandwidth_hz"])
    num_users = int(env_cfg["num_users"])

    bs_array, ut_array = build_arrays(carrier)
    channel_kwargs = dict(
        carrier_frequency=carrier,
        ut_array=ut_array,
        bs_array=bs_array,
        direction="downlink",
        enable_pathloss=False,
        enable_shadow_fading=True,
    )
    if scenario_key in ("umi", "uma"):
        channel_kwargs["o2i_model"] = "low"
    channel = SCENARIOS[scenario_key](**channel_kwargs)

    sc_spacing = bandwidth / nsc
    freqs = subcarrier_frequencies(nsc, sc_spacing)

    H_all, pos_all = [], []
    remaining = num_users
    while remaining > 0:
        n = min(batch_users, remaining)
        topo = gen_single_sector_topology(
            batch_size=1, num_ut=n, scenario=scenario_key
        )
        channel.set_topology(*topo)
        a, tau = channel(num_time_samples=1, sampling_frequency=bandwidth)
        h = cir_to_ofdm_channel(freqs, a, tau, normalize=False)
        # h: [batch, num_rx(=n UTs), rx_ant(=1), num_tx(=1), tx_ant(=64), time, sc]
        h = tf.squeeze(h, axis=[0, 2, 3, 5]).numpy()  # [n, 64, nsc] (rx, tx_ant, sc)
        ut_loc = topo[0].numpy().reshape(-1, 3)[:n]
        H_all.append(h.astype(np.complex64))
        pos_all.append(ut_loc.astype(np.float32))
        remaining -= n

    H = np.concatenate(H_all, axis=0)
    pos = np.concatenate(pos_all, axis=0)

    # Drop degenerate users (all-zero channels can occur for extreme drops).
    keep = np.sum(np.abs(H) ** 2, axis=(1, 2)) > 0
    return H[keep][:num_users], pos[keep][:num_users]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, help="env_id, e.g. e1_umi")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = Path(args.root)
    sys_cfg = yaml.safe_load((root / "configs/default.yaml").read_text())["system"]
    env_cfg = yaml.safe_load(
        (root / f"configs/environments/{args.env}.yaml").read_text()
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
                "simulator": "sionna",
                "scenario": env_cfg["scenario"],
                "carrier_hz": env_cfg["carrier_hz"],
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
