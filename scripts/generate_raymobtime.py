"""Extract E4 channels from Raymobtime s007 (2.8 GHz FR1) ray data.

Raymobtime provides per-path ray parameters rather than channel matrices.
HDF5 ray columns (Raymobtime / Wireless InSite convention):

    0  received power P_p in **dBm**
    1  time of arrival τ_p in **seconds** (absolute propagation delay)
    2–3  AoD elevation / azimuth in **degrees**
    4–5  AoA elevation / azimuth in **degrees**
    6  (LOS / unused in older dumps)
    7  phase in **degrees**

Synthesis on the project's OFDM grid for an 8×8 half-wavelength UPA:

    H[a, k] = Σ_p  α_p e^{j φ_p} a_UPA(θ_p, ψ_p)[a] e^{−j 2π f_k τ̃_p}

where α_p = √(10^{(P_p−30)/10}) = 10^{(P_p−30)/20} (dBm → linear amplitude),
φ_p from degrees→radians, and **τ̃_p = τ_p − min_q τ_q** is the excess delay
relative to the first arriving path (UE sync removes the bulk delay). Using
absolute τ spreads energy across DCT bins and inflates the representation floor.

Steering phases use the carrier wavelength only (beam squint over 50 MHz at
2.8 GHz is ~1.8%, negligible). UPA: elements on the y–z plane,
a = kron(a_h, a_v).

Each valid (episode, scene, receiver) triple is one user. Users with no valid
paths are dropped; the remainder is subsampled to num_users with a fixed seed.

Usage (needs only numpy + h5py):
    python scripts/generate_raymobtime.py --env e4_raymobtime
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import yaml


def _episode_files(scenario_path: Path) -> list[Path]:
    files = sorted(scenario_path.rglob("*.hdf5")) + sorted(scenario_path.rglob("*.h5"))
    if not files:
        raise FileNotFoundError(f"no HDF5 files under {scenario_path}")
    return files


def _load_episode_cube(h5_path: Path) -> tuple[str, np.ndarray]:
    """Return (dataset_key, array) for one episode file."""
    with h5py.File(h5_path, "r") as h:
        for key in h.keys():
            arr = h[key]
            if arr.ndim == 4 and arr.shape[-1] >= 8:
                return key, np.array(arr)
            if arr.ndim == 5 and arr.shape[-1] >= 8:
                return key, np.array(arr)
    raise RuntimeError(f"no ray array in {h5_path}")


def load_ray_tensor(scenario_path: Path) -> np.ndarray:
    """Load rays as [E, S, R, P, 8] for the main synthesis loop.

    s007 ships one HDF5 per episode with shape (receivers, scenes, paths, 8).
    We stack files along E and reorder to (E, scenes, receivers, paths, 8).
    A single 5D file is returned unchanged when already [E, S, R, P, 8].
    """
    files = _episode_files(scenario_path)
    key0, sample = _load_episode_cube(files[0])

    if sample.ndim == 5:
        print(f"using 5D array from {files[0].name}:{key0} shape {sample.shape}")
        if len(files) > 1:
            cubes = [sample]
            for f in files[1:]:
                k, arr = _load_episode_cube(f)
                if arr.shape != sample.shape:
                    raise RuntimeError(f"shape mismatch {f.name}: {arr.shape} vs {sample.shape}")
                cubes.append(arr)
            return np.stack(cubes, axis=0)

        return sample

    if sample.ndim != 4:
        raise RuntimeError(f"unexpected ray array ndim={sample.ndim} in {files[0]}")

    # s007: one HDF5 per episode, shape (mobile_positions, time_steps, paths, 8).
    # Raymobtime docs describe 10 mobile receivers for s007-family scenarios;
    # the two spatial axes may be receivers vs scenes — user count is unchanged.
    # We map to data[e, s, r, p, k] = arr[dim0, dim1, p, k] via transpose(1,0,2,3).
    episodes = []
    for f in files:
        key, arr = _load_episode_cube(f)
        if arr.ndim != 4 or arr.shape[-1] < 8:
            raise RuntimeError(f"unsupported array in {f.name}: {arr.shape}")
        if arr.shape[:-1] != sample.shape[:-1]:
            raise RuntimeError(f"shape mismatch {f.name}: {arr.shape} vs {sample.shape}")
        # data[e, s, r, p, k] = arr[r, s, p, k]
        episodes.append(arr.transpose(1, 0, 2, 3))
    stacked = np.stack(episodes, axis=0)
    print(
        f"stacked {len(files)} episode files ({key0}) -> {stacked.shape} "
        f"[E, scenes, receivers, paths, params]"
    )
    return stacked


def upa_steering(theta_deg: np.ndarray, psi_deg: np.ndarray, p: int = 8, q: int = 8):
    """Half-wavelength UPA steering vectors for P paths -> [p*q, P]."""
    th = np.deg2rad(theta_deg)
    ps = np.deg2rad(psi_deg)
    m = np.arange(p)[:, None]
    n = np.arange(q)[:, None]
    a_v = np.exp(1j * np.pi * m * np.cos(th)[None, :])
    a_h = np.exp(1j * np.pi * n * (np.sin(th) * np.sin(ps))[None, :])
    return (a_h[:, None, :] * a_v[None, :, :]).reshape(p * q, -1)


def synthesize_user(rays: np.ndarray, freqs: np.ndarray, panel=(8, 8)):
    """rays: [max_paths, >=8] for one (episode, scene, receiver). Returns H [Nt, Nsc]
    or None if no valid paths.

    Applies (1) dBm→amplitude, (2) degrees→radians phase, (3) excess delay
    τ̃ = τ − min τ so the bulk propagation delay does not chirp the OFDM band.
    """
    power_dbm, toa = rays[:, 0], rays[:, 1]
    aod_el, aod_az = rays[:, 2], rays[:, 3]
    phase_deg = rays[:, 7]
    valid = np.isfinite(power_dbm) & np.isfinite(toa) & np.isfinite(phase_deg)
    # drop empty / sentinel paths (Wireless InSite often pads with zeros)
    valid &= np.abs(power_dbm) > 0
    if not np.any(valid):
        return None
    p_dbm = power_dbm[valid]
    tau = toa[valid]
    # Excess delay: UE synchronizes to the first arriving path.
    tau = tau - float(np.min(tau))
    # Received power dBm → linear amplitude (Watts^{1/2}).
    amp = 10.0 ** ((p_dbm - 30.0) / 20.0)
    g = amp * np.exp(1j * np.deg2rad(phase_deg[valid]))
    A = upa_steering(aod_el[valid], aod_az[valid], *panel)
    phase_f = np.exp(-2j * np.pi * np.outer(tau, freqs))
    return (A * g[None, :]) @ phase_f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="e4_raymobtime")
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="override gen_seed from env config (default: env gen_seed)",
    )
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    sys_cfg = yaml.safe_load((root / "configs/default.yaml").read_text())["system"]
    env_cfg = yaml.safe_load(
        (root / f"configs/environments/{args.env}.yaml").read_text()
    )
    gen_seed = int(args.seed if args.seed is not None else env_cfg.get("gen_seed", 1000))
    scenario_path = root / env_cfg["scenario_path"]
    if not scenario_path.exists():
        raise FileNotFoundError(f"scenario_path not found: {scenario_path}")

    nsc = int(sys_cfg["nsc"])
    freqs = np.arange(nsc) * float(sys_cfg["bandwidth_hz"]) / nsc
    panel = tuple(sys_cfg["panel"])

    data = load_ray_tensor(scenario_path)
    e_, s_, r_ = data.shape[:3]

    H_list, meta = [], []
    for e in range(e_):
        for s in range(s_):
            for r in range(r_):
                H = synthesize_user(data[e, s, r], freqs, panel)
                if H is not None:
                    H_list.append(H.astype(np.complex64))
                    meta.append((e, s, r))

    if not H_list:
        raise RuntimeError("no valid users synthesized — check HDF5 layout / path columns")

    H = np.stack(H_list)
    print(f"synthesized {H.shape[0]} valid users from {e_} episodes")

    num_users = int(env_cfg["num_users"])
    if H.shape[0] > num_users:
        rng = np.random.default_rng(gen_seed)
        sel = np.sort(rng.choice(H.shape[0], size=num_users, replace=False))
        H = H[sel]
        meta = [meta[i] for i in sel]

    out = root / "data/raw" / env_cfg["env_id"]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "H.npy", H)
    np.save(out / "positions.npy", np.array(meta, dtype=np.float32))
    (out / "gen_config.json").write_text(
        json.dumps(
            {
                "env_id": env_cfg["env_id"],
                "simulator": "raymobtime",
                "scenario": "s007 Rosslyn V2I, 2.8 GHz FR1",
                "carrier_hz": env_cfg["carrier_hz"],
                "num_users": int(H.shape[0]),
                "nt": int(H.shape[1]),
                "nsc": int(H.shape[2]),
                "gen_seed": gen_seed,
                "seed_split": env_cfg.get("seed_split"),
                "split": env_cfg.get("split"),
                "split_episodes": env_cfg.get("split_episodes"),
                "valid_users_before_subsample": len(H_list),
                "subsampled": bool(len(H_list) > int(H.shape[0])),
                "episodes": int(e_),
                "synthesis": {
                    "power_unit": "dBm",
                    "amplitude": "10**((P_dBm-30)/20)",
                    "phase_unit": "degrees→radians",
                    "delay": "excess (tau - min_path_tau); absolute ToA is NOT used",
                },
            },
            indent=2,
        )
    )
    print(f"[{env_cfg['env_id']}] wrote H {H.shape} -> {out}")


if __name__ == "__main__":
    main()
