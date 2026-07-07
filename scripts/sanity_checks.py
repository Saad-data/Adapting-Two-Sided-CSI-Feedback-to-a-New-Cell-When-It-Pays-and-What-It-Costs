"""Pre-training sanity checks after channel generation / preprocessing.

Usage:
    python scripts/sanity_checks.py --env e4_raymobtime
    python scripts/sanity_checks.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.transforms import fit_beam_selection, to_beamspace  # noqa: E402


def check_h_raw(root: Path, env_id: str) -> None:
    path = root / "data/raw" / env_id / "H.npy"
    if not path.exists():
        print(f"[{env_id}] SKIP raw H — {path} missing")
        return
    H = np.load(path, mmap_mode="r")
    power = np.sum(np.abs(H) ** 2, axis=(1, 2))
    zeros = int(np.sum(power == 0))
    print(f"[{env_id}] H {H.shape} dtype={H.dtype}  zero-user rows={zeros}")
    if zeros:
        raise SystemExit(f"[{env_id}] FAIL: {zeros} all-zero users in H.npy")
    if H.shape[1:] != (64, 256):
        raise SystemExit(f"[{env_id}] FAIL: expected (*, 64, 256), got {H.shape}")


def check_beam_retention(root: Path, env_id: str, nb: int = 32) -> None:
    path = root / "data/raw" / env_id / "H.npy"
    fitted = root / "data/processed/_fitted/beam_indices.npy"
    if not path.exists():
        print(f"[{env_id}] SKIP beam retention — no raw H")
        return
    if not fitted.exists():
        print(f"[{env_id}] SKIP beam retention — run preprocess.py on E1 first")
        return

    H = np.load(path, mmap_mode="r")
    beam_idx = np.load(fitted)
    panel = tuple(yaml.safe_load((root / "configs/default.yaml").read_text())["system"]["panel"])

    ratios = []
    for i in range(min(len(H), 200)):
        B = to_beamspace(H[i : i + 1], panel)
        total = np.sum(np.abs(B) ** 2)
        kept = np.sum(np.abs(B[:, beam_idx, :]) ** 2)
        if total > 0:
            ratios.append(float(kept / total))

    mean_ret = float(np.mean(ratios))
    print(f"[{env_id}] beam energy retention (Nb={nb}, E1-frozen indices): {mean_ret:.3f}")
    if mean_ret < 0.5:
        print(
            f"  NOTE: retention < 0.5 — expected for strong cross-env mismatch; "
            "document in paper, not necessarily a bug."
        )


def check_processed(root: Path, env_id: str) -> None:
    path = root / "data/processed" / env_id / "x.npy"
    if not path.exists():
        print(f"[{env_id}] SKIP processed — {path} missing")
        return
    x = np.load(path, mmap_mode="r")
    print(f"[{env_id}] x {x.shape} dtype={x.dtype}")
    if x.shape[1:] != (2, 32, 64):
        raise SystemExit(f"[{env_id}] FAIL: expected (*, 2, 32, 64), got {x.shape}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    env_dir = root / "configs/environments"
    if args.all:
        envs = sorted(yaml.safe_load(f.read_text())["env_id"] for f in env_dir.glob("*.yaml"))
    elif args.env:
        envs = [args.env]
    else:
        raise SystemExit("pass --env <id> or --all")

    print("=== sanity checks ===")
    for env_id in envs:
        check_h_raw(root, env_id)
        check_processed(root, env_id)
        check_beam_retention(root, env_id)
    print("done.")


if __name__ == "__main__":
    main()
