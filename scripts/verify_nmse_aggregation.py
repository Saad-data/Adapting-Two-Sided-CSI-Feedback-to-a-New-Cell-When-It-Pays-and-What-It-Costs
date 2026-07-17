#!/usr/bin/env python
"""Verify exact per-user NMSE aggregation vs legacy mean-of-batch-means.

For each checkpoint: old batched mean, new exact mean, and batch-size-1 mean.
Asserts new == batch-size-1 within tolerance and prints the old-vs-new delta.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from csixenv.baselines.pca import train_rms  # noqa: E402
from csixenv.datasets import CSIDataset  # noqa: E402
from csixenv.eval.factorial import (  # noqa: E402
    CELLS,
    discover_e1_checkpoints,
    eval_model_on_x,
    eval_model_on_x_batched_mean,
    load_normalized_tensor,
)
from csixenv.eval.runner import load_checkpoint  # noqa: E402
from csixenv.models.losses import nmse_loss  # noqa: E402
from csixenv.manifest import ManifestError  # noqa: E402


def eval_batch_size_1(model, x_norm: np.ndarray, device: str) -> float:
    mean, pu = eval_model_on_x(model, x_norm, device, batch=1)
    assert pu.shape == (len(x_norm),)
    return mean


def load_e1_test(root: Path) -> np.ndarray:
    rms = train_rms(root, "e1_umi")
    x, _, _ = CSIDataset(root, "e1_umi", "test", fit_id="e1_umi").numpy()
    return x / rms


def run_suite(name: str, x_norm: np.ndarray, ckpts: list[Path], device: str, atol: float) -> None:
    print(f"\n=== {name}: N={len(x_norm)} users, {len(ckpts)} checkpoints ===")
    deltas = []
    for ckpt in ckpts:
        model, _ = load_checkpoint(ckpt, device)
        old = eval_model_on_x_batched_mean(model, x_norm, device, batch=64)
        new, pu = eval_model_on_x(model, x_norm, device, batch=64)
        b1 = eval_batch_size_1(model, x_norm, device)
        delta = new - old
        deltas.append(delta)
        ok = np.allclose(new, b1, atol=atol, rtol=0.0)
        status = "OK" if ok else "FAIL"
        print(
            f"  [{status}] {ckpt.name}: old={old:.10f}  new={new:.10f}  "
            f"bs1={b1:.10f}  delta(new-old)={delta:+.6e}  |pu|={pu.shape}"
        )
        if not ok:
            raise SystemExit(f"new != batch-size-1 for {ckpt.name}")
    print(
        f"  summary delta(new-old): mean={np.mean(deltas):+.6e}  "
        f"min={np.min(deltas):+.6e}  max={np.max(deltas):+.6e}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--atol", type=float, default=1e-7)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    device = args.device
    ckpts = discover_e1_checkpoints(root, args.rank)
    print(f"deduped E1 r={args.rank} checkpoints ({len(ckpts)}):")
    for p in ckpts:
        print(f"  {p.name}")

    x = torch.randn(8, 2, 32, 64)
    xh = x + 0.1 * torch.randn_like(x)
    m = nmse_loss(xh, x)
    n = nmse_loss(xh, x, reduction="none")
    assert m.ndim == 0 and n.shape == (8,)
    assert torch.allclose(m, n.mean())
    print("nmse_loss reduction API: OK")

    run_suite(
        "Cell A (E4 zero-shot, E1 namespace)",
        load_normalized_tensor(root, CELLS["A"]),
        ckpts,
        device,
        args.atol,
    )
    try:
        run_suite("E1 test (in-distribution)", load_e1_test(root), ckpts, device, args.atol)
    except ManifestError as exc:
        print(f"\n=== E1 test SKIPPED (ManifestError: {exc}) ===")
        print("Cell A verification passed; restore E1 processed tensors to match the manifest.")
    print("\nAll requested checks completed.")


if __name__ == "__main__":
    main()
