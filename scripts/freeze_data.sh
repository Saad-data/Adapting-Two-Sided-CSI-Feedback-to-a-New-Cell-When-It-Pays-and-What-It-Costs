#!/usr/bin/env bash
# Block 1 freeze: pin runtime, re-preprocess all envs, remanifest.
# Does NOT commit — review split counts / hashes, then commit manifests yourself.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1

PYTHON="${PYTHON:-python}"
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
fi
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"

echo "=== 0. Lock environment ==="
"$PYTHON" -m pip freeze > requirements.lock
"$PYTHON" - <<'PY'
from pathlib import Path
from csixenv.runtime import pin_blas_threads, write_environment_record, library_versions
pin_blas_threads(1)
p = write_environment_record(
    Path("data/environment.json"),
    extra={"note": "frozen for Block-1 remanifest; BLAS/OMP threads=1"},
)
print("wrote", p)
print("libraries", library_versions())
PY

echo "=== 1. E4 episode-blocked split (dry-run + write) ==="
"$PYTHON" scripts/preview_episode_blocked_split.py --write-split

echo "=== 2. Refit E1 fitted + transform E1/E2/E3/E4 (E1 beams) ==="
"$PYTHON" scripts/preprocess.py --fit-env e1_umi \
  --envs e1_umi e2_uma e3_rma e4_raymobtime --refit-fitted --force

echo "=== 3. Refit E4 oracle fitted + transform E4 ==="
"$PYTHON" scripts/preprocess.py --fit-env e4_raymobtime \
  --envs e4_raymobtime --refit-fitted --force

echo "=== 4. Dual-fit PCA reproducibility (E1 + E4) ==="
"$PYTHON" scripts/verify_fit_reproducibility.py --fit-id e1_umi
"$PYTHON" scripts/verify_fit_reproducibility.py --fit-id e4_raymobtime

echo "=== 5. Delete v1 500-user E4 leftover (+ stale flat E2/E3) ==="
rm -rf data/processed/e4_raymobtime
if [[ -f data/processed/by_fit/e1_umi/e2_uma/x.npy ]]; then
  rm -rf data/processed/e2_uma
fi
if [[ -f data/processed/by_fit/e1_umi/e3_rma/x.npy ]]; then
  rm -rf data/processed/e3_rma
fi

echo "=== 6. Rebuild manifests ==="
"$PYTHON" scripts/build_manifest.py --envs e1_umi e2_uma e3_rma e4_raymobtime --force

echo "=== 7. Factorial Cell B tensor (after remanifest) ==="
"$PYTHON" scripts/preprocess_factorial_cell_b.py
# Cell B namespace must be hashed into E4 manifest
"$PYTHON" scripts/build_manifest.py --envs e4_raymobtime --force

echo "=== 8. Verify manifests ==="
"$PYTHON" - <<'PY'
from pathlib import Path
from csixenv import manifest
root = Path('.').resolve()
for env in ("e1_umi", "e2_uma", "e3_rma", "e4_raymobtime"):
    manifest.verify(root, env)
    m = manifest.load(root, env)
    sizes = {k: len(v) for k, v in m["splits"].items()}
    print(f"{env}: OK splits={sizes} protocol={m.get('protocol_version', 'v1')}")
PY

echo "=== 9. Disk-vs-recompute spot check (E1–E4) ==="
"$PYTHON" - <<'PY'
from pathlib import Path
import numpy as np, yaml
from csixenv.transforms import forward
from csixenv.fitted import resolve_fitted_dir, processed_env_dir, DEFAULT_FIT_ID

root = Path('.').resolve()
cfg = yaml.safe_load((root / "configs/default.yaml").read_text())
k = int(cfg["transform"]["k_dct"]); panel = tuple(cfg["system"]["panel"])
beams = np.load(resolve_fitted_dir(root, "e1_umi") / "beam_indices.npy")
checks = [
    ("e1_umi", processed_env_dir(root, "e1_umi", DEFAULT_FIT_ID), beams),
    ("e2_uma", processed_env_dir(root, "e2_uma", DEFAULT_FIT_ID), beams),
    ("e3_rma", processed_env_dir(root, "e3_rma", DEFAULT_FIT_ID), beams),
    ("e4_e1", processed_env_dir(root, "e4_raymobtime", DEFAULT_FIT_ID), beams),
]
e4b = np.load(resolve_fitted_dir(root, "e4_raymobtime") / "beam_indices.npy")
checks.append(("e4_oracle", processed_env_dir(root, "e4_raymobtime", "e4_raymobtime"), e4b))
for name, proc, b in checks:
    env = "e4_raymobtime" if name.startswith("e4") else name
    H = np.load(root / "data/raw" / env / "H.npy")
    x, us = forward(H, b, k_dct=k, panel=panel)
    xd = np.load(proc / "x.npy"); usd = np.load(proc / "user_scale.npy")
    assert np.array_equal(xd, x.astype(np.float32)), name
    assert np.array_equal(usd, us.astype(np.float64)), name
    print(f"  {name}: disk == recompute OK")
print("all spot checks passed")
PY

echo ""
echo "Freeze preprocess complete."
echo "Next: commit data/manifests data/environment.json requirements.lock (+ this tooling)"
echo "  git add data/manifests data/environment.json requirements.lock"
echo "  git commit -m \"freeze remanifested tensors (episode-blocked E4)\""
echo "  git rev-parse HEAD"
