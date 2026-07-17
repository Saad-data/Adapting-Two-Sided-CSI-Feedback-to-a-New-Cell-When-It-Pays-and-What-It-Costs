"""Pinned runtime settings for reproducible preprocess / eval."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def pin_blas_threads(n: int = 1) -> None:
    """Force single-threaded BLAS/OpenMP before heavy NumPy/SciPy work."""
    s = str(int(n))
    for key in THREAD_ENV_VARS:
        os.environ[key] = s


def library_versions() -> dict[str, str]:
    import numpy as np
    import scipy
    import yaml

    out: dict[str, str] = {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pyyaml": yaml.__version__,
    }
    try:
        import torch

        out["torch"] = torch.__version__
    except ImportError:
        out["torch"] = "not-installed"
    return out


def write_environment_record(path: str | Path, *, extra: dict[str, Any] | None = None) -> Path:
    """Write data/environment.json (versions + thread pin)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "blas_omp_threads": {k: os.environ.get(k) for k in THREAD_ENV_VARS},
        "libraries": library_versions(),
    }
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path
