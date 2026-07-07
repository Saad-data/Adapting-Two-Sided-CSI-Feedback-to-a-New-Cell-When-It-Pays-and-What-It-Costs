"""Deprecated alias — forwards to run_e4_v2_cell_C_target_preproc_eval.py."""

from __future__ import annotations

import runpy
from pathlib import Path

if __name__ == "__main__":
    target = Path(__file__).with_name("run_e4_v2_cell_C_target_preproc_eval.py")
    runpy.run_path(str(target), run_name="__main__")
