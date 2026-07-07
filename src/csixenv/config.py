"""YAML config loading with a single merged view.

load(project_root) -> dict with keys: system, transform, model, train,
precoding_loss, eval, and envs (dict env_id -> env config).
Paths in env configs are resolved relative to project_root.
"""
from __future__ import annotations

from pathlib import Path
import yaml


def load(project_root: str | Path) -> dict:
    root = Path(project_root)
    cfg = yaml.safe_load((root / "configs" / "default.yaml").read_text())
    envs = {}
    for f in sorted((root / "configs" / "environments").glob("*.yaml")):
        e = yaml.safe_load(f.read_text())
        if "scenario_path" in e:
            e["scenario_path"] = str((root / e["scenario_path"]).resolve())
        envs[e["env_id"]] = e
    cfg["envs"] = envs
    cfg["project_root"] = str(root.resolve())
    return cfg
