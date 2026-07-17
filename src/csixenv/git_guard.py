"""Refuse eval on a dirty git tree unless explicitly overridden."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


class DirtyTreeError(RuntimeError):
    """Working tree has uncommitted changes."""


def git_status_porcelain(root: str | Path) -> str:
    root = Path(root).resolve()
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise DirtyTreeError(f"cannot determine git status under {root}: {exc}") from exc
    return proc.stdout.strip()


def assert_clean_git(root: str | Path = ".") -> None:
    """Raise unless the tree is clean or CSIXENV_ALLOW_DIRTY=1."""
    if os.environ.get("CSIXENV_ALLOW_DIRTY", "").strip() in {"1", "true", "yes"}:
        return
    dirty = git_status_porcelain(root)
    if dirty:
        raise DirtyTreeError(
            "git working tree is dirty; refuse eval to avoid unreproducible results.\n"
            "Commit or stash changes, or set CSIXENV_ALLOW_DIRTY=1 to override.\n"
            f"status:\n{dirty}"
        )
