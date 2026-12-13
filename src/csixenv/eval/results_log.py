"""Append-only per-user evaluation log (Phase 0.2).

All tables and figures for the revision should be produced from this file.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

COLUMNS = (
    "cell",
    "env",
    "rank",
    "ns_prep",
    "ns_weights",
    "init",
    "optimizer",
    "k",
    "subset_seed",
    "opt_seed",
    "user_id",
    "episode_id",
    "eps_tr",
    "eps_ant",
    "rho",
    "step",
)

DEFAULT_LOG_REL = "results/logs/per_user_eval.csv"


def default_log_path(root: str | Path) -> Path:
    return Path(root).resolve() / DEFAULT_LOG_REL


def _ensure_header(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        with path.open("w", newline="") as f:
            csv.writer(f).writerow(COLUMNS)


def append_rows(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    """Append rows; missing columns default to empty. Returns number written."""
    path = Path(path)
    _ensure_header(path)
    n = 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        for row in rows:
            out = {c: row.get(c, "") for c in COLUMNS}
            writer.writerow(out)
            n += 1
    return n


def rows_from_evaluate(
    ev: dict[str, Any],
    *,
    user_ids: Sequence[int],
    episode_ids: Sequence[int] | None = None,
    rank: int,
    init: str = "",
    optimizer: str = "",
    k: int = 0,
    subset_seed: int = -1,
    opt_seed: int | None = None,
    step: int = -1,
) -> list[dict[str, Any]]:
    """Build per-user log rows from an :func:`deployment.evaluate` result."""
    eps_tr = np.asarray(ev["eps_tr"])
    eps_ant = np.asarray(ev["eps_ant"])
    rho = np.asarray(ev["rho"])
    u = len(eps_tr)
    if len(user_ids) != u:
        raise ValueError(f"user_ids length {len(user_ids)} != n_users {u}")
    if episode_ids is None:
        episode_ids = [-1] * u
    elif len(episode_ids) != u:
        raise ValueError(f"episode_ids length {len(episode_ids)} != n_users {u}")
    seed = int(ev.get("seed", -1))
    if opt_seed is None:
        opt_seed = seed
    rows: list[dict[str, Any]] = []
    for i in range(u):
        rows.append(
            {
                "cell": ev["cell"],
                "env": ev["env"],
                "rank": int(rank),
                "ns_prep": ev["ns_prep"],
                "ns_weights": ev["ns_weights"],
                "init": init,
                "optimizer": optimizer,
                "k": int(k),
                "subset_seed": int(subset_seed),
                "opt_seed": int(opt_seed),
                "user_id": int(user_ids[i]),
                "episode_id": int(episode_ids[i]),
                "eps_tr": float(eps_tr[i]),
                "eps_ant": float(eps_ant[i]),
                "rho": float(rho[i]),
                "step": int(step),
            }
        )
    return rows


def append_evaluate(
    path: str | Path,
    ev: dict[str, Any],
    *,
    user_ids: Sequence[int],
    episode_ids: Sequence[int] | None = None,
    rank: int,
    init: str = "",
    optimizer: str = "",
    k: int = 0,
    subset_seed: int = -1,
    opt_seed: int | None = None,
    step: int = -1,
) -> int:
    rows = rows_from_evaluate(
        ev,
        user_ids=user_ids,
        episode_ids=episode_ids,
        rank=rank,
        init=init,
        optimizer=optimizer,
        k=k,
        subset_seed=subset_seed,
        opt_seed=opt_seed,
        step=step,
    )
    return append_rows(path, rows)


def load_csv(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize_by_cell(path: str | Path) -> dict[str, dict[str, float]]:
    """Mean eps_tr / eps_ant / rho per cell (simple aggregate for pass checks)."""
    rows = load_csv(path)
    buckets: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        cell = row["cell"]
        b = buckets.setdefault(cell, {"eps_tr": [], "eps_ant": [], "rho": []})
        b["eps_tr"].append(float(row["eps_tr"]))
        b["eps_ant"].append(float(row["eps_ant"]))
        b["rho"].append(float(row["rho"]))
    out: dict[str, dict[str, float]] = {}
    for cell, b in buckets.items():
        out[cell] = {
            "eps_tr_mean": float(np.mean(b["eps_tr"])),
            "eps_ant_mean": float(np.mean(b["eps_ant"])),
            "rho_mean": float(np.mean(b["rho"])),
            "n": float(len(b["eps_tr"])),
        }
    return out
