"""File-backed model registry.

Each training run lives in ``artifacts/runs/<run_id>/``; ``registry.json`` lists
runs and records which one is in production. Writes are atomic (temp file +
rename) so the scoring service never reads a half-written registry.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from .config import REGISTRY_FILE, RUNS_DIR


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def read() -> dict:
    if not REGISTRY_FILE.exists():
        return {"production": None, "runs": []}
    return json.loads(REGISTRY_FILE.read_text())


def register(entry: dict, auto_promote: bool = True) -> dict:
    reg = read()
    reg["runs"] = [r for r in reg["runs"] if r["run_id"] != entry["run_id"]] + [entry]
    if auto_promote and reg.get("production") is None:
        reg["production"] = entry["run_id"]
    _sync_status(reg)
    _atomic_write(REGISTRY_FILE, reg)
    return reg


def promote(run_id: str, by: str = "system") -> dict:
    reg = read()
    if not any(r["run_id"] == run_id for r in reg["runs"]):
        raise KeyError(run_id)
    if not (RUNS_DIR / run_id / "manifest.json").exists():
        raise FileNotFoundError(run_id)
    previous = reg.get("production")
    reg["production"] = run_id
    reg.setdefault("history", []).append(
        {"at": datetime.now(UTC).isoformat(timespec="seconds"), "run_id": run_id, "previous": previous, "by": by}
    )
    _sync_status(reg)
    _atomic_write(REGISTRY_FILE, reg)
    return reg


def _sync_status(reg: dict) -> None:
    for r in reg["runs"]:
        r["status"] = "production" if r["run_id"] == reg.get("production") else (
            "candidate" if r.get("status") in (None, "candidate", "production") else r["status"])


def production_run_dir() -> Path | None:
    prod = read().get("production")
    return RUNS_DIR / prod if prod else None
