"""Configuration and filesystem locations."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]  # services/ml
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "pipeline.toml"
ARTIFACTS_DIR = Path(os.environ.get("CREDITAI_ARTIFACTS", PACKAGE_ROOT / "artifacts"))
DATA_DIR = Path(os.environ.get("CREDITAI_DATA", PACKAGE_ROOT / "data"))
RUNS_DIR = ARTIFACTS_DIR / "runs"
REGISTRY_FILE = ARTIFACTS_DIR / "registry.json"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CONFIG, "rb") as fh:
        return tomllib.load(fh)


def ensure_dirs() -> None:
    for d in (ARTIFACTS_DIR, RUNS_DIR, DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)
