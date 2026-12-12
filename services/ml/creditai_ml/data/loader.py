"""Dataset loading and stratified splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import DATA_DIR
from ..schema import TARGET
from .synthetic import generate_applicants

DATASET_FILE = "applications.csv.gz"


@dataclass
class Splits:
    train: np.ndarray
    valid: np.ndarray
    calib: np.ndarray
    test: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"train": self.train, "valid": self.valid, "calib": self.calib, "test": self.test}


def load_or_generate(cfg: dict, data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, str]:
    """Return the applicant table and a short description of where it came from."""
    path = data_dir / DATASET_FILE
    if path.exists():
        df = pd.read_csv(path)
        expected = cfg["data"]["n_applicants"]
        if len(df) == expected:
            return df, f"loaded {path.name}"
    df = generate_applicants(cfg["data"]["n_applicants"], cfg["data"]["seed"], cfg["data"]["default_rate"])
    data_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip")
    return df, f"generated synthetic dataset -> {path.name}"


def stratified_splits(df: pd.DataFrame, cfg: dict) -> Splits:
    d = cfg["data"]
    seed = d["seed"]
    idx = np.arange(len(df))
    y = df[TARGET].to_numpy()
    rest, test = train_test_split(idx, test_size=d["split_test"], stratify=y, random_state=seed)
    calib_share = d["split_calib"] / (1 - d["split_test"])
    rest, calib = train_test_split(rest, test_size=calib_share, stratify=y[rest], random_state=seed)
    valid_share = d["split_valid"] / (1 - d["split_test"] - d["split_calib"])
    train, valid = train_test_split(rest, test_size=valid_share, stratify=y[rest], random_state=seed)
    return Splits(np.sort(train), np.sort(valid), np.sort(calib), np.sort(test))
