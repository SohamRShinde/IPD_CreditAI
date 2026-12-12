"""PCA fallback used when torch or relational data is unavailable (paper, Section III-D).

It keeps the downstream input shape identical (16 dimensions) but encodes only
tabular information, so it cannot carry relational signal.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


class PCAEmbedder:
    def __init__(self, dim: int = 16, seed: int = 7):
        self.pca = PCA(n_components=dim, random_state=seed)

    def fit(self, dense: np.ndarray) -> PCAEmbedder:
        self.pca.fit(dense)
        return self

    def transform(self, dense: np.ndarray) -> np.ndarray:
        return self.pca.transform(dense).astype(np.float32)

    @property
    def explained_variance(self) -> float:
        return float(self.pca.explained_variance_ratio_.sum())


def torch_available() -> bool:
    try:
        import torch  # noqa: F401, PLC0415
    except Exception:  # pragma: no cover - environment dependent
        return False
    return True
