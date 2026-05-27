from __future__ import annotations

import numpy as np


def sample_source_count(X: np.ndarray, n: int | str, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    if n == "all" or n is None or int(n) >= X.shape[0]:
        idx = np.arange(X.shape[0])
        return X, idx
    rng = np.random.default_rng(seed)
    # Legacy behavior: permutation then take first n.
    idx = rng.permutation(X.shape[0])[: int(n)]
    return X[idx], idx
