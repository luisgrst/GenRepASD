from __future__ import annotations

import numpy as np


def temporal_mean(x: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.mean(x, axis=axis)

