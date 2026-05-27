from __future__ import annotations

import numpy as np


def add_hard_normals(
    source_bank: np.ndarray,
    target_normals: np.ndarray,
    target_scores: np.ndarray,
    hard_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    if hard_k <= 0 or target_normals.shape[0] == 0:
        return source_bank, np.empty((0,), dtype=int)
    k = min(hard_k, target_normals.shape[0])
    idx = np.argsort(-target_scores)[:k]
    combined = np.concatenate([source_bank, target_normals[idx]], axis=0)
    return combined, idx

