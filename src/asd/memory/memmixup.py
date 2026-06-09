from __future__ import annotations

import numpy as np


def apply_target_memmixup(source_bank: np.ndarray, target_bank: np.ndarray, mix_ks: int, alpha: float = 0.9) -> np.ndarray:
    if mix_ks <= 0 or target_bank.shape[0] == 0:
        return source_bank
    rng = np.random.default_rng(0)
    n = min(mix_ks, target_bank.shape[0], source_bank.shape[0])
    s_idx = rng.choice(source_bank.shape[0], n, replace=False)
    t_idx = rng.choice(target_bank.shape[0], n, replace=False)
    mixed = alpha * source_bank[s_idx] + (1.0 - alpha) * target_bank[t_idx]
    return np.concatenate([source_bank, mixed], axis=0)


def materialize_target_memmixup(
    source_bank: np.ndarray,
    target_bank: np.ndarray,
    mix_ks: int,
    alpha: float = 0.9,
) -> np.ndarray:
    """Append GenRep target-dominant mixes using nearest source neighbors."""
    source = np.asarray(source_bank, dtype=np.float64)
    target = np.asarray(target_bank, dtype=np.float64)
    if len(target) == 0:
        return target.copy()
    k = min(int(mix_ks), len(source))
    if k <= 0:
        return target.copy()
    squared = (
        np.sum(target * target, axis=1, keepdims=True)
        + np.sum(source * source, axis=1)[None, :]
        - 2.0 * target @ source.T
    )
    nearest = np.argsort(np.maximum(squared, 0.0), axis=1)[:, :k]
    mixed = np.concatenate(
        [
            float(alpha) * target[index] + (1.0 - float(alpha)) * source[source_indices]
            for index, source_indices in enumerate(nearest)
        ],
        axis=0,
    )
    return np.concatenate([target, mixed], axis=0)
