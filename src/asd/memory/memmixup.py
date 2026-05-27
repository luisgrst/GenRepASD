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

