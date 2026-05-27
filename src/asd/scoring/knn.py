from __future__ import annotations

import numpy as np
import torch

from asd.memory.banks import MemoryBank


class DomainNormalizedKNNScorer:
    def __init__(self, knn_k: int = 1):
        self.knn_k = knn_k
        self.source = None
        self.target = None

    def fit(self, memory: MemoryBank) -> None:
        self.source = memory.source_X
        self.target = memory.target_X

    def _knn(self, bank: np.ndarray, X: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(X, dtype=torch.float32)
        y = torch.as_tensor(bank, dtype=torch.float32)
        x_norm = (x**2).sum(dim=1, keepdim=True)
        y_norm = (y**2).sum(dim=1, keepdim=True).T
        d2 = torch.clamp(x_norm + y_norm - 2 * (x @ y.T), min=0.0)
        D = torch.sqrt(d2)
        k = min(self.knn_k, D.shape[1])
        vals, _ = torch.topk(D, k=k, dim=1, largest=False)
        return torch.mean(vals, dim=1).cpu().numpy()

    def score(self, X_test: np.ndarray, metadata=None) -> np.ndarray:
        s = self._knn(self.source, X_test)
        t = self._knn(self.target, X_test) if self.target is not None and self.target.shape[0] else np.ones_like(s)
        t = np.maximum(t, 1e-12)
        return s / t
