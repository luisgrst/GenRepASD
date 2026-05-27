from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class FeatureExtractor(ABC):
    name: str
    embedding_dim: int | None

    @abstractmethod
    def extract_clip(self, file_path: str) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def extract_many(self, files: list[str], cache_key: str) -> np.ndarray:
        raise NotImplementedError

