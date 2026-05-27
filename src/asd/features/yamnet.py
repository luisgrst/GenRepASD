from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .base import FeatureExtractor
from .cache import load_pickle


@dataclass
class YAMNetExtractor(FeatureExtractor):
    pooling: str = "mean_frame"
    name: str = "yamnet"
    embedding_dim: int | None = 1024
    train_cache_root: Path = Path("artifacts/features/train_features_yamnet_mean_frame") / "temp_dcase2023_add"
    test_cache_root: Path = Path("artifacts/features/test_features_yamnet_mean_frame") / "temp_dcase2023_test"

    def _cache_path(self, split: str, machine: str) -> Path:
        prefix = "train" if split == "train" else "test"
        root = self.train_cache_root if split == "train" else self.test_cache_root
        return root / f"{prefix}_yamnet_{self.pooling}_{machine}.pkl"

    def load_machine_split(self, split: str, machine: str) -> np.ndarray:
        obj = load_pickle(self._cache_path(split, machine))
        return np.asarray(obj["embeddings"])

    def extract_clip(self, file_path: str) -> np.ndarray:
        raise NotImplementedError

    def extract_many(self, files: list[str], cache_key: str) -> np.ndarray:
        raise NotImplementedError
