from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .base import FeatureExtractor
from .cache import load_pickle


@dataclass
class EfficientATExtractor(FeatureExtractor):
    model_name: str = "mn40_as"
    tap_id: str = "final_default"
    name: str = "efficientat"
    embedding_dim: int | None = None

    def _root(self, split: str) -> Path:
        prefix = f"{'train' if split == 'train' else 'test'}_features_efficientat_{self.model_name}_tap_{self.tap_id}"
        return Path("artifacts/features") / prefix / f"temp_dcase2023_{'add' if split == 'train' else 'test'}"

    def _cache_path(self, split: str, machine: str) -> Path:
        prefix = "train" if split == "train" else "test"
        return self._root(split) / f"{prefix}_efficientat_{self.model_name}_tap_{self.tap_id}_{machine}.pkl"

    def load_machine_split(self, split: str, machine: str) -> np.ndarray:
        obj = load_pickle(self._cache_path(split, machine))
        x = np.asarray(obj["embeddings"])
        self.embedding_dim = int(x.shape[1])
        return x

    def extract_clip(self, file_path: str) -> np.ndarray:
        raise NotImplementedError

    def extract_many(self, files: list[str], cache_key: str) -> np.ndarray:
        raise NotImplementedError
