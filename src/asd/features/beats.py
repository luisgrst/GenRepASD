from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

from .base import FeatureExtractor
from .cache import load_pickle


@dataclass
class BEATsExtractor(FeatureExtractor):
    layer: int = 4
    name: str = "beats"
    embedding_dim: int | None = 6144
    train_cache_root: Path = Path("artifacts/features/train_features_beats_ft1") / "temp_dcase2023_add"
    test_cache_root: Path = Path("artifacts/features/train_features_beats_ft1") / "temp_dcase2023_test"

    def _cache_path(self, split: str, machine: str) -> Path:
        root = self.train_cache_root if split == "train" else self.test_cache_root
        return root / f"{split}_temporal_{machine}.pkl"

    def load_machine_split(self, split: str, machine: str) -> np.ndarray:
        tensor = load_pickle(self._cache_path(split, machine))
        if isinstance(tensor, torch.Tensor):
            x = tensor[self.layer - 1].detach().cpu().numpy()
        else:
            x = np.asarray(tensor)[self.layer - 1]
        return x

    def extract_clip(self, file_path: str) -> np.ndarray:
        raise NotImplementedError("Clip-wise extraction is not used in this refactor path.")

    def extract_many(self, files: list[str], cache_key: str) -> np.ndarray:
        raise NotImplementedError("Use load_machine_split for cached split extraction.")
