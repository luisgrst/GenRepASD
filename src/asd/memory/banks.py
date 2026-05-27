from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class MemoryBank:
    source_X: np.ndarray
    target_X: np.ndarray
    source_files: list[str]
    target_files: list[str]
    metadata: pd.DataFrame

    def count_vectors(self) -> int:
        return int(self.source_X.shape[0] + self.target_X.shape[0])

