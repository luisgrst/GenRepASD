from __future__ import annotations

from datasets.prepare_dcase2023 import get_dcase2023


def load_dcase2023_splits(train_split: str = "add") -> dict:
    return get_dcase2023(train_split=train_split)
