from __future__ import annotations

import pandas as pd


def split_to_frame(split: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "file_path": split["file_list"],
            "label": split["label_list"],
            "domain": split["source_list"],
            "machine": split["machine_names"],
        }
    )

