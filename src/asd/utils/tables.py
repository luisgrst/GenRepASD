from __future__ import annotations

import pandas as pd


def print_table(df: pd.DataFrame) -> str:
    return df.to_string(index=False)

