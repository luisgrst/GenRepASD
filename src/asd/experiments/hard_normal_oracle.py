from __future__ import annotations
from pathlib import Path
import pandas as pd
from .common import run_and_write


def run(config: dict) -> None:
    rows = []
    out = Path(config["outputs"]["dir"])
    for source_count in config["memory"]["source_count_grid"]:
        for hard_k in config["memory"]["hard_k_grid"]:
            c = dict(config)
            c["memory"] = dict(config["memory"])
            c["memory"]["source_count"] = source_count
            c["memory"]["hard_k"] = hard_k
            c["experiment"] = f"{config['experiment']}_src{source_count}_hard{hard_k}"
            m = run_and_write(c, out / f"src_{source_count}_hard_{hard_k}")
            rows.append(m)
    pd.concat(rows, ignore_index=True).to_csv(out / "metrics.csv", index=False)

