from __future__ import annotations
from pathlib import Path
import pandas as pd
from .common import run_and_write


def run(config: dict) -> None:
    out = Path(config["outputs"]["dir"])
    all_rows = []
    for layer in config["features"]["layers"]:
        c = dict(config)
        c["features"] = dict(config["features"])
        c["features"]["layer"] = int(layer)
        c["experiment"] = f"{config['experiment']}_layer{layer}"
        all_rows.append(run_and_write(c, out / f"layer_{layer}"))
    pd.concat(all_rows, ignore_index=True).to_csv(out / "metrics.csv", index=False)

