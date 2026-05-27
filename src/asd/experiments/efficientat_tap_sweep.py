from __future__ import annotations
from pathlib import Path
import pandas as pd
from .common import run_and_write


def run(config: dict) -> None:
    out = Path(config["outputs"]["dir"])
    rows = []
    for tap_id in config["features"]["tap_ids"]:
        c = dict(config)
        c["features"] = dict(config["features"])
        c["features"]["backend"] = "efficientat"
        c["features"]["tap_id"] = tap_id
        c["experiment"] = f"{config['experiment']}_{tap_id}"
        rows.append(run_and_write(c, out / tap_id))
    pd.concat(rows, ignore_index=True).to_csv(out / "metrics.csv", index=False)

