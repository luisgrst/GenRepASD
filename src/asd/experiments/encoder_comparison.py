from __future__ import annotations
from pathlib import Path
import pandas as pd
from .common import run_and_write


def run(config: dict) -> None:
    out = Path(config["outputs"]["dir"])
    rows = []
    for backend_cfg in config["encoders"]:
        c = dict(config)
        c["features"] = dict(backend_cfg)
        c["experiment"] = f"{config['experiment']}_{backend_cfg['backend']}"
        rows.append(run_and_write(c, out / backend_cfg["backend"]))
    pd.concat(rows, ignore_index=True).to_csv(out / "metrics.csv", index=False)

