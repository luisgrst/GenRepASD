from __future__ import annotations
from pathlib import Path
import pandas as pd
from asd.scoring.linear_probe import LinearProbeDiagnostic
from asd.data.dcase2023 import load_dcase2023_splits
from asd.data.file_index import split_to_frame
from asd.features.beats import BEATsExtractor
from asd.metrics.ranking import ranking_metrics
from .common import run_and_write


def run(config: dict) -> None:
    out = Path(config["outputs"]["dir"])
    metrics = []
    for layer in config["features"].get("layers", [3, 4, 5, 6]):
        c = dict(config)
        c["features"] = dict(config["features"])
        c["features"]["layer"] = int(layer)
        c["experiment"] = f"{config['experiment']}_layer{layer}"
        m = run_and_write(c, out / f"layer_{layer}")
        metrics.append(m.assign(diagnostic="knn"))
        ds = load_dcase2023_splits(train_split="add")
        df = split_to_frame(ds["test"])
        X = BEATsExtractor(layer=int(layer)).load_machine_split("test", "grinder")
        y = df[df["machine"] == "grinder"]["label"].to_numpy()
        lp = LinearProbeDiagnostic()
        s = lp.score(X, y)
        metrics.append(pd.DataFrame([{"machine": "grinder", "variant": f"linear_probe_layer{layer}", **ranking_metrics(y, s)}]))
    pd.concat(metrics, ignore_index=True).to_csv(out / "metrics.csv", index=False)

