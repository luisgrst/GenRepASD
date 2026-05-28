from __future__ import annotations

import argparse
from pathlib import Path
import sys
import yaml
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from asd.experiments.registry import get_experiment
from asd.utils.config import load_yaml
from asd.utils.random import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--machine", default=None)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(int(cfg.get("seed", 0)))
    if args.machine:
        cfg["_machine_override"] = args.machine
    if args.smoke_test:
        out_dir = Path("results/refactor_check/smoke") / cfg["experiment"]
        cfg["outputs"]["dir"] = str(out_dir)
        cfg["smoke_test"] = True
        if "source_count" in cfg.get("memory", {}) and cfg["memory"]["source_count"] not in ("all", "official"):
            cfg["memory"]["source_count"] = min(int(cfg["memory"]["source_count"]), 100)
    fn = get_experiment(cfg["experiment"])
    print(yaml.safe_dump(cfg, sort_keys=False))
    fn(cfg)
    out_metrics = Path(cfg["outputs"]["dir"]) / "metrics.csv"
    if out_metrics.exists():
        df = pd.read_csv(out_metrics)
        print("\nRefactor summary:")
        print(df.head(20).to_string(index=False))
    print(f"Completed: {cfg['experiment']}")
    print(f"Outputs: {cfg['outputs']['dir']}")


if __name__ == "__main__":
    main()
