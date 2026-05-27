from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    args = p.parse_args()
    d = Path(args.dir)
    metrics = sorted(d.rglob("metrics.csv"))
    if not metrics:
        print("No metrics.csv found")
        return
    dfs = [pd.read_csv(m).assign(_file=str(m)) for m in metrics]
    df = pd.concat(dfs, ignore_index=True)
    print(df.head(50).to_string(index=False))


if __name__ == "__main__":
    main()

