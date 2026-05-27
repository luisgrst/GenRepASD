from __future__ import annotations

import argparse
import pickle
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("path")
    args = p.parse_args()
    obj = pickle.load(Path(args.path).open("rb"))
    print(type(obj))
    if isinstance(obj, dict):
        print(obj.keys())
        if "embeddings" in obj:
            print("embeddings:", obj["embeddings"].shape)
    elif hasattr(obj, "shape"):
        print(obj.shape)


if __name__ == "__main__":
    main()

