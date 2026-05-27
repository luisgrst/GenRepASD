from __future__ import annotations
from pathlib import Path
from .common import run_and_write


def run(config: dict) -> None:
    out = Path(config["outputs"]["dir"])
    run_and_write(config, out)

