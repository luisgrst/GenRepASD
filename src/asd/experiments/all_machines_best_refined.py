from __future__ import annotations
from .common import run_and_write
from pathlib import Path


def run(config: dict) -> None:
    run_and_write(config, Path(config["outputs"]["dir"]))

