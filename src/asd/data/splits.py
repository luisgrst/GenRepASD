from __future__ import annotations


def machine_names(dataset: dict, split_name: str = "test") -> list[str]:
    return sorted(set(dataset[split_name]["machine_names"]))

