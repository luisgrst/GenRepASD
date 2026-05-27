from __future__ import annotations

from . import (
    all_machines_best_refined,
    baseline_beats_knn,
    efficientat_tap_sweep,
    encoder_comparison,
    hard_normal_oracle,
    layer_sweep_refined,
    representation_audit,
)


REGISTRY = {
    "baseline_beats_knn": baseline_beats_knn.run,
    "representation_audit": representation_audit.run,
    "hard_normal_oracle": hard_normal_oracle.run,
    "all_machines_best_refined": all_machines_best_refined.run,
    "layer_sweep_refined": layer_sweep_refined.run,
    "encoder_comparison": encoder_comparison.run,
    "efficientat_tap_sweep": efficientat_tap_sweep.run,
}


def get_experiment(name: str):
    if name not in REGISTRY:
        raise KeyError(f"Unknown experiment: {name}")
    return REGISTRY[name]

