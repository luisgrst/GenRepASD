from __future__ import annotations

from . import (
    all_machines_best_refined,
    baseline_beats_knn,
    dcase2020_hardness_percentile,
    dcase2020_fixed_scorer_confirmation,
    dcase2020_final_comparison,
    dcase2020_final_gmm_threshold_comparison,
    dcase2020_gmm_gate,
    dcase2020_gmm_pca_dim_sweep,
    dcase2020_memory_retention,
    dcase2020_pooled_memory,
    dcase2020_pooling_gmm_efficiency,
    dcase2020_prototype_radius_viability,
    dcase2020_scoring_pooling,
    dcase2020_segment_scoring,
    dcase2020_segment_gmm_scoring,
    dcase2020_shared_pca_gmm_confirmation,
    dcase2020_single_domain,
    dcase2020_supported_hard,
    dcase2020_threshold_stability,
    dcase2023_gmm_materialized_memmixup_gate,
    dcase2023_analytic_gaussian_memmixup,
    dcase2023_analytic_gaussian_memmixup_refinement,
    dcase2023_hybrid_score_calibration,
    dcase2023_target_gmm_train_only_selection,
    efficientat_tap_sweep,
    encoder_comparison,
    hard_normal_oracle,
    layer_sweep_refined,
    representation_audit,
)


REGISTRY = {
    "baseline_beats_knn": baseline_beats_knn.run,
    "dcase2020_full_knn_genrep_baseline": dcase2020_single_domain.run,
    "dcase2020_memory_retention": dcase2020_memory_retention.run,
    "dcase2020_hardness_percentile": dcase2020_hardness_percentile.run,
    "dcase2020_supported_hard": dcase2020_supported_hard.run,
    "dcase2020_pooled_memory": dcase2020_pooled_memory.run,
    "dcase2020_scoring_pooling": dcase2020_scoring_pooling.run,
    "dcase2020_fixed_scorer_confirmation": dcase2020_fixed_scorer_confirmation.run,
    "dcase2020_final_comparison": dcase2020_final_comparison.run,
    "dcase2020_final_gmm_threshold_comparison": dcase2020_final_gmm_threshold_comparison.run,
    "dcase2020_gmm_gate": dcase2020_gmm_gate.run,
    "dcase2020_gmm_gate_pca_preservation": dcase2020_gmm_gate.run_pca_preservation,
    "dcase2020_gmm_gate_full_narrow": dcase2020_gmm_gate.run_full_narrow,
    "dcase2020_gmm_fixed_confirmation": dcase2020_gmm_gate.run_fixed_confirmation,
    "dcase2020_gmm_pca_dim_sweep": dcase2020_gmm_pca_dim_sweep.run,
    "dcase2020_pooling_gmm_efficiency": dcase2020_pooling_gmm_efficiency.run,
    "dcase2020_shared_pca_gmm_confirmation": dcase2020_shared_pca_gmm_confirmation.run,
    "dcase2020_prototype_radius_viability": dcase2020_prototype_radius_viability.run,
    "dcase2020_segment_scoring": dcase2020_segment_scoring.run,
    "dcase2020_segment_gmm_scoring": dcase2020_segment_gmm_scoring.run,
    "dcase2020_threshold_stability": dcase2020_threshold_stability.run,
    "dcase2023_gmm_materialized_memmixup_gate": dcase2023_gmm_materialized_memmixup_gate.run,
    "dcase2023_analytic_gaussian_memmixup": dcase2023_analytic_gaussian_memmixup.run,
    "dcase2023_analytic_gaussian_memmixup_refinement": dcase2023_analytic_gaussian_memmixup_refinement.run,
    "dcase2023_hybrid_score_calibration": dcase2023_hybrid_score_calibration.run,
    "dcase2023_target_gmm_train_only_selection": dcase2023_target_gmm_train_only_selection.run,
    "dcase2020_toycar_scout": lambda cfg: _run_dcase2020_scout(cfg),
    "dcase2020_toycar_beats_hardnormals": lambda cfg: _run_dcase2020_beats_hardnormals(cfg),
    "dcase2020_all_machines_scout": lambda cfg: _run_dcase2020_all_scout(cfg),
    "dcase2020_all_machines_beats_hardnormals": lambda cfg: _run_dcase2020_all_beats_hardnormals(cfg),
    "representation_audit": representation_audit.run,
    "hard_normal_oracle": hard_normal_oracle.run,
    "all_machines_best_refined": all_machines_best_refined.run,
    "layer_sweep_refined": layer_sweep_refined.run,
    "encoder_comparison": encoder_comparison.run,
    "efficientat_tap_sweep": efficientat_tap_sweep.run,
}


def _run_dcase2020_scout(cfg: dict):
    from . import dcase2020_toycar

    return dcase2020_toycar.run_scout(
        cfg.get("dcase2020_root", "../data/dcase2020"),
        machine_types=["ToyCar"],
        output_prefix="dcase2020_toycar",
    )


def _run_dcase2020_beats_hardnormals(cfg: dict):
    from . import dcase2020_toycar

    return dcase2020_toycar.run_beats_hardnormals(
        cfg.get("dcase2020_root", "../data/dcase2020"),
        cfg.get("pretrained_model_dir", "../pretrained/beats"),
        seed=int(cfg.get("seed", 0)),
        batch_size=int(cfg.get("batch_size", 32)),
        smoke_test=bool(cfg.get("smoke_test", False)),
        machine_types=["ToyCar"],
        output_prefix="dcase2020_toycar",
    )


def _run_dcase2020_all_scout(cfg: dict):
    from . import dcase2020_toycar

    return dcase2020_toycar.run_scout(
        cfg.get("dcase2020_root", "../data/dcase2020"),
        machine_types=None,
        output_prefix="dcase2020_all_machines",
    )


def _run_dcase2020_all_beats_hardnormals(cfg: dict):
    from . import dcase2020_toycar

    return dcase2020_toycar.run_beats_hardnormals(
        cfg.get("dcase2020_root", "../data/dcase2020"),
        cfg.get("pretrained_model_dir", "../pretrained/beats"),
        seed=int(cfg.get("seed", 0)),
        batch_size=int(cfg.get("batch_size", 32)),
        smoke_test=bool(cfg.get("smoke_test", False)),
        machine_types=None,
        output_prefix="dcase2020_all_machines",
    )


def get_experiment(name: str):
    if name not in REGISTRY:
        raise KeyError(f"Unknown experiment: {name}")
    return REGISTRY[name]
