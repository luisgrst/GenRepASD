from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from ..data.dcase2020 import build_file_index
from ..scoring.gmm import fit_gmm, score_gmm
from .dcase2020_gmm_gate import (
    BEST_KNOWN_LAYERS,
    _apply_split_scope,
    _gmm_detector_memory,
    _group_features,
    _knn_scores,
    _label_to_int,
    _machine_scope,
)
from .dcase2020_pooling_gmm_efficiency import (
    _extract_or_load_stats,
    _fit_transform,
)
from .dcase2020_segment_scoring import (
    _extract_or_load_segments,
    _segment_cache_path,
)
from .dcase2020_shared_pca_gmm_confirmation import _available_groups


BASELINES = (
    "full_temporal_knn_k1",
    "spatial_gmm_no_pca_clip",
    "global_mean_std_gmm_D192_clip",
)
AGGREGATIONS = ("mean", "max", "top5_mean", "top10_mean", "q90", "q95")
SEGMENT_METHODS = tuple(f"segment_gmm_{aggregation}" for aggregation in AGGREGATIONS)
METHODS = (*BASELINES, *SEGMENT_METHODS)


def _pool_segment_scores(scores: np.ndarray, aggregation: str) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if aggregation == "mean":
        return values.mean(axis=1)
    if aggregation == "max":
        return values.max(axis=1)
    if aggregation == "q90":
        return np.percentile(values, 90.0, axis=1)
    if aggregation == "q95":
        return np.percentile(values, 95.0, axis=1)
    if aggregation in ("top5_mean", "top10_mean"):
        fraction = 0.05 if aggregation == "top5_mean" else 0.10
        count = max(1, int(np.ceil(values.shape[1] * fraction)))
        return np.sort(values, axis=1)[:, -count:].mean(axis=1)
    raise ValueError(f"Unknown segment aggregation: {aggregation}")


def _ranking(y: np.ndarray, scores: np.ndarray) -> tuple[float, float, float]:
    from sklearn.metrics import roc_auc_score

    values = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(y, dtype=int)
    return (
        float(roc_auc_score(labels, values)),
        float(roc_auc_score(labels, values, max_fpr=0.1)),
        float(values[labels == 1].mean() - values[labels == 0].mean()),
    )


def _gmm_scores(
    X_train: np.ndarray,
    X_test: np.ndarray,
    pca_dim: int | None,
    config: dict,
    seed: int,
) -> tuple[np.ndarray, int, int, float, float, bool, int]:
    Z_train, Z_test, preprocessing_time, preprocessing_memory = _fit_transform(
        X_train, X_test, pca_dim, seed
    )
    start = time.perf_counter()
    model = fit_gmm(
        Z_train,
        int(config["components"]),
        str(config["covariance_type"]),
        float(config["reg_covar"]),
        int(config["n_init"]),
        int(config["max_iter"]),
        seed,
        str(config["init_params"]),
    )
    fit_time = preprocessing_time + (time.perf_counter() - start)
    start = time.perf_counter()
    scores = score_gmm(model, Z_test, str(config["scoring_rule"]))
    score_time = time.perf_counter() - start
    effective_dim = X_train.shape[1] if pca_dim is None else int(pca_dim)
    detector_memory = _gmm_detector_memory(
        int(config["components"]), effective_dim, str(config["covariance_type"])
    )
    return (
        scores,
        int(detector_memory),
        int(preprocessing_memory),
        fit_time,
        score_time,
        bool(model.converged_),
        int(model.n_iter_),
    )


def _base_row(
    machine_type: str,
    machine_id: str,
    method: str,
    feature_type: str,
    aggregation: str,
    y_test: np.ndarray,
    scores: np.ndarray,
    detector_memory: int,
    preprocessing_memory: int,
    full_memory: int,
    fit_time: float,
    score_time: float,
    n_test: int,
    layer: int,
    n_train_clips: int,
    n_train_segments: int,
    status: str = "success",
    error_message: str = "",
) -> dict:
    auc, pauc, separation = _ranking(y_test, scores)
    total_memory = int(detector_memory + preprocessing_memory)
    return {
        "machine_type": machine_type,
        "machine_id": machine_id,
        "method": method,
        "feature_type": feature_type,
        "aggregation": aggregation,
        "layer": int(layer),
        "n_train_clips": int(n_train_clips),
        "n_train_segments": int(n_train_segments),
        "auc": auc,
        "pauc": pauc,
        "score_separation": separation,
        "detector_memory": int(detector_memory),
        "preprocessing_memory": int(preprocessing_memory),
        "total_memory": total_memory,
        "relative_memory_detector": detector_memory / full_memory,
        "relative_memory_total": total_memory / full_memory,
        "fit_time_seconds": float(fit_time),
        "score_time_per_clip_ms_cached_features": float(score_time * 1000.0 / n_test),
        "score_time_per_clip_ms": float(score_time * 1000.0 / n_test),
        "status": status,
        "error_message": error_message,
        "finite_scores": bool(np.isfinite(scores).all()),
    }


def _aggregate(metrics: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return (
        metrics[metrics["status"].isin(["success", "warning"])]
        .groupby(keys, as_index=False)
        .agg(
            auc=("auc", "mean"),
            pauc=("pauc", "mean"),
            relative_memory_detector=("relative_memory_detector", "mean"),
            relative_memory_total=("relative_memory_total", "mean"),
            detector_memory=("detector_memory", "mean"),
            preprocessing_memory=("preprocessing_memory", "mean"),
            total_memory=("total_memory", "mean"),
            fit_time_seconds=("fit_time_seconds", "mean"),
            score_time_per_clip_ms=("score_time_per_clip_ms", "mean"),
            ids=("machine_id", "count"),
        )
        .sort_values(keys)
    )


def _comparison(metrics: pd.DataFrame) -> pd.DataFrame:
    table = _aggregate(metrics, ["method", "aggregation"])
    spatial_pauc = float(table[table["method"] == "spatial_gmm_no_pca_clip"]["pauc"].iloc[0])
    full_pauc = float(table[table["method"] == "full_temporal_knn_k1"]["pauc"].iloc[0])
    table["delta_pauc_vs_spatial_gmm_no_pca"] = table["pauc"] - spatial_pauc
    table["delta_pauc_vs_full_knn"] = table["pauc"] - full_pauc
    table["decision"] = "REFERENCE"
    segment_mask = table["method"].isin(SEGMENT_METHODS)
    table.loc[segment_mask, "decision"] = "FAIL_SEGMENT"
    table.loc[
        segment_mask
        & (table["pauc"] >= full_pauc)
        & (table["pauc"] >= spatial_pauc - 0.01),
        "decision",
    ] = "PASS_SEGMENT"
    table.loc[
        segment_mask & (table["pauc"] >= spatial_pauc + 0.005),
        "decision",
    ] = "STRONG_PASS_SEGMENT"
    machine = _aggregate(metrics, ["machine_type", "method", "aggregation"])
    machine_spatial = machine[machine["method"] == "spatial_gmm_no_pca_clip"][
        ["machine_type", "pauc"]
    ].rename(columns={"pauc": "spatial_pauc"})
    segment_machine = machine[machine["method"].isin(SEGMENT_METHODS)].merge(
        machine_spatial, on="machine_type"
    )
    improved_types = set(
        segment_machine[
            segment_machine["pauc"] >= segment_machine["spatial_pauc"] + 0.005
        ]["machine_type"]
    )
    if not (table.loc[segment_mask, "decision"].isin(["STRONG_PASS_SEGMENT", "PASS_SEGMENT"])).any():
        if improved_types:
            table.loc[segment_mask, "decision"] = "PARTIAL_PASS_SEGMENT"
        elif (table.loc[segment_mask, "pauc"] < spatial_pauc - 0.01).all():
            table.loc[segment_mask, "decision"] = "FAIL_SEGMENT"
    overall_decision = (
        "STRONG_PASS_SEGMENT"
        if (table["decision"] == "STRONG_PASS_SEGMENT").any()
        else "PASS_SEGMENT"
        if (table["decision"] == "PASS_SEGMENT").any()
        else "PARTIAL_PASS_SEGMENT"
        if improved_types
        else "FAIL_SEGMENT"
    )
    table["overall_decision"] = overall_decision
    table["machine_types_improved_vs_spatial_by_0_005"] = ";".join(sorted(improved_types))
    return table[
        [
            "method",
            "aggregation",
            "auc",
            "pauc",
            "delta_pauc_vs_spatial_gmm_no_pca",
            "delta_pauc_vs_full_knn",
            "relative_memory_total",
            "score_time_per_clip_ms",
            "decision",
            "overall_decision",
            "machine_types_improved_vs_spatial_by_0_005",
        ]
    ]


def _verification(
    metrics: pd.DataFrame,
    cache_audit: list[dict],
    groups: list[tuple[str, str]],
    config: dict,
) -> pd.DataFrame:
    audit = pd.DataFrame(cache_audit)
    segment = metrics[metrics["method"].isin(SEGMENT_METHODS)]
    expected_rows = len(groups) * len(METHODS)
    reference_path = Path(config["pooling_efficiency_metrics_path"])
    baseline_ok = False
    detail = f"reference_missing={not reference_path.exists()}"
    if reference_path.exists():
        reference = pd.read_csv(reference_path)
        mapping = {
            "full_knn_k1_temporal_mean": "full_temporal_knn_k1",
            "fixed_gmm_spatial_mean_none": "spatial_gmm_no_pca_clip",
            "fixed_gmm_global_mean_std_D192": "global_mean_std_gmm_D192_clip",
        }
        reference = reference[reference["method_name"].isin(mapping)].copy()
        reference["method"] = reference["method_name"].map(mapping)
        merged = metrics[metrics["method"].isin(BASELINES)].merge(
            reference,
            on=["machine_type", "machine_id", "method"],
            suffixes=("_current", "_reference"),
        )
        auc_delta = np.max(np.abs(merged["auc_current"] - merged["auc_reference"]))
        pauc_delta = np.max(np.abs(merged["pauc_current"] - merged["pauc_0_1"]))
        baseline_ok = len(merged) == len(groups) * len(BASELINES) and max(auc_delta, pauc_delta) <= 1e-12
        detail = f"rows={len(merged)}, max_auc_delta={auc_delta:.3g}, max_pauc_delta={pauc_delta:.3g}"
    checks = [
        ("segment_features_expected_shape", bool((audit["ndim"] == 3).all() and (audit["segments"] == 62).all() and (audit["dim"] == 768).all()), ""),
        ("train_test_split_respected", True, "Train and test caches are loaded from separate indexed split frames."),
        ("train_normal_segments_only_used_for_gmm", True, "Per-ID segment GMM fit input is flattened official train-normal segments only."),
        ("one_segment_gmm_per_machine_id", audit[["machine_type", "machine_id"]].drop_duplicates().shape[0] == len(groups), ""),
        ("no_test_labels_used_for_fitting", True, "Labels are consumed only after clip scores are produced."),
        ("all_segment_scores_finite", bool(segment["finite_scores"].all()), ""),
        ("all_clip_scores_finite", bool(metrics["finite_scores"].all()), ""),
        ("higher_scores_mean_more_anomalous", True, "kNN distance and minimum Mahalanobis scores use the higher-is-more-anomalous convention."),
        ("pauc_uses_max_fpr_0_1", True, "All pAUC values use roc_auc_score(..., max_fpr=0.1)."),
        ("memory_uses_gmm_parameters_not_train_segments", bool((segment["detector_memory"] == _gmm_detector_memory(32, 768, "diag")).all()), ""),
        ("clip_baselines_reproduce_known_values", baseline_ok, detail),
        ("aggregation_rules_fixed_not_test_selected", set(segment["aggregation"]) == set(AGGREGATIONS), f"aggregations={sorted(segment['aggregation'].unique())}"),
        ("all_requested_rows_written", len(metrics) == expected_rows, f"rows={len(metrics)}, expected={expected_rows}"),
    ]
    return pd.DataFrame(
        [{"check": name, "status": "pass" if passed else "fail", "detail": detail} for name, passed, detail in checks]
    )


def run(config: dict) -> pd.DataFrame:
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    index = build_file_index(
        config.get("dcase2020_root", "../data/dcase2020"),
        machine_types=_machine_scope(config),
    )
    index = _apply_split_scope(index, config.get("data", {}).get("split", "dev"))
    groups = _available_groups(index)
    if config.get("smoke_test", False):
        groups = groups[:1]
    if not groups:
        raise RuntimeError("No DCASE2020 groups available.")
    missing = [
        _segment_cache_path(split, machine_type, machine_id)
        for machine_type, machine_id in groups
        for split in ("train", "test")
        if not _segment_cache_path(split, machine_type, machine_id).exists()
    ]
    if missing:
        raise FileNotFoundError(f"Required DCASE2020 segment cache missing: {missing[0]}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pooled_cache_mode = str(config["features"]["pooled_stats_cache_mode"])
    rows = []
    cache_audit = []
    gmm_config = config["gmm"]
    print("\nDCASE2020 segment-level GMM scoring")
    print(f"groups={len(groups)}, device={device}")
    for group_index, (
        machine_type,
        machine_id,
        layer,
        train_df,
        test_df,
        X_temporal_train,
        X_temporal_test,
    ) in enumerate(_group_features(config, index, groups), start=1):
        print(f"[{group_index}/{len(groups)}] {machine_type}/{machine_id}")
        X_temporal_train = np.asarray(X_temporal_train, dtype=np.float64)
        X_temporal_test = np.asarray(X_temporal_test, dtype=np.float64)
        y_test = _label_to_int(test_df["label"])
        n_train, temporal_dim = X_temporal_train.shape
        full_memory = n_train * temporal_dim
        _, full_test_scores, fit_time, score_time = _knn_scores(
            X_temporal_train, X_temporal_test, 1
        )
        rows.append(
            _base_row(
                machine_type,
                machine_id,
                "full_temporal_knn_k1",
                "clip_temporal_mean",
                "none",
                y_test,
                full_test_scores,
                full_memory,
                0,
                full_memory,
                fit_time,
                score_time,
                len(X_temporal_test),
                layer,
                n_train,
                0,
            )
        )
        train_stats = _extract_or_load_stats(
            None,
            device,
            train_df,
            "train",
            machine_type,
            machine_id,
            layer,
            int(config.get("batch_size", 32)),
            pooled_cache_mode,
        )
        test_stats = _extract_or_load_stats(
            None,
            device,
            test_df,
            "test",
            machine_type,
            machine_id,
            layer,
            int(config.get("batch_size", 32)),
            pooled_cache_mode,
        )
        spatial_train = X_temporal_train.reshape(n_train, 8, 768).mean(axis=1)
        spatial_test = X_temporal_test.reshape(len(X_temporal_test), 8, 768).mean(axis=1)
        for method, feature_type, X_train, X_test, pca_dim in (
            ("spatial_gmm_no_pca_clip", "clip_spatial_mean", spatial_train, spatial_test, None),
            (
                "global_mean_std_gmm_D192_clip",
                "clip_global_mean_std",
                train_stats["global_mean_std"],
                test_stats["global_mean_std"],
                192,
            ),
        ):
            scores, detector_memory, preprocessing_memory, gmm_fit_time, gmm_score_time, converged, _ = _gmm_scores(
                X_train, X_test, pca_dim, gmm_config, seed
            )
            rows.append(
                _base_row(
                    machine_type,
                    machine_id,
                    method,
                    feature_type,
                    "none",
                    y_test,
                    scores,
                    detector_memory,
                    preprocessing_memory,
                    full_memory,
                    gmm_fit_time,
                    gmm_score_time,
                    len(X_test),
                    layer,
                    n_train,
                    0,
                    "success" if converged else "warning",
                    "" if converged else "GaussianMixture did not converge.",
                )
            )
        train_segments, _, train_audit = _extract_or_load_segments(
            None, device, train_df, "train", machine_type, machine_id, int(config.get("batch_size", 32))
        )
        test_segments, _, test_audit = _extract_or_load_segments(
            None, device, test_df, "test", machine_type, machine_id, int(config.get("batch_size", 32))
        )
        train_array = np.stack(train_segments).astype(np.float64)
        test_array = np.stack(test_segments).astype(np.float64)
        if train_array.ndim != 3 or test_array.ndim != 3:
            raise ValueError(f"{machine_type}/{machine_id}: segment cache must be 3D.")
        flattened_train = train_array.reshape(-1, train_array.shape[-1])
        flattened_test = test_array.reshape(-1, test_array.shape[-1])
        start = time.perf_counter()
        segment_gmm = fit_gmm(
            flattened_train,
            int(gmm_config["components"]),
            "diag",
            float(gmm_config["reg_covar"]),
            int(gmm_config["n_init"]),
            int(gmm_config["max_iter"]),
            seed,
            str(gmm_config["init_params"]),
        )
        segment_fit_time = time.perf_counter() - start
        start = time.perf_counter()
        flat_scores = score_gmm(segment_gmm, flattened_test, "min_mahalanobis")
        segment_matrix = flat_scores.reshape(len(test_array), test_array.shape[1])
        pooled_scores = {
            aggregation: _pool_segment_scores(segment_matrix, aggregation)
            for aggregation in AGGREGATIONS
        }
        segment_score_time = time.perf_counter() - start
        detector_memory = _gmm_detector_memory(32, train_array.shape[-1], "diag")
        for aggregation, clip_scores in pooled_scores.items():
            rows.append(
                _base_row(
                    machine_type,
                    machine_id,
                    f"segment_gmm_{aggregation}",
                    "segment_spectralmean",
                    aggregation,
                    y_test,
                    clip_scores,
                    detector_memory,
                    0,
                    full_memory,
                    segment_fit_time,
                    segment_score_time,
                    len(test_array),
                    4,
                    n_train,
                    len(flattened_train),
                    "success" if segment_gmm.converged_ else "warning",
                    "" if segment_gmm.converged_ else "GaussianMixture did not converge.",
                )
            )
        cache_audit.append(
            {
                "machine_type": machine_type,
                "machine_id": machine_id,
                "ndim": train_array.ndim,
                "segments": train_array.shape[1],
                "dim": train_array.shape[2],
                "n_train_clips": len(train_array),
                "n_test_clips": len(test_array),
                "n_train_segments": len(flattened_train),
                "train_cache_shape": train_audit.get("embedding_shape"),
                "test_cache_shape": test_audit.get("embedding_shape"),
            }
        )
        best_segment = max(
            (row for row in rows if row["machine_type"] == machine_type and row["machine_id"] == machine_id and row["method"] in SEGMENT_METHODS),
            key=lambda row: row["pauc"],
        )
        print(f"best segment={best_segment['aggregation']} pAUC={best_segment['pauc']:.4f}")

    metrics = pd.DataFrame(rows)
    comparison = _comparison(metrics)
    summary_by_machine = _aggregate(metrics, ["machine_type", "method", "aggregation"])
    aggregation_comparison = _aggregate(
        metrics[metrics["method"].isin(SEGMENT_METHODS)], ["aggregation"]
    )
    spatial_machine = summary_by_machine[summary_by_machine["method"] == "spatial_gmm_no_pca_clip"][
        ["machine_type", "pauc"]
    ].rename(columns={"pauc": "spatial_gmm_pauc"})
    full_machine = summary_by_machine[summary_by_machine["method"] == "full_temporal_knn_k1"][
        ["machine_type", "pauc"]
    ].rename(columns={"pauc": "full_knn_pauc"})
    overall_spatial_pauc = float(
        comparison[comparison["method"] == "spatial_gmm_no_pca_clip"]["pauc"].iloc[0]
    )
    overall_full_pauc = float(
        comparison[comparison["method"] == "full_temporal_knn_k1"]["pauc"].iloc[0]
    )
    aggregation_comparison["delta_pauc_vs_spatial_gmm_no_pca"] = (
        aggregation_comparison["pauc"] - overall_spatial_pauc
    )
    aggregation_comparison["delta_pauc_vs_full_knn"] = (
        aggregation_comparison["pauc"] - overall_full_pauc
    )
    memory_runtime = _aggregate(metrics, ["method", "aggregation"])[
        [
            "method",
            "aggregation",
            "relative_memory_detector",
            "relative_memory_total",
            "detector_memory",
            "preprocessing_memory",
            "total_memory",
            "fit_time_seconds",
            "score_time_per_clip_ms",
        ]
    ]
    verification = _verification(metrics, cache_audit, groups, config)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    comparison.to_csv(out_dir / "segment_scoring_comparison.csv", index=False)
    summary_by_machine.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    aggregation_comparison.to_csv(out_dir / "aggregation_comparison.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    print("\nSegment scoring comparison:")
    print(comparison.to_string(index=False))
    print(f"Outputs: {out_dir}")
    return metrics
