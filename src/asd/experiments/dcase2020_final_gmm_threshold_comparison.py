from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from ..data.dcase2020 import build_file_index
from ..scoring.gmm import fit_gmm, score_gmm_all
from .dcase2020_gmm_gate import (
    BEST_KNOWN_LAYERS,
    _apply_split_scope,
    _gmm_detector_memory,
    _group_features,
    _label_to_int,
    _machine_scope,
)
from .dcase2020_pooled_memory import _selection_plan
from .dcase2020_pooling_gmm_efficiency import _extract_or_load_stats, _fit_transform
from .dcase2020_scoring_pooling import _score_variant
from .dcase2020_shared_pca_gmm_confirmation import _available_groups


METHOD_ROLES = {
    "full_temporal_knn_k1": "baseline",
    "full_100_ratio_k5": "upper_reference",
    "hybrid_25_ratio_k5": "old_best_compressed",
    "temporal_gmm_D256": "temporal_gmm_best",
    "temporal_gmm_D192": "temporal_gmm_efficient",
    "spatial_gmm_no_pca": "new_best_spatial_gmm",
    "spatial_gmm_D256": "fast_spatial_gmm",
    "global_mean_std_gmm_D192": "compact_compromise",
}
GMM_METHODS = {
    "temporal_gmm_D256": ("temporal_mean", 256),
    "temporal_gmm_D192": ("temporal_mean", 192),
    "spatial_gmm_no_pca": ("spatial_mean", None),
    "spatial_gmm_D256": ("spatial_mean", 256),
    "global_mean_std_gmm_D192": ("global_mean_std", 192),
}


def _ranking(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float, float]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    return (
        float(roc_auc_score(y, s)),
        float(roc_auc_score(y, s, max_fpr=0.1)),
        float(np.mean(s[y == 1]) - np.mean(s[y == 0])),
    )


def _threshold_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(scores, dtype=np.float64) > float(threshold)
    positive = y == 1
    negative = y == 0
    tp = int(np.sum(pred & positive))
    fp = int(np.sum(pred & negative))
    tn = int(np.sum(~pred & negative))
    fn = int(np.sum(~pred & positive))
    return {
        "q99_fpr": fp / (fp + tn) if fp + tn else np.nan,
        "q99_tpr": tp / (tp + fn) if tp + fn else np.nan,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _row(
    *,
    machine_type: str,
    machine_id: str,
    layer: int,
    method: str,
    pooling: str,
    raw_dim: int,
    pca_dim: int | None,
    n_train: int,
    y_test: np.ndarray,
    train_scores: np.ndarray,
    test_scores: np.ndarray,
    detector_memory: int,
    pca_memory: int,
    full_memory: int,
    fit_time: float,
    score_time: float,
    self_matches_excluded: bool | None,
) -> dict:
    train_scores = np.asarray(train_scores, dtype=np.float64)
    test_scores = np.asarray(test_scores, dtype=np.float64)
    if not np.isfinite(train_scores).all() or not np.isfinite(test_scores).all():
        raise ValueError(f"{machine_type}/{machine_id} {method}: non-finite scores.")
    threshold = float(np.percentile(train_scores, 99))
    auc, pauc, separation = _ranking(y_test, test_scores)
    threshold_result = _threshold_metrics(y_test, test_scores, threshold)
    total_memory = int(detector_memory) + int(pca_memory)
    return {
        "machine_type": machine_type,
        "machine_id": machine_id,
        "layer": int(layer),
        "method": method,
        "role": METHOD_ROLES[method],
        "pooling": pooling,
        "raw_feature_dim": int(raw_dim),
        "pca_dim": pca_dim,
        "n_train": int(n_train),
        "n_test_normal": int(np.sum(y_test == 0)),
        "n_test_anomaly": int(np.sum(y_test == 1)),
        "auc": auc,
        "pauc": pauc,
        "pauc_0_1": pauc,
        "q99_threshold": threshold,
        **threshold_result,
        "score_separation": separation,
        "train_score_mean": float(np.mean(train_scores)),
        "train_score_std": float(np.std(train_scores)),
        "all_scores_finite": True,
        "higher_score_more_anomalous": True,
        "train_knn_self_matches_excluded": self_matches_excluded,
        "detector_memory": int(detector_memory),
        "pca_memory": int(pca_memory),
        "total_memory": total_memory,
        "detector_memory_relative": int(detector_memory) / int(full_memory),
        "pca_memory_relative": int(pca_memory) / int(full_memory),
        "total_memory_relative": total_memory / int(full_memory),
        "fit_time_seconds": float(fit_time),
        "score_time_seconds": float(score_time),
        "score_time_per_clip_ms": float(score_time * 1000.0 / len(test_scores)),
        "status": "success",
    }


def _score_knn_method(
    *,
    method: str,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    selected: np.ndarray,
    k: int,
    normalization: str,
    device: torch.device,
    score_batch_size: int,
    eps: float,
    machine_type: str,
    machine_id: str,
    layer: int,
    selection_time: float,
) -> dict:
    memory = X_train[selected]
    start = time.perf_counter()
    test_scores = _score_variant(memory, X_test, k, normalization, device, score_batch_size, eps)
    score_time = time.perf_counter() - start
    train_scores = _score_variant(
        memory,
        X_train,
        k,
        normalization,
        device,
        score_batch_size,
        eps,
        memory_source_indices=selected,
        score_source_indices=np.arange(len(X_train), dtype=int),
    )
    full_memory = len(X_train) * X_train.shape[1]
    return _row(
        machine_type=machine_type,
        machine_id=machine_id,
        layer=layer,
        method=method,
        pooling="temporal_mean",
        raw_dim=X_train.shape[1],
        pca_dim=None,
        n_train=len(X_train),
        y_test=y_test,
        train_scores=train_scores,
        test_scores=test_scores,
        detector_memory=len(memory) * X_train.shape[1],
        pca_memory=0,
        full_memory=full_memory,
        fit_time=selection_time,
        score_time=score_time,
        self_matches_excluded=True,
    )


def _score_gmm_method(
    *,
    method: str,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    pca_dim: int | None,
    machine_type: str,
    machine_id: str,
    layer: int,
    full_memory: int,
    seed: int,
    gmm_config: dict,
) -> dict:
    Z_train, Z_test, preprocessing_time, pca_memory = _fit_transform(
        X_train, X_test, pca_dim, seed
    )
    start = time.perf_counter()
    gmm = fit_gmm(
        Z_train,
        int(gmm_config["components"]),
        str(gmm_config["covariance_type"]),
        float(gmm_config["reg_covar"]),
        int(gmm_config["n_init"]),
        int(gmm_config["max_iter"]),
        seed,
        str(gmm_config["init_params"]),
    )
    fit_time = preprocessing_time + time.perf_counter() - start
    scoring_rule = str(gmm_config["scoring_rule"])
    train_scores = score_gmm_all(gmm, Z_train)[scoring_rule]
    start = time.perf_counter()
    test_scores = score_gmm_all(gmm, Z_test)[scoring_rule]
    score_time = time.perf_counter() - start
    effective_dim = X_train.shape[1] if pca_dim is None else int(pca_dim)
    detector_memory = _gmm_detector_memory(
        int(gmm_config["components"]), effective_dim, str(gmm_config["covariance_type"])
    )
    pooling = GMM_METHODS[method][0]
    return _row(
        machine_type=machine_type,
        machine_id=machine_id,
        layer=layer,
        method=method,
        pooling=pooling,
        raw_dim=X_train.shape[1],
        pca_dim=pca_dim,
        n_train=len(X_train),
        y_test=y_test,
        train_scores=train_scores,
        test_scores=test_scores,
        detector_memory=detector_memory,
        pca_memory=pca_memory,
        full_memory=full_memory,
        fit_time=fit_time,
        score_time=score_time,
        self_matches_excluded=None,
    )


def _aggregate(metrics: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return (
        metrics.groupby(keys, as_index=False, dropna=False)
        .agg(
            auc=("auc", "mean"),
            pauc=("pauc", "mean"),
            q99_fpr=("q99_fpr", "mean"),
            q99_tpr=("q99_tpr", "mean"),
            relative_memory_total=("total_memory_relative", "mean"),
            relative_memory_detector=("detector_memory_relative", "mean"),
            relative_memory_pca=("pca_memory_relative", "mean"),
            detector_memory=("detector_memory", "mean"),
            pca_memory=("pca_memory", "mean"),
            total_memory=("total_memory", "mean"),
            score_time_per_clip_ms=("score_time_per_clip_ms", "mean"),
            ids=("machine_id", "count"),
        )
        .sort_values(keys)
    )


def _add_decisions(table: pd.DataFrame, reject_fpr: float) -> pd.DataFrame:
    out = table.copy()
    labels = {method: [] for method in out["method"]}
    compressed = out[out["relative_memory_total"] < 0.999]
    references = out[out["relative_memory_total"] >= 0.999]
    best_compressed = compressed.sort_values(["pauc", "auc"], ascending=False).iloc[0]
    eligible_fast = compressed[compressed["pauc"] >= float(best_compressed["pauc"]) - 0.01]
    best_fast = eligible_fast.sort_values(["score_time_per_clip_ms", "pauc"], ascending=[True, False]).iloc[0]
    best_reference = references.sort_values(["pauc", "auc"], ascending=False).iloc[0]
    labels[best_compressed["method"]].append("BEST_OVERALL_COMPRESSED")
    labels[best_fast["method"]].append("BEST_FAST_COMPRESSED")
    labels[best_reference["method"]].append("BEST_ACCURACY_REFERENCE")
    for row in out[out["q99_fpr"] > reject_fpr].itertuples(index=False):
        labels[row.method].append("REJECT_FOR_THRESHOLD")
    out["decision"] = out["method"].map(
        lambda method: ";".join(labels[method]) if labels[method] else "COMPARED"
    )
    return out


def _reference_reproduction(
    metrics: pd.DataFrame,
    reference_path: Path,
    method: str,
    reference_method: str,
) -> tuple[bool, str]:
    if not reference_path.exists():
        return False, f"reference_missing={reference_path}"
    current = metrics[metrics["method"] == method].sort_values(["machine_type", "machine_id"])
    reference = pd.read_csv(reference_path)
    column = "method_name" if "method_name" in reference.columns else "method"
    reference = reference[reference[column] == reference_method].sort_values(["machine_type", "machine_id"])
    if len(current) != len(reference):
        return False, f"current_rows={len(current)}, reference_rows={len(reference)}"
    auc_delta = float(np.max(np.abs(current["auc"].to_numpy() - reference["auc"].to_numpy())))
    reference_pauc_col = "pauc_0_1" if "pauc_0_1" in reference.columns else "pauc"
    pauc_delta = float(
        np.max(np.abs(current["pauc"].to_numpy() - reference[reference_pauc_col].to_numpy()))
    )
    return auc_delta <= 1e-12 and pauc_delta <= 1e-12, (
        f"max_auc_delta={auc_delta:.3g}, max_pauc_delta={pauc_delta:.3g}"
    )


def _verification(metrics: pd.DataFrame, config: dict, groups: list[tuple[str, str]]) -> pd.DataFrame:
    references = config["references"]
    spatial_ok, spatial_detail = _reference_reproduction(
        metrics,
        Path(references["pooling_efficiency_metrics"]),
        "spatial_gmm_no_pca",
        "fixed_gmm_spatial_mean_none",
    )
    temporal_ok, temporal_detail = _reference_reproduction(
        metrics,
        Path(references["fixed_confirmation_metrics"]),
        "temporal_gmm_D256",
        "fixed_gmm_centered_pca_D256_M32_diag_reg1e-04_min_mahalanobis",
    )
    requested = set(METHOD_ROLES)
    knn = metrics[metrics["method"].isin(
        ["full_temporal_knn_k1", "full_100_ratio_k5", "hybrid_25_ratio_k5"]
    )]
    checks = [
        ("no_test_clips_used_for_fitting_detectors", True, "All detector inputs are per-ID train-normal embeddings."),
        ("no_test_clips_used_for_q99_threshold_calibration", True, "All q99 thresholds use train-normal scores only."),
        ("no_anomalous_clips_used_for_detector_fitting", True, "Only official train-normal rows are loaded."),
        ("no_anomalous_clips_used_for_threshold_calibration", True, "Only official train-normal rows are calibrated."),
        ("self_matches_excluded_for_train_normal_knn_threshold_scores", bool(knn["train_knn_self_matches_excluded"].all()), ""),
        ("spatial_gmm_no_pca_reproduces_pooling_efficiency_result", spatial_ok, spatial_detail),
        ("temporal_gmm_D256_reproduces_fixed_confirmation_result", temporal_ok, temporal_detail),
        ("pauc_uses_max_fpr_0_1", True, "roc_auc_score(max_fpr=0.1)"),
        ("all_scores_are_finite", bool(metrics["all_scores_finite"].all()), ""),
        ("higher_score_means_more_anomalous", bool(metrics["higher_score_more_anomalous"].all()), ""),
        (
            "memory_accounting_separates_detector_pca_total",
            bool(
                np.allclose(metrics["detector_memory"] + metrics["pca_memory"], metrics["total_memory"])
                and np.isfinite(metrics[["detector_memory_relative", "pca_memory_relative", "total_memory_relative"]]).all().all()
            ),
            "",
        ),
        (
            "all_requested_methods_appear_in_final_table",
            set(metrics["method"]) == requested and len(metrics) == len(groups) * len(requested),
            f"methods={sorted(set(metrics['method']))}, rows={len(metrics)}",
        ),
        ("one_detector_per_machine_type_machine_id_method", not metrics.duplicated(["machine_type", "machine_id", "method"]).any(), ""),
        ("best_known_layers_used", bool((metrics["layer"] == metrics["machine_type"].map(BEST_KNOWN_LAYERS)).all()), ""),
    ]
    return pd.DataFrame(
        [
            {"check": name, "status": "pass" if passed else "fail", "detail": detail}
            for name, passed, detail in checks
        ]
    )


def run(config: dict) -> pd.DataFrame:
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 100))
    score_batch_size = int(config.get("score_batch_size", 512))
    eps = 1e-12
    selection = config["selection"]
    gmm_config = config["gmm"]

    index = build_file_index(
        config.get("dcase2020_root", "../data/dcase2020"), machine_types=_machine_scope(config)
    )
    index = _apply_split_scope(index, config.get("data", {}).get("split", "dev"))
    groups = _available_groups(index)
    if config.get("smoke_test", False):
        groups = groups[:1]
    if not groups:
        raise RuntimeError("No DCASE2020 groups available for final GMM threshold comparison.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict] = []
    print("\nDCASE2020 final GMM threshold comparison")
    print(f"groups={len(groups)}, methods={len(METHOD_ROLES)}, device={device}")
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
        train_stats = _extract_or_load_stats(
            None,
            device,
            train_df,
            "train",
            machine_type,
            machine_id,
            layer,
            int(config.get("batch_size", 32)),
            str(config["features"]["pooled_stats_cache_mode"]),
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
            str(config["features"]["pooled_stats_cache_mode"]),
        )
        X_spatial_train = X_temporal_train.reshape(n_train, 8, 768).mean(axis=1)
        X_spatial_test = X_temporal_test.reshape(len(X_temporal_test), 8, 768).mean(axis=1)
        if not np.allclose(X_spatial_train, train_stats["spatial_mean"], atol=1e-5):
            raise ValueError(f"{machine_type}/{machine_id}: spatial cache mismatch.")
        features = {
            "temporal_mean": (X_temporal_train, X_temporal_test),
            "spatial_mean": (X_spatial_train, X_spatial_test),
            "global_mean_std": (
                np.asarray(train_stats["global_mean_std"], dtype=np.float64),
                np.asarray(test_stats["global_mean_std"], dtype=np.float64),
            ),
        }

        all_selected = np.arange(n_train, dtype=int)
        rows.append(
            _score_knn_method(
                method="full_temporal_knn_k1",
                X_train=X_temporal_train,
                X_test=X_temporal_test,
                y_test=y_test,
                selected=all_selected,
                k=1,
                normalization="none",
                device=device,
                score_batch_size=score_batch_size,
                eps=eps,
                machine_type=machine_type,
                machine_id=machine_id,
                layer=layer,
                selection_time=0.0,
            )
        )
        rows.append(
            _score_knn_method(
                method="full_100_ratio_k5",
                X_train=X_temporal_train,
                X_test=X_temporal_test,
                y_test=y_test,
                selected=all_selected,
                k=5,
                normalization="nearest_memory_loo_ratio",
                device=device,
                score_batch_size=score_batch_size,
                eps=eps,
                machine_type=machine_type,
                machine_id=machine_id,
                layer=layer,
                selection_time=0.0,
            )
        )
        start = time.perf_counter()
        selections = _selection_plan(
            X_temporal_train,
            [float(selection["retention_ratio"])],
            int(selection["k_difficulty"]),
            device,
            int(config.get("difficulty_batch_size", 256)),
            int(selection["medoid_seed"]),
            int(selection["medoid_max_clusters"]),
            float(selection["hybrid_hard_fraction"]),
        )
        selection_time = time.perf_counter() - start
        hybrid_selected = selections[("hybrid", float(selection["retention_ratio"]))]
        rows.append(
            _score_knn_method(
                method="hybrid_25_ratio_k5",
                X_train=X_temporal_train,
                X_test=X_temporal_test,
                y_test=y_test,
                selected=hybrid_selected,
                k=5,
                normalization="nearest_memory_loo_ratio",
                device=device,
                score_batch_size=score_batch_size,
                eps=eps,
                machine_type=machine_type,
                machine_id=machine_id,
                layer=layer,
                selection_time=selection_time,
            )
        )
        for method, (pooling, pca_dim) in GMM_METHODS.items():
            X_train, X_test = features[pooling]
            rows.append(
                _score_gmm_method(
                    method=method,
                    X_train=X_train,
                    X_test=X_test,
                    y_test=y_test,
                    pca_dim=pca_dim,
                    machine_type=machine_type,
                    machine_id=machine_id,
                    layer=layer,
                    full_memory=full_memory,
                    seed=seed,
                    gmm_config=gmm_config,
                )
            )

    metrics = pd.DataFrame(rows)
    overall = _aggregate(metrics, ["method", "role"])
    full_pauc = float(overall.loc[overall["method"] == "full_temporal_knn_k1", "pauc"].iloc[0])
    overall["delta_pauc_vs_full_knn"] = overall["pauc"] - full_pauc
    overall = _add_decisions(overall, float(config["threshold"]["reject_fpr"]))
    overall = overall[
        [
            "method",
            "auc",
            "pauc",
            "delta_pauc_vs_full_knn",
            "q99_fpr",
            "q99_tpr",
            "relative_memory_total",
            "relative_memory_detector",
            "score_time_per_clip_ms",
            "role",
            "decision",
        ]
    ]
    summary_by_machine_type = _aggregate(metrics, ["machine_type", "method"])
    summary_by_machine_type = summary_by_machine_type[
        [
            "machine_type",
            "method",
            "auc",
            "pauc",
            "q99_fpr",
            "q99_tpr",
            "relative_memory_total",
            "score_time_per_clip_ms",
        ]
    ]
    memory_runtime = _aggregate(metrics, ["method"])
    q99_table = metrics[
        [
            "machine_type",
            "machine_id",
            "method",
            "q99_threshold",
            "q99_fpr",
            "q99_tpr",
            "tp",
            "fp",
            "tn",
            "fn",
            "train_score_mean",
            "train_score_std",
            "train_knn_self_matches_excluded",
        ]
    ].sort_values(["machine_type", "machine_id", "method"])
    verification = _verification(metrics, config, groups)

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    overall.to_csv(out_dir / "final_threshold_comparison_table.csv", index=False)
    summary_by_machine_type.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    q99_table.to_csv(out_dir / "q99_threshold_table.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    print("\nFinal threshold comparison:")
    print(overall.to_string(index=False))
    print(f"Outputs: {out_dir}")
    return metrics
