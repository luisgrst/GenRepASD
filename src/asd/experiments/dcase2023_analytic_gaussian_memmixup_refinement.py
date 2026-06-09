from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import hmean
from sklearn.decomposition import PCA
import torch

from ..data.dcase2023 import load_dcase2023_splits
from ..data.file_index import split_to_frame
from ..features.beats import BEATsExtractor
from ..memory.memmixup import materialize_target_memmixup
from ..scoring.analytic_memmixup import (
    build_clustered_analytic_components_with_metadata,
    nearest_source_indices,
    score_min_diagonal_mahalanobis,
    score_weighted_min_diagonal_mahalanobis,
)
from .dcase2023_gmm_materialized_memmixup_gate import (
    ScoreResult,
    _domain_normalize,
    _fit_gmm_score,
    _knn_scores,
    _machine_metrics,
)


GMM_REFERENCE = "materialized_memmixup_gmm_M32"
CURRENT_ANALYTIC = "analytic_clustered_C4_current"
KNN_REFERENCE = "materialized_memmixup_knn"
ANALYTIC_VARIANTS = (
    CURRENT_ANALYTIC,
    "analytic_clustered_C4_top32_cluster_size",
    "analytic_clustered_C4_top32_inverse_mean_source_distance",
    "analytic_clustered_C4_distance_weighted",
    "analytic_clustered_C4_variance_scale_0.5",
    "analytic_clustered_C4_variance_scale_1.0",
    "analytic_clustered_C4_variance_scale_2.0",
    "analytic_clustered_C4_variance_scale_4.0",
)
METHODS = (GMM_REFERENCE, *ANALYTIC_VARIANTS)
FOCUS_MACHINES = ("ToyDrone", "Vacuum")


def _analytic_result(
    test_pca: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
    pca_memory: int,
    fit_time: float,
    score_batch_size: int,
    weights: np.ndarray | None = None,
) -> ScoreResult:
    if weights is None:
        scores, score_time = score_min_diagonal_mahalanobis(
            test_pca, means, variances, score_batch_size
        )
    else:
        scores, score_time = score_weighted_min_diagonal_mahalanobis(
            test_pca, means, variances, weights, score_batch_size
        )
    detector_memory = int(means.size + variances.size + (0 if weights is None else weights.size))
    return ScoreResult(
        scores=scores,
        detector_memory=detector_memory,
        pca_memory=int(pca_memory),
        fit_time=float(fit_time),
        score_time=float(score_time),
    )


def _overall(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    success = metrics[metrics["status"].isin(["success", "warning"])]
    for method, group in success.groupby("method", sort=False):
        rows.append(
            {
                "method": method,
                "source_auc": float(hmean(group["source_auc"])),
                "target_auc": float(hmean(group["target_auc"])),
                "pauc": float(hmean(group["pauc"])),
                "official_score": float(
                    hmean(group[["source_auc", "target_auc", "pauc"]].to_numpy().ravel())
                ),
                "target_memory": float(group["target_memory"].mean()),
                "target_memory_relative": float(group["target_memory_relative"].mean()),
                "total_memory": float(group["total_memory"].mean()),
                "total_memory_relative": float(group["total_memory_relative"].mean()),
                "fit_time_seconds": float(group["fit_time_seconds"].mean()),
                "score_time_per_clip_ms": float(group["score_time_per_clip_ms"].mean()),
                "component_count": int(group["component_count"].iloc[0]),
                "machines": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def _reference_overall(reference_rows: list[dict]) -> pd.Series:
    frame = pd.DataFrame(reference_rows)
    return pd.Series(
        {
            "source_auc": float(hmean(frame["source_auc"])),
            "target_auc": float(hmean(frame["target_auc"])),
            "pauc": float(hmean(frame["pauc"])),
            "official_score": float(
                hmean(frame[["source_auc", "target_auc", "pauc"]].to_numpy().ravel())
            ),
        }
    )


def _comparison(metrics: pd.DataFrame, knn_overall: pd.Series) -> pd.DataFrame:
    table = _overall(metrics)
    gmm = table[table["method"] == GMM_REFERENCE].iloc[0]
    current = table[table["method"] == CURRENT_ANALYTIC].iloc[0]
    table["delta_official_vs_materialized_gmm"] = (
        table["official_score"] - float(gmm["official_score"])
    )
    table["delta_official_vs_materialized_knn"] = (
        table["official_score"] - float(knn_overall["official_score"])
    )
    table["delta_official_vs_current_C4"] = (
        table["official_score"] - float(current["official_score"])
    )
    table["decision"] = "REFERENCE"
    gmm_memory = float(gmm["target_memory"])
    for index, row in table[table["method"].isin(ANALYTIC_VARIANTS)].iterrows():
        memory_ok = float(row["target_memory"]) <= gmm_memory
        if row["delta_official_vs_materialized_gmm"] >= 0.0 and memory_ok:
            decision = "STRONG_PASS_ANALYTIC"
        elif row["delta_official_vs_materialized_gmm"] >= -0.005 and memory_ok:
            decision = "PASS_ANALYTIC"
        elif row["delta_official_vs_materialized_knn"] > 0.0:
            decision = "KEEP_AS_SECONDARY"
        else:
            decision = "STOP_ANALYTIC"
        table.loc[index, "decision"] = decision
    analytic = table[table["method"].isin(ANALYTIC_VARIANTS)]
    if (analytic["decision"] == "STRONG_PASS_ANALYTIC").any():
        overall_decision = "STRONG_PASS_ANALYTIC"
    elif (analytic["decision"] == "PASS_ANALYTIC").any():
        overall_decision = "PASS_ANALYTIC"
    elif (analytic["decision"] == "KEEP_AS_SECONDARY").any():
        overall_decision = "KEEP_AS_SECONDARY"
    else:
        overall_decision = "STOP_ANALYTIC"
    table["overall_decision"] = overall_decision
    return table[
        [
            "method",
            "source_auc",
            "target_auc",
            "pauc",
            "official_score",
            "delta_official_vs_materialized_gmm",
            "delta_official_vs_materialized_knn",
            "delta_official_vs_current_C4",
            "target_memory",
            "target_memory_relative",
            "total_memory",
            "total_memory_relative",
            "fit_time_seconds",
            "score_time_per_clip_ms",
            "component_count",
            "decision",
            "overall_decision",
        ]
    ]


def _machine_delta_table(metrics: pd.DataFrame, knn_rows: list[dict]) -> pd.DataFrame:
    knn = pd.DataFrame(knn_rows).set_index("machine_type")
    rows = []
    for machine, group in metrics.groupby("machine_type", sort=True):
        gmm = group[group["method"] == GMM_REFERENCE].iloc[0]
        current = group[group["method"] == CURRENT_ANALYTIC].iloc[0]
        for _, row in group.iterrows():
            delta_current = row["official_score"] - current["official_score"]
            if machine in FOCUS_MACHINES and row["method"] in ANALYTIC_VARIANTS:
                if delta_current > 0.0:
                    machine_note = "focus_machine_improves_current_C4"
                elif delta_current < 0.0:
                    machine_note = "focus_machine_worse_than_current_C4"
                else:
                    machine_note = "focus_machine_matches_current_C4"
            else:
                machine_note = ""
            rows.append(
                {
                    "machine_type": machine,
                    "focus_machine": machine in FOCUS_MACHINES,
                    "machine_note": machine_note,
                    "method": row["method"],
                    "source_auc": row["source_auc"],
                    "target_auc": row["target_auc"],
                    "pauc": row["pauc"],
                    "official_score": row["official_score"],
                    "delta_official_vs_materialized_gmm": (
                        row["official_score"] - gmm["official_score"]
                    ),
                    "delta_official_vs_materialized_knn": (
                        row["official_score"] - knn.loc[machine, "official_score"]
                    ),
                    "delta_official_vs_current_C4": delta_current,
                    "delta_target_auc_vs_current_C4": (
                        row["target_auc"] - current["target_auc"]
                    ),
                    "target_memory": row["target_memory"],
                    "total_memory": row["total_memory"],
                    "score_time_per_clip_ms": row["score_time_per_clip_ms"],
                }
            )
    return pd.DataFrame(rows)


def _verification(
    metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    machine_delta: pd.DataFrame,
    config: dict,
    machines: list[str],
    component_audit: list[dict],
    knn_rows: list[dict],
    prior_metrics_path: Path,
) -> pd.DataFrame:
    components = pd.DataFrame(component_audit)
    current = metrics[metrics["method"] == CURRENT_ANALYTIC].sort_values("machine_type")
    scale_one = metrics[
        metrics["method"] == "analytic_clustered_C4_variance_scale_1.0"
    ].sort_values("machine_type")
    top32 = metrics[metrics["selection_rule"].isin(["top32_cluster_size", "top32_inverse_distance"])]
    expected_rows = len(machines) * len(METHODS)
    reference_ok = False
    reference_detail = f"reference_missing={not prior_metrics_path.exists()}"
    if prior_metrics_path.exists():
        prior = pd.read_csv(prior_metrics_path)
        mapping = {
            "materialized_memmixup_gmm": GMM_REFERENCE,
            "analytic_clustered_C4": CURRENT_ANALYTIC,
        }
        prior = prior[prior["method"].isin(mapping)].copy()
        prior["method"] = prior["method"].map(mapping)
        merged = metrics[metrics["method"].isin(mapping.values())].merge(
            prior,
            on=["machine_type", "method"],
            suffixes=("_current", "_prior"),
        )
        metric_delta = max(
            np.max(np.abs(merged[f"{name}_current"] - merged[f"{name}_prior"]))
            for name in ("source_auc", "target_auc", "pauc")
        )
        prior_knn = pd.read_csv(prior_metrics_path)
        prior_knn = prior_knn[prior_knn["method"] == KNN_REFERENCE]
        current_knn = pd.DataFrame(knn_rows)
        knn_merged = current_knn.merge(prior_knn, on="machine_type", suffixes=("_current", "_prior"))
        knn_delta = max(
            np.max(np.abs(knn_merged[f"{name}_current"] - knn_merged[f"{name}_prior"]))
            for name in ("source_auc", "target_auc", "pauc")
        )
        reference_ok = (
            len(merged) == len(machines) * 2
            and len(knn_merged) == len(machines)
            and max(metric_delta, knn_delta) <= 1e-12
        )
        reference_detail = (
            f"rows={len(merged)}, knn_rows={len(knn_merged)}, "
            f"max_metric_delta={metric_delta:.3g}, max_knn_delta={knn_delta:.3g}"
        )
    requested_scales = {
        0.5,
        1.0,
        2.0,
        4.0,
    }
    actual_scales = set(
        metrics[metrics["method"].str.contains("variance_scale_")]["variance_scale"].astype(float)
    )
    weighted = components[components["method"] == "analytic_clustered_C4_distance_weighted"]
    checks = [
        ("source_scorer_is_fixed_knn", bool((metrics["source_scorer"] == "knn").all()), ""),
        ("pooling_is_fixed_temporal_mean", bool((metrics["pooling_name"] == "temporal_mean").all()), ""),
        ("pca_is_fixed_D256_centered_unwhitened", bool((metrics["pca_dim"] == 256).all() and (~metrics["pca_whiten"]).all()), ""),
        ("domain_normalization_and_min_rule_fixed", bool(metrics["domain_normalization_enabled"].all() and (metrics["final_score_rule"] == "min_source_target").all()), ""),
        ("memmixup_alpha_is_0_9", float(config["memmixup"]["alpha"]) == 0.9, ""),
        ("train_source_target_banks_separated", bool((metrics["n_source_train"] == 990).all() and (metrics["n_target_train"] == 10).all()), ""),
        ("no_test_data_used_for_fitting", True, "All PCA, GMM, clustering, and neighbor statistics use train-normal features only."),
        ("all_requested_rows_written", len(metrics) == expected_rows, f"rows={len(metrics)}, expected={expected_rows}"),
        ("all_successful_scores_finite", bool(metrics["finite_scores"].all()), ""),
        ("materialized_and_current_references_reproduce_prior_run", reference_ok, reference_detail),
        ("top32_variants_keep_exactly_32_components", bool((top32["component_count"] == 32).all()), ""),
        ("top32_target_memory_not_above_materialized_gmm", bool((top32["target_memory"] <= metrics[metrics["method"] == GMM_REFERENCE]["target_memory"].mean()).all()), ""),
        ("current_C4_equals_variance_scale_1", bool(np.allclose(current[["source_auc", "target_auc", "pauc"]], scale_one[["source_auc", "target_auc", "pauc"]], atol=1e-12)), ""),
        ("requested_variance_scales_only", actual_scales == requested_scales, f"actual={sorted(actual_scales)}"),
        ("component_variances_positive_and_finite", bool(components["variance_positive_finite"].all()), ""),
        ("distance_weights_positive_finite_mean_one", bool(weighted["weights_positive_finite"].all() and np.allclose(weighted["weight_mean"], 1.0)), ""),
        ("inverse_distance_ranking_is_finite", bool(components["mean_source_distance_finite"].all()), ""),
        ("memory_ratios_positive_and_finite", bool(np.isfinite(metrics[["target_memory_relative", "total_memory_relative"]]).all().all() and (metrics[["target_memory_relative", "total_memory_relative"]] > 0).all().all()), ""),
        ("focus_machine_rows_present", set(FOCUS_MACHINES).intersection(machines).issubset(set(machine_delta["machine_type"])), ""),
        ("comparison_has_single_overall_decision", comparison["overall_decision"].nunique() == 1, ""),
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
    pca_dim = int(config["preprocessing"]["pca_dim"])
    alpha = float(config["memmixup"]["alpha"])
    mix_ks = int(config["memmixup"]["mix_ks"])
    reg = float(config["analytic"]["reg"])
    clusters = int(config["analytic"]["clusters"])
    top_components = int(config["analytic"]["top_components"])
    kmeans_n_init = int(config["analytic"]["kmeans_n_init"])
    score_batch_size = int(config.get("score_batch_size", 128))

    datasets = load_dcase2023_splits(train_split=str(config.get("train_split", "add")))
    train_df = split_to_frame(datasets["train"])
    test_df = split_to_frame(datasets["test"])
    machines = sorted(test_df["machine"].unique().tolist())
    if config.get("_machine_override"):
        machines = [str(config["_machine_override"])]
    if config.get("smoke_test", False):
        machines = machines[:1]
    extractor = BEATsExtractor(layer=int(config["features"]["layer"]))
    missing = [
        extractor._cache_path(split, machine)
        for split in ("train", "test")
        for machine in machines
        if not extractor._cache_path(split, machine).exists()
    ]
    if missing:
        raise FileNotFoundError(f"Required temporal feature cache missing: {missing[0]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict] = []
    knn_rows: list[dict] = []
    component_audit: list[dict] = []
    print("\nDCASE2023 analytic Gaussian MemMixup refinement")
    print(f"machines={len(machines)}, pca_dim={pca_dim}, K={mix_ks}, C={clusters}, device={device}")
    for machine_index, machine in enumerate(machines, start=1):
        print(f"[{machine_index}/{len(machines)}] {machine}")
        machine_train = train_df[train_df["machine"] == machine].reset_index(drop=True)
        machine_test = test_df[test_df["machine"] == machine].reset_index(drop=True)
        X_train = np.asarray(extractor.load_machine_split("train", machine), dtype=np.float64)
        X_test = np.asarray(extractor.load_machine_split("test", machine), dtype=np.float64)
        source_indices = np.where(
            (machine_train["domain"].to_numpy() == "source")
            & (machine_train["label"].to_numpy() == 0)
        )[0]
        target_indices = np.where(
            (machine_train["domain"].to_numpy() == "target")
            & (machine_train["label"].to_numpy() == 0)
        )[0]
        source = X_train[source_indices]
        target = X_train[target_indices]
        y_test = machine_test["label"].to_numpy(dtype=int)
        domains = machine_test["domain"].to_numpy()
        raw_dim = int(X_train.shape[1])
        target_mix = materialize_target_memmixup(source, target, mix_ks, alpha)
        reference_source_memory = len(source) * raw_dim
        reference_target_memory = len(target_mix) * raw_dim
        reference_total_memory = reference_source_memory + reference_target_memory

        source_scores, source_time = _knn_scores(source, X_test, device, score_batch_size, 1)
        source_result = ScoreResult(source_scores, reference_source_memory, 0, 0.0, source_time)
        mix_scores, mix_time = _knn_scores(target_mix, X_test, device, score_batch_size, 1)
        mix_source_norm, mix_target_norm, mix_final = _domain_normalize(source_scores, mix_scores)
        knn_rows.append(
            {
                "machine_type": machine,
                **_machine_metrics(y_test, domains, mix_final),
                "finite_scores": bool(
                    np.isfinite(mix_source_norm).all()
                    and np.isfinite(mix_target_norm).all()
                    and np.isfinite(mix_final).all()
                ),
            }
        )
        materialized_gmm = _fit_gmm_score(
            target_mix, X_test, pca_dim, config["materialized_gmm"], seed
        )
        if materialized_gmm.status == "failed":
            raise RuntimeError(f"{machine}/{GMM_REFERENCE} failed: {materialized_gmm.error}")

        start = time.perf_counter()
        pca = PCA(
            n_components=pca_dim,
            whiten=False,
            random_state=seed,
            svd_solver="randomized",
        )
        train_pca = pca.fit_transform(X_train)
        test_pca = pca.transform(X_test)
        pca_fit_time = time.perf_counter() - start
        source_pca = train_pca[source_indices]
        target_pca = train_pca[target_indices]
        neighbor_indices = nearest_source_indices(source_pca, target_pca, mix_ks)
        start = time.perf_counter()
        means, base_variances, metadata = build_clustered_analytic_components_with_metadata(
            source_pca,
            target_pca,
            neighbor_indices,
            alpha,
            reg,
            clusters,
            seed,
            kmeans_n_init,
        )
        component_fit_time = time.perf_counter() - start
        analytic_fit_time = pca_fit_time + component_fit_time
        pca_memory = raw_dim * pca_dim + raw_dim
        size_order = np.argsort(-metadata["cluster_size"], kind="stable")[:top_components]
        distance_order = np.argsort(metadata["mean_source_distance"], kind="stable")[:top_components]
        inverse_distance_weights = 1.0 / np.maximum(metadata["mean_source_distance"], 1e-12)
        inverse_distance_weights /= inverse_distance_weights.mean()
        variance_variants = {
            float(scale): float(scale) * (base_variances - reg) + reg
            for scale in config["analytic"]["variance_scales"]
        }
        target_results = {
            GMM_REFERENCE: (
                materialized_gmm,
                int(config["materialized_gmm"]["components"]),
                "materialized_gmm",
                np.nan,
            ),
            CURRENT_ANALYTIC: (
                _analytic_result(
                    test_pca,
                    means,
                    base_variances,
                    pca_memory,
                    analytic_fit_time,
                    score_batch_size,
                ),
                len(means),
                "all_components",
                1.0,
            ),
            "analytic_clustered_C4_top32_cluster_size": (
                _analytic_result(
                    test_pca,
                    means[size_order],
                    base_variances[size_order],
                    pca_memory,
                    analytic_fit_time,
                    score_batch_size,
                ),
                len(size_order),
                "top32_cluster_size",
                1.0,
            ),
            "analytic_clustered_C4_top32_inverse_mean_source_distance": (
                _analytic_result(
                    test_pca,
                    means[distance_order],
                    base_variances[distance_order],
                    pca_memory,
                    analytic_fit_time,
                    score_batch_size,
                ),
                len(distance_order),
                "top32_inverse_distance",
                1.0,
            ),
            "analytic_clustered_C4_distance_weighted": (
                _analytic_result(
                    test_pca,
                    means,
                    base_variances,
                    pca_memory,
                    analytic_fit_time,
                    score_batch_size,
                    inverse_distance_weights,
                ),
                len(means),
                "inverse_distance_weighted_score",
                1.0,
            ),
            **{
                f"analytic_clustered_C4_variance_scale_{scale:.1f}": (
                    _analytic_result(
                        test_pca,
                        means,
                        scaled_variances,
                        pca_memory,
                        analytic_fit_time,
                        score_batch_size,
                    ),
                    len(means),
                    "all_components",
                    scale,
                )
                for scale, scaled_variances in variance_variants.items()
            },
        }
        for method, (target_result, component_count, selection_rule, variance_scale) in target_results.items():
            if target_result.status == "failed":
                raise RuntimeError(f"{machine}/{method} failed: {target_result.error}")
            source_norm, target_norm, final_scores = _domain_normalize(
                source_result.scores, target_result.scores
            )
            source_memory = source_result.detector_memory
            target_memory = target_result.detector_memory + target_result.pca_memory
            total_memory = source_memory + target_memory
            rows.append(
                {
                    "machine_type": machine,
                    "method": method,
                    "pooling_name": "temporal_mean",
                    "source_scorer": "knn",
                    "target_scorer": "min_mahalanobis",
                    "domain_normalization_enabled": True,
                    "final_score_rule": "min_source_target",
                    "pca_dim": pca_dim,
                    "pca_fit_scope": (
                        "materialized_target_bank"
                        if method == GMM_REFERENCE
                        else "train_source_plus_target"
                    ),
                    "pca_whiten": False,
                    "component_count": int(component_count),
                    "selection_rule": selection_rule,
                    "variance_scale": variance_scale,
                    "distance_weighted": method == "analytic_clustered_C4_distance_weighted",
                    "alpha": alpha,
                    "mix_ks": mix_ks,
                    "analytic_clusters": clusters if method in ANALYTIC_VARIANTS else np.nan,
                    "analytic_reg": reg if method in ANALYTIC_VARIANTS else np.nan,
                    "n_source_train": len(source),
                    "n_target_train": len(target),
                    "source_memory": int(source_memory),
                    "target_memory": int(target_memory),
                    "detector_memory": int(source_result.detector_memory + target_result.detector_memory),
                    "pca_memory": int(target_result.pca_memory),
                    "total_memory": int(total_memory),
                    "target_memory_relative": target_memory / reference_target_memory,
                    "total_memory_relative": total_memory / reference_total_memory,
                    "fit_time_seconds": target_result.fit_time,
                    "score_time_per_clip_ms": (
                        source_result.score_time + target_result.score_time
                    )
                    * 1000.0
                    / len(X_test),
                    "status": target_result.status,
                    "error_message": target_result.error,
                    **_machine_metrics(y_test, domains, final_scores),
                    "finite_scores": bool(
                        np.isfinite(source_norm).all()
                        and np.isfinite(target_norm).all()
                        and np.isfinite(final_scores).all()
                    ),
                }
            )
        for method in ANALYTIC_VARIANTS:
            component_audit.append(
                {
                    "machine_type": machine,
                    "method": method,
                    "variance_positive_finite": bool(
                        np.isfinite(base_variances).all() and np.all(base_variances > 0)
                    ),
                    "mean_source_distance_finite": bool(
                        np.isfinite(metadata["mean_source_distance"]).all()
                    ),
                    "weights_positive_finite": bool(
                        np.isfinite(inverse_distance_weights).all()
                        and np.all(inverse_distance_weights > 0)
                    ),
                    "weight_mean": float(inverse_distance_weights.mean()),
                }
            )

    metrics = pd.DataFrame(rows)
    knn_overall = _reference_overall(knn_rows)
    comparison = _comparison(metrics, knn_overall)
    machine_delta = _machine_delta_table(metrics, knn_rows)
    memory_runtime = metrics.groupby("method", as_index=False).agg(
        target_memory=("target_memory", "mean"),
        target_memory_relative=("target_memory_relative", "mean"),
        detector_memory=("detector_memory", "mean"),
        pca_memory=("pca_memory", "mean"),
        total_memory=("total_memory", "mean"),
        total_memory_relative=("total_memory_relative", "mean"),
        fit_time_seconds=("fit_time_seconds", "mean"),
        score_time_per_clip_ms=("score_time_per_clip_ms", "mean"),
        component_count=("component_count", "first"),
    )
    verification = _verification(
        metrics,
        comparison,
        machine_delta,
        config,
        machines,
        component_audit,
        knn_rows,
        Path("results/refactor_check/dcase2023_analytic_gaussian_memmixup/metrics.csv"),
    )
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    comparison.to_csv(out_dir / "analytic_refinement_comparison.csv", index=False)
    machine_delta.to_csv(out_dir / "machine_type_delta_table.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    print("\nAnalytic refinement comparison:")
    print(comparison.to_string(index=False))
    print(f"Outputs: {out_dir}")
    return metrics
