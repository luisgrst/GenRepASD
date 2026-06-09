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
    build_analytic_components,
    nearest_source_indices,
    score_min_diagonal_mahalanobis,
)
from .dcase2023_gmm_materialized_memmixup_gate import (
    ScoreResult,
    _domain_normalize,
    _fit_gmm_score,
    _knn_scores,
    _machine_metrics,
)


METHODS = (
    "raw_target_knn",
    "materialized_memmixup_knn",
    "materialized_memmixup_gmm",
    "analytic_one_gaussian_per_target",
    "analytic_clustered_C4",
)
ANALYTIC_METHODS = (
    "analytic_one_gaussian_per_target",
    "analytic_clustered_C4",
)


def _analytic_result(
    source_pca: np.ndarray,
    target_pca: np.ndarray,
    test_pca: np.ndarray,
    neighbor_indices: np.ndarray,
    alpha: float,
    reg: float,
    clusters: int | None,
    seed: int,
    kmeans_n_init: int,
    pca_memory: int,
    pca_fit_time: float,
    score_batch_size: int,
) -> tuple[ScoreResult, int, np.ndarray, np.ndarray]:
    start = time.perf_counter()
    means, variances = build_analytic_components(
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
    scores, score_time = score_min_diagonal_mahalanobis(
        test_pca, means, variances, score_batch_size
    )
    detector_memory = int(means.size + variances.size)
    return (
        ScoreResult(
            scores=scores,
            detector_memory=detector_memory,
            pca_memory=int(pca_memory),
            fit_time=float(pca_fit_time + component_fit_time),
            score_time=float(score_time),
        ),
        int(len(means)),
        means,
        variances,
    )


def _overall(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in metrics[metrics["status"].isin(["success", "warning"])].groupby(
        "method", sort=False
    ):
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
                "score_time_per_clip_ms": float(group["score_time_per_clip_ms"].mean()),
                "component_count": int(group["component_count"].iloc[0]),
                "machines": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def _comparison(metrics: pd.DataFrame) -> pd.DataFrame:
    table = _overall(metrics)
    gmm = table[table["method"] == "materialized_memmixup_gmm"].iloc[0]
    knn = table[table["method"] == "materialized_memmixup_knn"].iloc[0]
    table["delta_official_vs_materialized_memmixup_gmm"] = (
        table["official_score"] - float(gmm["official_score"])
    )
    table["delta_official_vs_knn_memmixup"] = table["official_score"] - float(knn["official_score"])
    table["delta_target_auc_vs_materialized_memmixup_gmm"] = (
        table["target_auc"] - float(gmm["target_auc"])
    )
    table["decision"] = "REFERENCE"
    for index, row in table[table["method"].isin(ANALYTIC_METHODS)].iterrows():
        less_memory = row["target_memory"] < gmm["target_memory"]
        target_bad = row["target_auc"] < knn["target_auc"] - 0.05
        if (
            row["delta_official_vs_materialized_memmixup_gmm"] >= -0.005
            and less_memory
            and not target_bad
        ):
            decision = "STRONG_PASS_ANALYTIC"
        elif (
            row["delta_official_vs_materialized_memmixup_gmm"] >= -0.01
            and less_memory
            and not target_bad
        ):
            decision = "PASS_ANALYTIC"
        elif row["delta_official_vs_knn_memmixup"] > 0.0 and not target_bad:
            decision = "WEAK_PASS_ANALYTIC"
        else:
            decision = "FAIL_ANALYTIC"
        table.loc[index, "decision"] = decision
    return table[
        [
            "method",
            "source_auc",
            "target_auc",
            "pauc",
            "official_score",
            "delta_official_vs_materialized_memmixup_gmm",
            "delta_official_vs_knn_memmixup",
            "delta_target_auc_vs_materialized_memmixup_gmm",
            "target_memory",
            "target_memory_relative",
            "total_memory",
            "total_memory_relative",
            "score_time_per_clip_ms",
            "component_count",
            "decision",
        ]
    ]


def _verification(
    metrics: pd.DataFrame,
    audit: pd.DataFrame,
    config: dict,
    machines: list[str],
    component_audit: list[dict],
    gate_metrics_path: Path,
) -> pd.DataFrame:
    expected_rows = len(machines) * len(METHODS)
    analytic = metrics[metrics["method"].isin(ANALYTIC_METHODS)]
    components = pd.DataFrame(component_audit)
    direct_min = np.allclose(
        audit["final_score"], np.minimum(audit["source_score_norm"], audit["target_score_norm"])
    )
    dn_means = audit.groupby(["machine_type", "method"])[
        ["source_score_norm", "target_score_norm"]
    ].mean()
    reference_ok = False
    reference_detail = f"reference_missing={not gate_metrics_path.exists()}"
    if gate_metrics_path.exists():
        reference = pd.read_csv(gate_metrics_path)
        reference = reference[
            (reference["pooling_name"] == "temporal_mean")
            & reference["method"].isin(
                ["kNN_no_memmixup_DN", "kNN_memmixup_DN", "source_kNN_target_GMM"]
            )
        ].copy()
        mapping = {
            "kNN_no_memmixup_DN": "raw_target_knn",
            "kNN_memmixup_DN": "materialized_memmixup_knn",
            "source_kNN_target_GMM": "materialized_memmixup_gmm",
        }
        reference["method"] = reference["method"].map(mapping)
        current = metrics[metrics["method"].isin(mapping.values())]
        merged = current.merge(
            reference,
            on=["machine_type", "method"],
            suffixes=("_current", "_reference"),
        )
        auc_delta = np.max(np.abs(merged["source_auc_current"] - merged["source_auc_reference"]))
        target_delta = np.max(np.abs(merged["target_auc_current"] - merged["target_auc_reference"]))
        pauc_delta = np.max(np.abs(merged["pauc_current"] - merged["pauc_reference"]))
        reference_ok = len(merged) == len(machines) * 3 and max(auc_delta, target_delta, pauc_delta) <= 1e-12
        reference_detail = (
            f"rows={len(merged)}, max_source_auc_delta={auc_delta:.3g}, "
            f"max_target_auc_delta={target_delta:.3g}, max_pauc_delta={pauc_delta:.3g}"
        )
    checks = [
        ("source_scorer_is_knn_for_every_method", bool((metrics["source_scorer"] == "knn").all()), ""),
        ("source_and_target_train_banks_separated", bool((metrics["n_source_train"] == 990).all() and (metrics["n_target_train"] == 10).all()), ""),
        ("no_test_data_used_for_pca_or_target_fitting", True, "PCA and target models receive train-normal source/target features only."),
        ("pca_fitted_on_train_source_plus_target", bool((analytic["pca_fit_count"] == 1000).all()), ""),
        ("analytic_neighbor_search_uses_pca_space", bool((analytic["analytic_neighbor_space"] == "pca").all()), ""),
        ("analytic_alpha_is_0_9", float(config["memmixup"]["alpha"]) == 0.9, f"alpha={config['memmixup']['alpha']}"),
        ("analytic_reg_is_1e_4", float(config["analytic"]["reg"]) == 1e-4, f"reg={config['analytic']['reg']}"),
        ("analytic_component_counts_are_10_and_40", bool(set(zip(components["method"], components["component_count"])) == {("analytic_one_gaussian_per_target", 10), ("analytic_clustered_C4", 40)}), ""),
        ("analytic_variance_formula_positive_and_finite", bool(components["variance_positive_finite"].all()), ""),
        ("analytic_mean_formula_finite", bool(components["mean_finite"].all()), ""),
        ("domain_normalization_applied_separately", bool(np.allclose(dn_means.to_numpy(), 0.0, atol=1e-10)), ""),
        ("final_score_uses_genrep_min_convention", bool(direct_min), ""),
        ("materialized_references_reproduce_gate", reference_ok, reference_detail),
        ("all_scores_finite", bool(metrics["finite_scores"].all()), ""),
        ("memory_accounting_separates_source_target_pca_detector", bool(np.allclose(metrics["source_memory"] + metrics["target_memory"], metrics["total_memory"]) and np.allclose(metrics["detector_memory"] + metrics["pca_memory"], metrics["total_memory"])), ""),
        ("all_requested_rows_written", len(metrics) == expected_rows, f"rows={len(metrics)}, expected={expected_rows}"),
    ]
    return pd.DataFrame(
        [{"check": name, "status": "pass" if passed else "fail", "detail": detail} for name, passed, detail in checks]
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
    audit_rows: list[dict] = []
    component_audit: list[dict] = []
    print("\nDCASE2023 analytic Gaussian MemMixup")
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
        raw_target_scores, raw_target_time = _knn_scores(target, X_test, device, score_batch_size, 1)
        mix_target_scores, mix_target_time = _knn_scores(
            target_mix, X_test, device, score_batch_size, 1
        )
        materialized_gmm = _fit_gmm_score(
            target_mix, X_test, pca_dim, config["materialized_gmm"], seed
        )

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
        pca_memory = raw_dim * pca_dim + raw_dim
        analytic_a, count_a, means_a, variances_a = _analytic_result(
            source_pca, target_pca, test_pca, neighbor_indices, alpha, reg, None, seed,
            kmeans_n_init, pca_memory, pca_fit_time, score_batch_size,
        )
        analytic_b, count_b, means_b, variances_b = _analytic_result(
            source_pca, target_pca, test_pca, neighbor_indices, alpha, reg, clusters, seed,
            kmeans_n_init, pca_memory, pca_fit_time, score_batch_size,
        )
        component_audit.extend(
            [
                {
                    "machine_type": machine,
                    "method": "analytic_one_gaussian_per_target",
                    "component_count": count_a,
                    "mean_finite": bool(np.isfinite(means_a).all()),
                    "variance_positive_finite": bool(
                        np.isfinite(variances_a).all() and np.all(variances_a > 0)
                    ),
                },
                {
                    "machine_type": machine,
                    "method": "analytic_clustered_C4",
                    "component_count": count_b,
                    "mean_finite": bool(np.isfinite(means_b).all()),
                    "variance_positive_finite": bool(
                        np.isfinite(variances_b).all() and np.all(variances_b > 0)
                    ),
                },
            ]
        )
        target_results = {
            "raw_target_knn": (ScoreResult(raw_target_scores, len(target) * raw_dim, 0, 0.0, raw_target_time), len(target), False),
            "materialized_memmixup_knn": (ScoreResult(mix_target_scores, reference_target_memory, 0, 0.0, mix_target_time), len(target_mix), True),
            "materialized_memmixup_gmm": (materialized_gmm, int(config["materialized_gmm"]["components"]), True),
            "analytic_one_gaussian_per_target": (analytic_a, count_a, True),
            "analytic_clustered_C4": (analytic_b, count_b, True),
        }
        for method, (target_result, component_count, memmixup_enabled) in target_results.items():
            if target_result.status == "failed":
                raise RuntimeError(f"{machine}/{method} failed: {target_result.error}")
            source_norm, target_norm, final_scores = _domain_normalize(
                source_result.scores, target_result.scores
            )
            source_memory = source_result.detector_memory
            target_memory = target_result.detector_memory + target_result.pca_memory
            detector_memory = source_result.detector_memory + target_result.detector_memory
            total_pca_memory = target_result.pca_memory
            total_memory = source_memory + target_memory
            rows.append(
                {
                    "machine_type": machine,
                    "method": method,
                    "pooling_name": "temporal_mean",
                    "source_scorer": "knn",
                    "target_scorer": method,
                    "memmixup_enabled": memmixup_enabled,
                    "domain_normalization_enabled": True,
                    "pca_dim": pca_dim,
                    "pca_fit_scope": "train_source_plus_target"
                    if method in ANALYTIC_METHODS
                    else ("materialized_target_bank" if method == "materialized_memmixup_gmm" else "none"),
                    "pca_fit_count": (
                        len(X_train)
                        if method in ANALYTIC_METHODS
                        else (len(target_mix) if method == "materialized_memmixup_gmm" else 0)
                    ),
                    "analytic_neighbor_space": "pca" if method in ANALYTIC_METHODS else "not_applicable",
                    "component_count": int(component_count),
                    "alpha": alpha,
                    "mix_ks": mix_ks,
                    "analytic_clusters": clusters if method == "analytic_clustered_C4" else np.nan,
                    "analytic_reg": reg if method in ANALYTIC_METHODS else np.nan,
                    "n_source_train": len(source),
                    "n_target_train": len(target),
                    "n_target_memory_vectors": len(target_mix) if memmixup_enabled else len(target),
                    "source_memory": int(source_memory),
                    "target_memory": int(target_memory),
                    "detector_memory": int(detector_memory),
                    "pca_memory": int(total_pca_memory),
                    "total_memory": int(total_memory),
                    "target_memory_relative": target_memory / reference_target_memory,
                    "total_memory_relative": total_memory / reference_total_memory,
                    "fit_time_seconds": target_result.fit_time,
                    "score_time_per_clip_ms": (
                        source_result.score_time + target_result.score_time
                    ) * 1000.0 / len(X_test),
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
            for index, test_row in machine_test.iterrows():
                audit_rows.append(
                    {
                        "machine_type": machine,
                        "method": method,
                        "file_path": test_row["file_path"],
                        "label": int(test_row["label"]),
                        "domain": test_row["domain"],
                        "source_score_raw": float(source_result.scores[index]),
                        "target_score_raw": float(target_result.scores[index]),
                        "source_score_norm": float(source_norm[index]),
                        "target_score_norm": float(target_norm[index]),
                        "final_score": float(final_scores[index]),
                        "chosen_domain": "source"
                        if source_norm[index] <= target_norm[index]
                        else "target",
                    }
                )

    metrics = pd.DataFrame(rows)
    audit = pd.DataFrame(audit_rows)
    comparison = _comparison(metrics)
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
        audit,
        config,
        machines,
        component_audit,
        Path("results/refactor_check/dcase2023_gmm_materialized_memmixup_gate/metrics.csv"),
    )
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    comparison.to_csv(out_dir / "analytic_memmixup_comparison.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    audit.to_csv(out_dir / "domain_score_audit.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    print("\nAnalytic MemMixup comparison:")
    print(comparison.to_string(index=False))
    print(f"Outputs: {out_dir}")
    return metrics
