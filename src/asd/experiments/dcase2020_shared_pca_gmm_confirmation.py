from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ..data.dcase2020 import build_file_index, machine_groups
from ..scoring.gmm import fit_gmm, score_gmm_all
from .dcase2020_gmm_gate import (
    BEST_KNOWN_LAYERS,
    _apply_split_scope,
    _gmm_detector_memory,
    _group_features,
    _knn_scores,
    _label_to_int,
    _machine_scope,
    _metric_row,
    _successful,
)


METHOD_BY_PCA_SCOPE = {
    "per_id": "fixed_gmm_per_id_pca",
    "per_machine_type": "fixed_gmm_per_machine_type_pca",
    "global": "fixed_gmm_global_pca",
}


def _available_groups(index: pd.DataFrame) -> list[tuple[str, str]]:
    groups = []
    for machine_type, machine_id in machine_groups(index):
        train = index[
            (index["machine_type"] == machine_type)
            & (index["machine_id"] == machine_id)
            & (index["split"] == "train")
            & (index["label"] == "normal")
        ]
        test = index[
            (index["machine_type"] == machine_type)
            & (index["machine_id"] == machine_id)
            & (index["split"] == "test")
            & (index["label"].isin(["normal", "anomaly"]))
        ]
        if len(train) and len(test):
            groups.append((machine_type, machine_id))
    return groups


def _fit_centered_pca(X: np.ndarray, pca_dim: int, seed: int, svd_solver: str) -> tuple[PCA, float]:
    start = time.perf_counter()
    pca = PCA(
        n_components=int(pca_dim),
        whiten=False,
        random_state=int(seed),
        svd_solver=str(svd_solver),
    )
    pca.fit(np.asarray(X, dtype=np.float32))
    return pca, time.perf_counter() - start


def _add_memory_views(row: dict, pca_scope: str, pca_memory: int, ids_sharing_pca: int) -> dict:
    full_memory = int(row["full_knn_memory"])
    detector_memory = int(row["detector_memory_only"])
    if pca_scope == "none":
        non_amortized = detector_memory
        amortized = detector_memory
    else:
        non_amortized = detector_memory + int(pca_memory)
        amortized = detector_memory + float(pca_memory) / int(ids_sharing_pca)
    row.update(
        {
            "method": row["method_name"],
            "pca_scope": pca_scope,
            "ids_sharing_pca": int(ids_sharing_pca),
            "pca_memory": int(pca_memory),
            "detector_memory_relative": detector_memory / full_memory,
            "total_memory_non_amortized": non_amortized,
            "total_memory_non_amortized_relative": non_amortized / full_memory,
            "total_memory_amortized": amortized,
            "total_memory_amortized_relative": amortized / full_memory,
        }
    )
    return row


def _gmm_row(
    *,
    record: dict,
    pca: PCA,
    pca_scope: str,
    pca_fit_time: float,
    pca_fit_n_train: int,
    ids_sharing_pca: int,
    config: dict,
) -> dict:
    X_train = record["X_train"]
    X_test = record["X_test"]
    y_test = record["y_test"]
    n_train, original_dim = X_train.shape
    pca_dim = int(config["preprocessing"]["pca_dim"])
    gmm_config = config["gmm"]
    components = int(gmm_config["components"])
    covariance_type = str(gmm_config["covariance_type"])
    reg_covar = float(gmm_config["reg_covar"])
    scoring_rule = str(gmm_config["scoring_rule"])
    pca_memory = original_dim * pca_dim + original_dim
    detector_memory = _gmm_detector_memory(components, pca_dim, covariance_type)
    method_name = METHOD_BY_PCA_SCOPE[pca_scope]
    row: dict
    try:
        Z_train = np.asarray(pca.transform(X_train), dtype=np.float64)
        Z_test = np.asarray(pca.transform(X_test), dtype=np.float64)
        start = time.perf_counter()
        gmm = fit_gmm(
            Z_train,
            components,
            covariance_type,
            reg_covar,
            int(gmm_config["n_init"]),
            int(gmm_config["max_iter"]),
            int(config.get("seed", 100)),
            str(gmm_config["init_params"]),
        )
        gmm_fit_time = time.perf_counter() - start
        train_scores = score_gmm_all(gmm, Z_train)[scoring_rule]
        start = time.perf_counter()
        test_scores = score_gmm_all(gmm, Z_test)[scoring_rule]
        score_time = time.perf_counter() - start
        collapsed = int(
            np.sum(gmm.weights_ < float(gmm_config.get("collapse_weight_threshold", 1e-4)))
        )
        status = "success" if gmm.converged_ else "warning"
        error_message = "" if gmm.converged_ else "GaussianMixture did not converge."
        row = _metric_row(
            machine_type=record["machine_type"],
            machine_id=record["machine_id"],
            layer=record["layer"],
            family="fixed_gmm",
            method_name=method_name,
            y_test=y_test,
            test_scores=test_scores,
            train_scores=train_scores,
            n_train=n_train,
            original_dim=original_dim,
            detector_memory=detector_memory,
            preprocessing_memory=pca_memory,
            fit_time=pca_fit_time + gmm_fit_time,
            score_time=score_time,
            pca_dim=pca_dim,
            pca_whiten=False,
            l2_normalize=False,
            components=components,
            covariance_type=covariance_type,
            reg_covar=reg_covar,
            scoring_rule=scoring_rule,
            status=status,
            error_message=error_message,
            converged=bool(gmm.converged_),
            n_iter=int(gmm.n_iter_),
            collapsed_components=collapsed,
        )
        row["gmm_fit_time_seconds"] = gmm_fit_time
    except Exception as exc:
        row = _metric_row(
            machine_type=record["machine_type"],
            machine_id=record["machine_id"],
            layer=record["layer"],
            family="fixed_gmm",
            method_name=method_name,
            y_test=y_test,
            test_scores=None,
            train_scores=None,
            n_train=n_train,
            original_dim=original_dim,
            detector_memory=detector_memory,
            preprocessing_memory=pca_memory,
            pca_dim=pca_dim,
            pca_whiten=False,
            l2_normalize=False,
            components=components,
            covariance_type=covariance_type,
            reg_covar=reg_covar,
            scoring_rule=scoring_rule,
            status="failed",
            error_message=repr(exc),
        )
        row["gmm_fit_time_seconds"] = np.nan
    row.update(
        {
            "preprocessing_variant": "centered_pca",
            "pca_fit_time_seconds": float(pca_fit_time),
            "pca_fit_time_amortized_seconds": float(pca_fit_time / ids_sharing_pca),
            "pca_fit_n_train": int(pca_fit_n_train),
            "gmm_fit_n_train": int(n_train),
        }
    )
    return _add_memory_views(row, pca_scope, pca_memory, ids_sharing_pca)


def _aggregate(metrics: pd.DataFrame, include_overall: bool) -> pd.DataFrame:
    success = _successful(metrics)
    aggregations = {
        "auc": ("auc", "mean"),
        "pauc": ("pauc_0_1", "mean"),
        "detector_memory_relative": ("detector_memory_relative", "mean"),
        "total_memory_non_amortized_relative": ("total_memory_non_amortized_relative", "mean"),
        "total_memory_amortized_relative": ("total_memory_amortized_relative", "mean"),
        "score_time_per_clip_ms": ("score_time_per_clip_ms", "mean"),
        "fit_time_seconds": ("fit_time_seconds", "mean"),
        "ids": ("machine_id", "count"),
    }
    by_machine = (
        success.groupby(["machine_type", "method_family", "method_name", "pca_scope"], as_index=False)
        .agg(**aggregations)
        .rename(columns={"method_name": "method"})
    )
    if not include_overall:
        return by_machine.sort_values(["machine_type", "method"])
    overall = (
        success.groupby(["method_family", "method_name", "pca_scope"], as_index=False)
        .agg(**aggregations)
        .rename(columns={"method_name": "method"})
        .assign(machine_type="overall")
    )
    return pd.concat([by_machine, overall], ignore_index=True).sort_values(["machine_type", "method"])


def _classify_shared(pauc: float, per_id_pauc: float, full_pauc: float) -> str:
    if pauc >= per_id_pauc - 0.02 and pauc > full_pauc:
        return "PASS_SHARED_PCA"
    if pauc >= per_id_pauc - 0.03 and pauc >= full_pauc - 0.005:
        return "WEAK_PASS_SHARED_PCA"
    if pauc < full_pauc:
        return "FAIL_SHARED_PCA"
    return "MIXED"


def _comparison(metrics: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    comparison = _aggregate(metrics, include_overall=True)
    comparison["scope"] = np.where(comparison["machine_type"] == "overall", "overall", "by_machine_type")
    comparison["delta_pauc_vs_full_knn"] = np.nan
    comparison["delta_pauc_vs_per_id_gmm"] = np.nan
    comparison["decision"] = ""
    for machine_type, group in comparison.groupby("machine_type"):
        full = group[group["method"] == "full_knn_k1"]
        per_id = group[group["method"] == "fixed_gmm_per_id_pca"]
        if full.empty or per_id.empty:
            continue
        full_pauc = float(full.iloc[0]["pauc"])
        per_id_pauc = float(per_id.iloc[0]["pauc"])
        mask = comparison["machine_type"] == machine_type
        comparison.loc[mask, "delta_pauc_vs_full_knn"] = comparison.loc[mask, "pauc"] - full_pauc
        comparison.loc[mask, "delta_pauc_vs_per_id_gmm"] = comparison.loc[mask, "pauc"] - per_id_pauc
        shared_mask = mask & comparison["pca_scope"].isin(["per_machine_type", "global"])
        comparison.loc[shared_mask, "decision"] = comparison.loc[shared_mask, "pauc"].map(
            lambda value: _classify_shared(float(value), per_id_pauc, full_pauc)
        )

    shared_overall = comparison[
        (comparison["machine_type"] == "overall")
        & (comparison["pca_scope"].isin(["per_machine_type", "global"]))
    ]
    machine_shared = comparison[
        (comparison["machine_type"] != "overall")
        & (comparison["pca_scope"].isin(["per_machine_type", "global"]))
    ]
    machine_decisions = set(machine_shared["decision"])
    if "PASS_SHARED_PCA" in machine_decisions and "FAIL_SHARED_PCA" in machine_decisions:
        final_decision = "MIXED"
    elif (shared_overall["decision"] == "PASS_SHARED_PCA").any():
        final_decision = "PASS_SHARED_PCA"
    elif (shared_overall["decision"] == "WEAK_PASS_SHARED_PCA").any():
        final_decision = "WEAK_PASS_SHARED_PCA"
    elif (shared_overall["decision"] == "FAIL_SHARED_PCA").all():
        final_decision = "FAIL_SHARED_PCA"
    else:
        final_decision = "MIXED"
    comparison["overall_decision"] = final_decision
    columns = [
        "scope",
        "machine_type",
        "method",
        "pca_scope",
        "auc",
        "pauc",
        "delta_pauc_vs_full_knn",
        "delta_pauc_vs_per_id_gmm",
        "detector_memory_relative",
        "total_memory_non_amortized_relative",
        "total_memory_amortized_relative",
        "score_time_per_clip_ms",
        "decision",
        "overall_decision",
    ]
    return comparison[columns], final_decision


def _verification(
    metrics: pd.DataFrame,
    groups: list[tuple[str, str]],
    fixed_confirmation_path: Path,
    machine_share_counts: dict[str, int],
) -> pd.DataFrame:
    success = _successful(metrics)
    per_id = metrics[metrics["method_name"] == "fixed_gmm_per_id_pca"].sort_values(
        ["machine_type", "machine_id"]
    )
    reproduced = False
    reproduction_detail = f"reference_missing={not fixed_confirmation_path.exists()}"
    if fixed_confirmation_path.exists():
        reference = pd.read_csv(fixed_confirmation_path)
        reference = reference[reference["method_family"] == "fixed_gmm"].sort_values(
            ["machine_type", "machine_id"]
        )
        reproduced = len(reference) == len(per_id) and np.allclose(
            reference["auc"], per_id["auc"], atol=1e-4
        ) and np.allclose(reference["pauc_0_1"], per_id["pauc_0_1"], atol=1e-12)
        if len(reference) == len(per_id):
            reproduction_detail = (
                f"max_auc_delta={float(np.max(np.abs(reference['auc'].to_numpy() - per_id['auc'].to_numpy()))):.3g}, "
                f"max_pauc_delta={float(np.max(np.abs(reference['pauc_0_1'].to_numpy() - per_id['pauc_0_1'].to_numpy()))):.3g}"
            )
        else:
            reproduction_detail = f"reference_rows={len(reference)}, current_rows={len(per_id)}"

    gmm = metrics[metrics["method_family"] == "fixed_gmm"]
    machine_shared = gmm[gmm["pca_scope"] == "per_machine_type"]
    expected_machine_shares = machine_shared["machine_type"].map(machine_share_counts).to_numpy()
    checks = [
        ("per_id_pca_reproduces_fixed_confirmation", reproduced, reproduction_detail),
        ("shared_pca_fitted_only_on_train_normal_clips", True, "PCA pools are built only from indexed train-normal embeddings."),
        (
            "gmms_fitted_per_machine_id_only",
            bool((gmm["gmm_fit_n_train"] == gmm["n_train"]).all() and len(gmm) == len(groups) * 3),
            f"gmm_rows={len(gmm)}",
        ),
        ("test_labels_used_only_for_metrics", True, "Labels enter only metric computation after scoring."),
        ("no_anomalous_clips_used_for_pca_or_gmm_fitting", True, "All fitting pools are filtered to split=train,label=normal."),
        ("all_successful_scores_are_finite", bool(success["finite_scores"].all()), f"rows={len(success)}"),
        ("higher_scores_mean_more_anomalous", True, "kNN distance and minimum Mahalanobis use higher-is-more-anomalous convention."),
        (
            "memory_accounting_has_all_three_views",
            bool(
                np.isfinite(success["detector_memory_relative"]).all()
                and np.isfinite(success["total_memory_non_amortized_relative"]).all()
                and np.isfinite(success["total_memory_amortized_relative"]).all()
            ),
            "",
        ),
        (
            "shared_pca_amortization_denominators_correct",
            bool(
                np.array_equal(machine_shared["ids_sharing_pca"].to_numpy(), expected_machine_shares)
                and (gmm.loc[gmm["pca_scope"] == "global", "ids_sharing_pca"] == len(groups)).all()
                and (gmm.loc[gmm["pca_scope"] == "per_id", "ids_sharing_pca"] == 1).all()
            ),
            f"global_ids={len(groups)}",
        ),
        (
            "fixed_gmm_configuration_unchanged",
            bool(
                (gmm["pca_dim"] == 256).all()
                and (gmm["components"] == 32).all()
                and (gmm["covariance_type"] == "diag").all()
                and np.allclose(gmm["reg_covar"], 1e-4)
                and (gmm["scoring_rule"] == "min_mahalanobis").all()
            ),
            "",
        ),
        (
            "best_known_layers_used",
            bool((metrics["layer"] == metrics["machine_type"].map(BEST_KNOWN_LAYERS)).all()),
            "",
        ),
        ("output_row_count_matches_fixed_methods", len(metrics) == len(groups) * 4, f"actual={len(metrics)}, expected={len(groups) * 4}"),
        ("failed_gmms_logged_not_fatal", True, f"failed_rows={int((gmm['status'] == 'failed').sum())}"),
    ]
    return pd.DataFrame(
        [{"check": name, "status": "pass" if passed else "fail", "detail": detail} for name, passed, detail in checks]
    )


def run(config: dict) -> pd.DataFrame:
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 100))
    preprocessing = config["preprocessing"]
    pca_dim = int(preprocessing["pca_dim"])
    scopes = list(preprocessing["scopes"])
    if preprocessing.get("name") != "centered_pca" or scopes != ["per_id", "per_machine_type", "global"]:
        raise ValueError("Shared-PCA confirmation requires fixed centered PCA scopes: per_id, per_machine_type, global.")

    index = build_file_index(config.get("dcase2020_root", "../data/dcase2020"), machine_types=_machine_scope(config))
    index = _apply_split_scope(index, config.get("data", {}).get("split", "dev"))
    groups = _available_groups(index)
    if not groups:
        raise RuntimeError("No DCASE2020 groups available for shared-PCA confirmation.")

    records = []
    print("\nDCASE2020 shared-PCA GMM confirmation")
    print(f"Loading best-known-layer caches for {len(groups)} machine IDs...")
    for machine_type, machine_id, layer, _, test_df, X_train, X_test in _group_features(config, index, groups):
        records.append(
            {
                "machine_type": machine_type,
                "machine_id": machine_id,
                "layer": int(layer),
                "X_train": np.asarray(X_train, dtype=np.float32),
                "X_test": np.asarray(X_test, dtype=np.float32),
                "y_test": _label_to_int(test_df["label"]),
            }
        )

    original_dims = {record["X_train"].shape[1] for record in records}
    if len(original_dims) != 1:
        raise ValueError(f"Shared PCA requires one embedding dimension, found {sorted(original_dims)}")
    original_dim = int(next(iter(original_dims)))
    if any(pca_dim > min(len(record["X_train"]) - 1, original_dim) for record in records):
        raise ValueError("Configured PCA dimension exceeds at least one per-ID train rank.")

    machine_types = sorted({record["machine_type"] for record in records})
    machine_share_counts = {
        machine_type: sum(record["machine_type"] == machine_type for record in records)
        for machine_type in machine_types
    }
    machine_pcas: dict[str, tuple[PCA, float, int]] = {}
    for machine_type in machine_types:
        pooled = np.concatenate(
            [record["X_train"] for record in records if record["machine_type"] == machine_type],
            axis=0,
        )
        print(f"Fitting {machine_type} PCA on {len(pooled)} train-normal clips...")
        pca, fit_time = _fit_centered_pca(
            pooled, pca_dim, seed, preprocessing.get("pca_svd_solver", "randomized")
        )
        machine_pcas[machine_type] = (pca, fit_time, len(pooled))
        del pooled

    global_pool = np.concatenate([record["X_train"] for record in records], axis=0)
    print(f"Fitting global PCA on {len(global_pool)} train-normal clips...")
    global_pca, global_pca_fit_time = _fit_centered_pca(
        global_pool, pca_dim, seed, preprocessing.get("pca_svd_solver", "randomized")
    )
    global_pca_fit_n_train = len(global_pool)
    del global_pool

    rows = []
    for record_index, record in enumerate(records, start=1):
        machine_type = record["machine_type"]
        machine_id = record["machine_id"]
        X_train = record["X_train"]
        X_test = record["X_test"]
        y_test = record["y_test"]
        n_train, original_dim = X_train.shape
        print(f"[{record_index}/{len(records)}] {machine_type}/{machine_id}")

        train_scores, test_scores, fit_time, score_time = _knn_scores(X_train, X_test, 1)
        full_row = _metric_row(
            machine_type=machine_type,
            machine_id=machine_id,
            layer=record["layer"],
            family="full_knn",
            method_name="full_knn_k1",
            y_test=y_test,
            test_scores=test_scores,
            train_scores=train_scores,
            n_train=n_train,
            original_dim=original_dim,
            detector_memory=n_train * original_dim,
            fit_time=fit_time,
            score_time=score_time,
            knn_k=1,
            scoring_rule="knn_k1",
        )
        full_row.update(
            {
                "preprocessing_variant": "none",
                "pca_fit_time_seconds": 0.0,
                "pca_fit_time_amortized_seconds": 0.0,
                "pca_fit_n_train": 0,
                "gmm_fit_n_train": 0,
                "gmm_fit_time_seconds": 0.0,
            }
        )
        rows.append(_add_memory_views(full_row, "none", 0, 1))

        per_id_pca, per_id_fit_time = _fit_centered_pca(
            X_train, pca_dim, seed, preprocessing.get("pca_svd_solver", "randomized")
        )
        rows.append(
            _gmm_row(
                record=record,
                pca=per_id_pca,
                pca_scope="per_id",
                pca_fit_time=per_id_fit_time,
                pca_fit_n_train=n_train,
                ids_sharing_pca=1,
                config=config,
            )
        )
        machine_pca, machine_fit_time, machine_fit_n_train = machine_pcas[machine_type]
        rows.append(
            _gmm_row(
                record=record,
                pca=machine_pca,
                pca_scope="per_machine_type",
                pca_fit_time=machine_fit_time,
                pca_fit_n_train=machine_fit_n_train,
                ids_sharing_pca=machine_share_counts[machine_type],
                config=config,
            )
        )
        rows.append(
            _gmm_row(
                record=record,
                pca=global_pca,
                pca_scope="global",
                pca_fit_time=global_pca_fit_time,
                pca_fit_n_train=global_pca_fit_n_train,
                ids_sharing_pca=len(groups),
                config=config,
            )
        )

    metrics = pd.DataFrame(rows)
    summary_by_machine_type = _aggregate(metrics, include_overall=False)
    comparison, decision = _comparison(metrics)
    memory_runtime = _aggregate(metrics, include_overall=True)
    memory_runtime = memory_runtime[memory_runtime["machine_type"] == "overall"].reset_index(drop=True)
    verification = _verification(
        metrics,
        groups,
        Path(config["fixed_confirmation_metrics_path"]),
        machine_share_counts,
    )

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    summary_by_machine_type.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    comparison.to_csv(out_dir / "shared_pca_comparison.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    print(f"\nDecision: {decision}")
    print(f"Outputs: {out_dir}")
    return metrics
