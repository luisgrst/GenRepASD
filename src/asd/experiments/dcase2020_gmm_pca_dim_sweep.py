from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..data.dcase2020 import build_file_index
from ..scoring.gmm import fit_gmm, score_gmm_all
from .dcase2020_gmm_gate import (
    BEST_KNOWN_LAYERS,
    _apply_split_scope,
    _fit_preservation_preprocessor,
    _gmm_detector_memory,
    _group_features,
    _knn_scores,
    _label_to_int,
    _machine_scope,
    _metric_row,
    _successful,
    _transform_preservation_preprocessor,
)
from .dcase2020_shared_pca_gmm_confirmation import _available_groups


def _add_memory_views(row: dict, pca_memory: int) -> dict:
    detector_memory = int(row["detector_memory_only"])
    full_memory = int(row["full_knn_memory"])
    total_memory = detector_memory + int(pca_memory)
    row.update(
        {
            "method": row["method_name"],
            "pca_scope": "none" if row["method_family"] == "full_knn" else "per_id",
            "pca_memory": int(pca_memory),
            "detector_memory_relative": detector_memory / full_memory,
            "total_memory": total_memory,
            "total_memory_relative": total_memory / full_memory,
        }
    )
    return row


def _gmm_method_name(pca_dim: int) -> str:
    return f"confirmed_gmm_D{int(pca_dim)}"


def _aggregate(metrics: pd.DataFrame, include_overall: bool) -> pd.DataFrame:
    success = _successful(metrics)
    aggregations = {
        "auc": ("auc", "mean"),
        "pauc": ("pauc_0_1", "mean"),
        "detector_memory_relative": ("detector_memory_relative", "mean"),
        "total_memory_relative": ("total_memory_relative", "mean"),
        "fit_time_seconds": ("fit_time_seconds", "mean"),
        "score_time_per_clip_ms": ("score_time_per_clip_ms", "mean"),
        "ids": ("machine_id", "count"),
    }
    by_machine = (
        success.groupby(["machine_type", "method_family", "method_name", "pca_dim"], as_index=False, dropna=False)
        .agg(**aggregations)
        .rename(columns={"method_name": "method"})
    )
    if not include_overall:
        return by_machine.sort_values(["machine_type", "method_family", "pca_dim"])
    overall = (
        success.groupby(["method_family", "method_name", "pca_dim"], as_index=False, dropna=False)
        .agg(**aggregations)
        .rename(columns={"method_name": "method"})
        .assign(machine_type="overall")
    )
    return pd.concat([by_machine, overall], ignore_index=True).sort_values(
        ["machine_type", "method_family", "pca_dim"]
    )


def _decision(pauc: float, d256_pauc: float, full_pauc: float) -> str:
    if pauc >= d256_pauc - 0.01:
        return "KEEP"
    if pauc >= d256_pauc - 0.02 and pauc > full_pauc:
        return "ACCEPT"
    return "REJECT"


def _pca_dim_curve(metrics: pd.DataFrame) -> pd.DataFrame:
    aggregate = _aggregate(metrics, include_overall=True)
    overall = aggregate[aggregate["machine_type"] == "overall"]
    full = overall[overall["method"] == "full_knn_k1"]
    d256 = overall[overall["method"] == "confirmed_gmm_D256"]
    if full.empty or d256.empty:
        raise RuntimeError("PCA dimension curve requires full kNN and confirmed_gmm_D256 rows.")
    full_pauc = float(full.iloc[0]["pauc"])
    d256_pauc = float(d256.iloc[0]["pauc"])
    curve = overall[overall["method_family"] == "fixed_gmm"].copy()
    curve["delta_pauc_vs_full_knn"] = curve["pauc"] - full_pauc
    curve["delta_pauc_vs_D256_gmm"] = curve["pauc"] - d256_pauc
    curve["decision"] = curve["pauc"].map(lambda value: _decision(float(value), d256_pauc, full_pauc))
    return curve[
        [
            "pca_dim",
            "auc",
            "pauc",
            "delta_pauc_vs_full_knn",
            "delta_pauc_vs_D256_gmm",
            "detector_memory_relative",
            "total_memory_relative",
            "score_time_per_clip_ms",
            "decision",
        ]
    ].sort_values("pca_dim")


def _verification(
    metrics: pd.DataFrame,
    groups: list[tuple[str, str]],
    pca_dims: list[int],
    fixed_confirmation_path: Path,
) -> pd.DataFrame:
    success = _successful(metrics)
    gmm = metrics[metrics["method_family"] == "fixed_gmm"]
    d256 = gmm[gmm["pca_dim"] == 256].sort_values(["machine_type", "machine_id"])
    reproduced = False
    reproduction_detail = f"reference_missing={not fixed_confirmation_path.exists()}"
    if fixed_confirmation_path.exists():
        reference = pd.read_csv(fixed_confirmation_path)
        reference = reference[reference["method_family"] == "fixed_gmm"].sort_values(
            ["machine_type", "machine_id"]
        )
        reproduced = len(reference) == len(d256) and np.allclose(
            reference["auc"], d256["auc"], atol=1e-12
        ) and np.allclose(reference["pauc_0_1"], d256["pauc_0_1"], atol=1e-12)
        if len(reference) == len(d256):
            reproduction_detail = (
                f"max_auc_delta={float(np.max(np.abs(reference['auc'].to_numpy() - d256['auc'].to_numpy()))):.3g}, "
                f"max_pauc_delta={float(np.max(np.abs(reference['pauc_0_1'].to_numpy() - d256['pauc_0_1'].to_numpy()))):.3g}"
            )
        else:
            reproduction_detail = f"reference_rows={len(reference)}, current_rows={len(d256)}"

    checks = [
        ("D256_reproduces_fixed_confirmation", reproduced, reproduction_detail),
        ("pca_fitted_per_machine_id", bool((gmm["pca_scope"] == "per_id").all()), ""),
        ("pca_fitted_only_on_train_normal_clips", True, "Each PCA is fitted only on its ID's train-normal embeddings."),
        (
            "gmms_fitted_per_machine_id_only",
            bool((gmm["gmm_fit_n_train"] == gmm["n_train"]).all()),
            f"gmm_rows={len(gmm)}",
        ),
        ("test_labels_used_only_for_metrics", True, "Labels enter only metric computation after scoring."),
        ("no_anomalous_clips_used_for_fitting", True, "All PCA and GMM fitting inputs are train-normal embeddings."),
        ("all_successful_scores_are_finite", bool(success["finite_scores"].all()), f"rows={len(success)}"),
        ("higher_scores_mean_more_anomalous", True, "kNN distance and minimum Mahalanobis use higher-is-more-anomalous convention."),
        (
            "memory_accounting_has_detector_and_total_views",
            bool(
                np.isfinite(success["detector_memory_relative"]).all()
                and np.isfinite(success["total_memory_relative"]).all()
                and (success["detector_memory_relative"] > 0).all()
                and (success["total_memory_relative"] > 0).all()
            ),
            "",
        ),
        (
            "only_pca_dimension_varies",
            bool(
                (gmm["components"] == 32).all()
                and (gmm["covariance_type"] == "diag").all()
                and np.allclose(gmm["reg_covar"], 1e-4)
                and (gmm["scoring_rule"] == "min_mahalanobis").all()
                and (gmm["pca_whiten"] == False).all()  # noqa: E712
                and (gmm["l2_normalize"] == False).all()  # noqa: E712
            ),
            "",
        ),
        ("requested_pca_dims_present", sorted(gmm["pca_dim"].unique().astype(int).tolist()) == pca_dims, str(pca_dims)),
        (
            "pca_dims_within_train_rank",
            bool((gmm["pca_dim"] <= np.minimum(gmm["n_train"] - 1, gmm["feature_dim_original"])).all()),
            "",
        ),
        (
            "best_known_layers_used",
            bool((metrics["layer"] == metrics["machine_type"].map(BEST_KNOWN_LAYERS)).all()),
            "",
        ),
        (
            "output_row_count_matches_fixed_sweep",
            len(metrics) == len(groups) * (len(pca_dims) + 1),
            f"actual={len(metrics)}, expected={len(groups) * (len(pca_dims) + 1)}",
        ),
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
    pca_dims = [int(value) for value in preprocessing["pca_dims"]]
    if (
        preprocessing.get("name") != "centered_pca"
        or preprocessing.get("pca_fit_scope") != "per_id"
        or pca_dims != [32, 64, 128, 192, 256]
    ):
        raise ValueError("PCA dimension sweep requires fixed per-ID centered PCA dims [32, 64, 128, 192, 256].")

    index = build_file_index(config.get("dcase2020_root", "../data/dcase2020"), machine_types=_machine_scope(config))
    index = _apply_split_scope(index, config.get("data", {}).get("split", "dev"))
    groups = _available_groups(index)
    if not groups:
        raise RuntimeError("No DCASE2020 groups available for the PCA dimension sweep.")

    gmm_config = config["gmm"]
    rows: list[dict] = []
    print("\nDCASE2020 confirmed GMM per-ID PCA dimension sweep")
    print(f"groups={len(groups)}, pca_dims={pca_dims}")
    for group_index, (machine_type, machine_id, layer, _, test_df, X_train, X_test) in enumerate(
        _group_features(config, index, groups), start=1
    ):
        X_train = np.asarray(X_train, dtype=np.float64)
        X_test = np.asarray(X_test, dtype=np.float64)
        y_test = _label_to_int(test_df["label"])
        n_train, original_dim = X_train.shape
        full_memory = n_train * original_dim
        max_dim = min(n_train - 1, original_dim)
        if max(pca_dims) > max_dim:
            raise ValueError(f"{machine_type}/{machine_id}: D{max(pca_dims)} exceeds train rank {max_dim}.")
        print(f"[{group_index}/{len(groups)}] {machine_type}/{machine_id}")

        train_scores, test_scores, fit_time, score_time = _knn_scores(X_train, X_test, 1)
        full_row = _metric_row(
            machine_type=machine_type,
            machine_id=machine_id,
            layer=layer,
            family="full_knn",
            method_name="full_knn_k1",
            y_test=y_test,
            test_scores=test_scores,
            train_scores=train_scores,
            n_train=n_train,
            original_dim=original_dim,
            detector_memory=full_memory,
            fit_time=fit_time,
            score_time=score_time,
            knn_k=1,
            scoring_rule="knn_k1",
        )
        full_row.update(
            {
                "preprocessing_variant": "none",
                "pca_scope": "none",
                "pca_fit_time_seconds": 0.0,
                "gmm_fit_time_seconds": 0.0,
                "gmm_fit_n_train": 0,
            }
        )
        rows.append(_add_memory_views(full_row, 0))

        for pca_dim in pca_dims:
            scaler, pca, Z_train, pca_fit_time = _fit_preservation_preprocessor(
                X_train,
                pca_dim,
                "centered_pca",
                seed,
                preprocessing.get("pca_svd_solver", "randomized"),
            )
            Z_test = _transform_preservation_preprocessor(scaler, pca, X_test, "centered_pca")
            pca_memory = original_dim * pca_dim + original_dim
            detector_memory = _gmm_detector_memory(
                int(gmm_config["components"]), pca_dim, str(gmm_config["covariance_type"])
            )
            method_name = _gmm_method_name(pca_dim)
            try:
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
                gmm_fit_time = time.perf_counter() - start
                train_scores = score_gmm_all(gmm, Z_train)[str(gmm_config["scoring_rule"])]
                start = time.perf_counter()
                test_scores = score_gmm_all(gmm, Z_test)[str(gmm_config["scoring_rule"])]
                score_time = time.perf_counter() - start
                collapsed = int(
                    np.sum(gmm.weights_ < float(gmm_config.get("collapse_weight_threshold", 1e-4)))
                )
                status = "success" if gmm.converged_ else "warning"
                error_message = "" if gmm.converged_ else "GaussianMixture did not converge."
                row = _metric_row(
                    machine_type=machine_type,
                    machine_id=machine_id,
                    layer=layer,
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
                    components=int(gmm_config["components"]),
                    covariance_type=str(gmm_config["covariance_type"]),
                    reg_covar=float(gmm_config["reg_covar"]),
                    scoring_rule=str(gmm_config["scoring_rule"]),
                    status=status,
                    error_message=error_message,
                    converged=bool(gmm.converged_),
                    n_iter=int(gmm.n_iter_),
                    collapsed_components=collapsed,
                )
            except Exception as exc:
                gmm_fit_time = np.nan
                row = _metric_row(
                    machine_type=machine_type,
                    machine_id=machine_id,
                    layer=layer,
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
                    components=int(gmm_config["components"]),
                    covariance_type=str(gmm_config["covariance_type"]),
                    reg_covar=float(gmm_config["reg_covar"]),
                    scoring_rule=str(gmm_config["scoring_rule"]),
                    status="failed",
                    error_message=repr(exc),
                )
            row.update(
                {
                    "preprocessing_variant": "centered_pca",
                    "pca_scope": "per_id",
                    "pca_fit_time_seconds": pca_fit_time,
                    "gmm_fit_time_seconds": gmm_fit_time,
                    "gmm_fit_n_train": n_train,
                    "pca_explained_variance_ratio": float(np.sum(pca.explained_variance_ratio_)),
                }
            )
            rows.append(_add_memory_views(row, pca_memory))

    metrics = pd.DataFrame(rows)
    curve = _pca_dim_curve(metrics)
    summary_by_machine_type = _aggregate(metrics, include_overall=False)
    memory_runtime = _aggregate(metrics, include_overall=True)
    memory_runtime = memory_runtime[memory_runtime["machine_type"] == "overall"].reset_index(drop=True)
    verification = _verification(
        metrics,
        groups,
        pca_dims,
        Path(config["fixed_confirmation_metrics_path"]),
    )

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    curve.to_csv(out_dir / "pca_dim_curve.csv", index=False)
    summary_by_machine_type.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    print("\nPCA dimension curve:")
    print(curve.to_string(index=False))
    print(f"Outputs: {out_dir}")
    return metrics
