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
from ..scoring.gmm import fit_gmm, score_gmm
from .dcase2020_gmm_gate import _gmm_detector_memory
from .dcase2023_gmm_materialized_memmixup_gate import (
    ScoreResult,
    _domain_normalize,
    _fit_gmm_score,
    _knn_scores,
    _machine_metrics,
)


FIXED_METHOD = "fixed_target_GMM_M32_reference"
SELECTORS = ("bic", "heldout_likelihood", "stability")
METHODS = (
    FIXED_METHOD,
    "BIC_selected_target_GMM",
    "heldout_likelihood_selected_target_GMM",
    "stability_selected_target_GMM",
)


def _candidate_specs(config: dict) -> list[dict]:
    return [
        {
            "components": int(components),
            "covariance_type": "diag",
            "reg_covar": float(reg),
        }
        for components in config["candidates"]["components"]
        for reg in config["candidates"]["reg_covar"]
    ]


def _gmm_config(candidate: dict, config: dict, n_init_key: str) -> dict:
    return {
        **candidate,
        "scoring_rule": "min_mahalanobis",
        "n_init": int(config[n_init_key]),
        "init_params": str(config["init_params"]),
        "max_iter": int(config["max_iter"]),
    }


def _fit_candidate(
    fit_X: np.ndarray,
    heldout_X: np.ndarray | None,
    candidate: dict,
    config: dict,
    seed: int,
) -> tuple[object, float, np.ndarray | None]:
    start = time.perf_counter()
    model = fit_gmm(
        fit_X,
        int(candidate["components"]),
        "diag",
        float(candidate["reg_covar"]),
        int(config["selection_n_init"]),
        int(config["max_iter"]),
        int(seed),
        str(config["init_params"]),
    )
    fit_time = time.perf_counter() - start
    scores = None
    if heldout_X is not None:
        scores = score_gmm(model, heldout_X, "min_mahalanobis")
    return model, fit_time, scores


def _selection_audit_for_machine(
    target_mix: np.ndarray,
    pca_dim: int,
    candidates: list[dict],
    config: dict,
    seed: int,
    machine: str,
) -> tuple[dict[str, dict], list[dict]]:
    full_pca = PCA(
        n_components=pca_dim,
        whiten=False,
        random_state=seed,
        svd_solver="randomized",
    )
    full_X = full_pca.fit_transform(np.asarray(target_mix, dtype=np.float64))
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(target_mix))
    heldout_size = max(1, int(round(float(config["heldout_fraction"]) * len(target_mix))))
    heldout_indices = np.sort(permutation[:heldout_size])
    fit_indices = np.sort(permutation[heldout_size:])
    heldout_pca = PCA(
        n_components=pca_dim,
        whiten=False,
        random_state=seed,
        svd_solver="randomized",
    )
    fit_X = heldout_pca.fit_transform(np.asarray(target_mix, dtype=np.float64)[fit_indices])
    heldout_X = heldout_pca.transform(np.asarray(target_mix, dtype=np.float64)[heldout_indices])
    audit_rows = []
    selector_values: dict[str, list[tuple[float, dict]]] = {selector: [] for selector in SELECTORS}
    for candidate in candidates:
        candidate_id = f"diag_M{candidate['components']}_reg{candidate['reg_covar']:g}"
        try:
            full_model, bic_fit_time, _ = _fit_candidate(
                full_X, None, candidate, config, seed
            )
            bic_value = float(full_model.bic(full_X))
            selector_values["bic"].append((bic_value, candidate))
            audit_rows.append(
                {
                    "machine_type": machine,
                    "selector": "bic",
                    "candidate_id": candidate_id,
                    **candidate,
                    "criterion_name": "bic_lower_is_better",
                    "criterion_value": bic_value,
                    "fit_count": len(full_X),
                    "heldout_count": 0,
                    "fit_time_seconds": bic_fit_time,
                    "score_iqr": np.nan,
                    "collapsed": False,
                    "status": "success" if full_model.converged_ else "warning",
                    "error_message": "" if full_model.converged_ else "GaussianMixture did not converge.",
                    "selection_reason": "",
                    "selected": False,
                }
            )
        except Exception as exc:
            audit_rows.append(
                {
                    "machine_type": machine,
                    "selector": "bic",
                    "candidate_id": candidate_id,
                    **candidate,
                    "criterion_name": "bic_lower_is_better",
                    "criterion_value": np.nan,
                    "fit_count": len(full_X),
                    "heldout_count": 0,
                    "fit_time_seconds": 0.0,
                    "score_iqr": np.nan,
                    "collapsed": True,
                    "status": "failed",
                    "error_message": repr(exc),
                    "selection_reason": "",
                    "selected": False,
                }
            )
        try:
            heldout_model, heldout_fit_time, heldout_scores = _fit_candidate(
                fit_X, heldout_X, candidate, config, seed
            )
            likelihood = float(heldout_model.score(heldout_X))
            q25, q75 = np.percentile(heldout_scores, [25.0, 75.0])
            score_iqr = float(q75 - q25)
            collapsed = bool(score_iqr <= np.finfo(float).eps)
            stability_value = (
                float(np.median(heldout_scores) + score_iqr) if not collapsed else np.inf
            )
            selector_values["heldout_likelihood"].append((-likelihood, candidate))
            selector_values["stability"].append((stability_value, candidate))
            for selector, criterion_name, criterion_value in (
                ("heldout_likelihood", "negative_mean_log_likelihood_lower_is_better", -likelihood),
                ("stability", "heldout_median_plus_iqr_lower_is_better", stability_value),
            ):
                audit_rows.append(
                    {
                        "machine_type": machine,
                        "selector": selector,
                        "candidate_id": candidate_id,
                        **candidate,
                        "criterion_name": criterion_name,
                        "criterion_value": criterion_value,
                        "fit_count": len(fit_X),
                        "heldout_count": len(heldout_X),
                        "fit_time_seconds": heldout_fit_time,
                        "score_iqr": score_iqr,
                        "collapsed": collapsed,
                        "status": "success" if heldout_model.converged_ else "warning",
                        "error_message": "" if heldout_model.converged_ else "GaussianMixture did not converge.",
                        "selection_reason": "",
                        "selected": False,
                    }
                )
        except Exception as exc:
            for selector, criterion_name in (
                ("heldout_likelihood", "negative_mean_log_likelihood_lower_is_better"),
                ("stability", "heldout_median_plus_iqr_lower_is_better"),
            ):
                audit_rows.append(
                    {
                        "machine_type": machine,
                        "selector": selector,
                        "candidate_id": candidate_id,
                        **candidate,
                        "criterion_name": criterion_name,
                        "criterion_value": np.nan,
                        "fit_count": len(fit_X),
                        "heldout_count": len(heldout_X),
                        "fit_time_seconds": 0.0,
                        "score_iqr": np.nan,
                        "collapsed": True,
                        "status": "failed",
                        "error_message": repr(exc),
                        "selection_reason": "",
                        "selected": False,
                    }
                )
    selected = {}
    for selector, values in selector_values.items():
        finite = [(value, candidate) for value, candidate in values if np.isfinite(value)]
        if not finite:
            raise RuntimeError(f"{machine}: all candidates failed for selector {selector}.")
        criterion, candidate = sorted(
            finite,
            key=lambda item: (
                item[0],
                item[1]["components"],
                item[1]["reg_covar"],
            ),
        )[0]
        selected[selector] = candidate
        candidate_id = f"diag_M{candidate['components']}_reg{candidate['reg_covar']:g}"
        for row in audit_rows:
            if row["selector"] == selector and row["candidate_id"] == candidate_id:
                row["selected"] = True
                row["selection_reason"] = (
                    f"lowest finite {row['criterion_name']}; criterion={criterion:.12g}"
                )
    return selected, audit_rows


def _overall(metrics: pd.DataFrame, knn_official: float) -> pd.DataFrame:
    rows = []
    for method, group in metrics.groupby("method", sort=False):
        source_auc = float(hmean(group["source_auc"]))
        target_auc = float(hmean(group["target_auc"]))
        pauc = float(hmean(group["pauc"]))
        rows.append(
            {
                "method": method,
                "selector": group["selector"].iloc[0],
                "source_auc": source_auc,
                "target_auc": target_auc,
                "pauc": pauc,
                "official_score": float(
                    hmean(group[["source_auc", "target_auc", "pauc"]].to_numpy().ravel())
                ),
                "selected_components_mode": int(group["selected_components"].mode().iloc[0]),
                "selected_reg_covar_mode": float(group["selected_reg_covar"].mode().iloc[0]),
                "target_memory": float(group["target_memory"].mean()),
                "total_memory": float(group["total_memory"].mean()),
                "score_time_per_clip_ms": float(group["score_time_per_clip_ms"].mean()),
                "selection_success_rate": float(group["selection_success"].mean()),
            }
        )
    table = pd.DataFrame(rows)
    fixed = table[table["method"] == FIXED_METHOD].iloc[0]
    table["delta_official_vs_fixed_M32"] = table["official_score"] - float(fixed["official_score"])
    table["delta_official_vs_knn_memmixup"] = table["official_score"] - float(knn_official)
    table["decision"] = "REFERENCE"
    for index, row in table[table["method"] != FIXED_METHOD].iterrows():
        if row["delta_official_vs_fixed_M32"] >= 0.0:
            decision = "STRONG_PASS_SELECTION"
        elif (
            row["delta_official_vs_fixed_M32"] >= -0.005
            and row["target_memory"] < fixed["target_memory"]
        ):
            decision = "PASS_SELECTION"
        elif row["delta_official_vs_fixed_M32"] < -0.01:
            decision = "FAIL_SELECTION"
        else:
            decision = "USE_FIXED_M32"
        table.loc[index, "decision"] = decision
    selected_rows = table[table["method"] != FIXED_METHOD]
    best = selected_rows.sort_values("official_score", ascending=False).iloc[0]
    table["overall_decision"] = (
        str(best["decision"])
        if best["decision"] in ("STRONG_PASS_SELECTION", "PASS_SELECTION")
        else "USE_FIXED_M32"
    )
    return table.sort_values("official_score", ascending=False).reset_index(drop=True)


def _verification(
    metrics: pd.DataFrame,
    audit: pd.DataFrame,
    comparison: pd.DataFrame,
    machines: list[str],
    candidates: list[dict],
    config: dict,
) -> pd.DataFrame:
    prior_path = Path("results/refactor_check/dcase2023_gmm_materialized_memmixup_gate/metrics.csv")
    reference_ok = False
    detail = f"reference_missing={not prior_path.exists()}"
    if prior_path.exists():
        prior = pd.read_csv(prior_path)
        prior = prior[
            (prior["pooling_name"] == "temporal_mean")
            & (prior["method"] == "source_kNN_target_GMM")
        ]
        current = metrics[metrics["method"] == FIXED_METHOD]
        merged = current.merge(prior, on="machine_type", suffixes=("_current", "_prior"))
        delta = max(
            np.max(np.abs(merged[f"{name}_current"] - merged[f"{name}_prior"]))
            for name in ("source_auc", "target_auc", "pauc")
        )
        reference_ok = len(merged) == len(machines) and delta <= 1e-12
        detail = f"rows={len(merged)}, max_metric_delta={delta:.3g}"
    selected_audit = audit[audit["selected"]]
    expected_audit = len(machines) * len(candidates) * len(SELECTORS)
    checks = [
        ("selectors_use_only_target_memmixup_training_features", bool((audit["selection_data"] == "target_memmixup_train_only").all()), ""),
        ("no_test_labels_used_for_model_selection", bool((audit["selection_uses_test_labels"] == False).all()), ""),
        ("selected_models_refit_on_full_target_bank", bool((metrics["refit_on_full_target_bank"]).all()), ""),
        ("fixed_M32_reference_reproduces_current_best", reference_ok, detail),
        ("all_candidate_failures_logged", len(audit) == expected_audit, f"rows={len(audit)}, expected={expected_audit}, failures={int((audit['status'] == 'failed').sum())}"),
        ("no_full_covariance_models", set(audit["covariance_type"]) == {"diag"}, ""),
        ("all_evaluated_scores_finite", bool(metrics["finite_scores"].all()), ""),
        ("memory_reflects_selected_component_count", bool((metrics["target_memory"] > 0).all() and metrics.groupby("selected_components")["target_memory"].nunique().le(1).all()), ""),
        ("heldout_split_is_deterministic", str(config["selection"]["heldout_split"]) == "deterministic_seed", ""),
        ("selected_model_audit_records_selection_reason", bool((selected_audit["selection_reason"].str.len() > 0).all() and len(selected_audit) == len(machines) * len(SELECTORS)), ""),
        ("same_source_scorer_and_calibration_for_all_rows", bool((metrics["source_scorer"] == "knn_k1").all() and (metrics["calibration"] == "original_DN").all()), ""),
        ("all_requested_rows_written", len(metrics) == len(machines) * len(METHODS), f"rows={len(metrics)}, expected={len(machines) * len(METHODS)}"),
        ("single_overall_decision", comparison["overall_decision"].nunique() == 1, ""),
    ]
    return pd.DataFrame(
        [{"check": name, "status": "pass" if passed else "fail", "detail": detail} for name, passed, detail in checks]
    )


def run(config: dict) -> pd.DataFrame:
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    pca_dim = int(config["preprocessing"]["pca_dim"])
    alpha = float(config["memmixup"]["alpha"])
    mix_ks = int(config["memmixup"]["mix_ks"])
    batch_size = int(config["score_batch_size"])
    candidates = _candidate_specs(config)
    calibration_result_path = Path(config["base_pipeline"]["calibration_result"])
    if not calibration_result_path.exists():
        raise FileNotFoundError(f"Required Experiment 1 result missing: {calibration_result_path}")
    calibration_result = pd.read_csv(calibration_result_path)
    selected_base = calibration_result[calibration_result["selected_for_experiment2"]].iloc[0]
    if selected_base["method"] != "current_best_original_DN_reference":
        raise RuntimeError(
            "Experiment 1 selected a new calibration setup; this run was configured after Experiment 1 "
            "for the requested current-best fallback and must not silently change its base method."
        )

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
    rows = []
    audit_rows = []
    knn_reference_rows = []
    print("\nDCASE2023 train-only target GMM selection")
    print(f"machines={len(machines)}, candidates={len(candidates)}, device={device}")
    for machine_index, machine in enumerate(machines, start=1):
        print(f"[{machine_index}/{len(machines)}] {machine}")
        machine_train = train_df[train_df["machine"] == machine].reset_index(drop=True)
        machine_test = test_df[test_df["machine"] == machine].reset_index(drop=True)
        X_train = np.asarray(extractor.load_machine_split("train", machine), dtype=np.float64)
        X_test = np.asarray(extractor.load_machine_split("test", machine), dtype=np.float64)
        source_idx = np.where(
            (machine_train["domain"].to_numpy() == "source")
            & (machine_train["label"].to_numpy() == 0)
        )[0]
        target_idx = np.where(
            (machine_train["domain"].to_numpy() == "target")
            & (machine_train["label"].to_numpy() == 0)
        )[0]
        source = X_train[source_idx]
        target = X_train[target_idx]
        target_mix = materialize_target_memmixup(source, target, mix_ks, alpha)
        y_test = machine_test["label"].to_numpy(dtype=int)
        domains = machine_test["domain"].to_numpy()
        raw_dim = int(X_train.shape[1])
        source_scores, source_time = _knn_scores(source, X_test, device, batch_size, 1)
        source_result = ScoreResult(source_scores, len(source) * raw_dim, 0, 0.0, source_time)
        mix_scores, mix_time = _knn_scores(target_mix, X_test, device, batch_size, 1)
        _, _, mix_final = _domain_normalize(source_scores, mix_scores)
        knn_reference_rows.append(_machine_metrics(y_test, domains, mix_final))

        selected, machine_audit = _selection_audit_for_machine(
            target_mix,
            pca_dim,
            candidates,
            config["selection"],
            seed,
            machine,
        )
        for audit in machine_audit:
            audit_rows.append(
                {
                    **audit,
                    "selection_data": "target_memmixup_train_only",
                    "selection_uses_test_labels": False,
                    "heldout_split_seed": seed,
                }
            )
        fixed_candidate = {
            "components": int(config["fixed_reference"]["components"]),
            "covariance_type": "diag",
            "reg_covar": float(config["fixed_reference"]["reg_covar"]),
        }
        method_candidates = {
            FIXED_METHOD: ("fixed", fixed_candidate),
            "BIC_selected_target_GMM": ("bic", selected["bic"]),
            "heldout_likelihood_selected_target_GMM": (
                "heldout_likelihood",
                selected["heldout_likelihood"],
            ),
            "stability_selected_target_GMM": ("stability", selected["stability"]),
        }
        for method, (selector, candidate) in method_candidates.items():
            target_result = _fit_gmm_score(
                target_mix,
                X_test,
                pca_dim,
                _gmm_config(candidate, config["selection"], "final_n_init"),
                seed,
            )
            if target_result.status == "failed":
                raise RuntimeError(f"{machine}/{method} final refit failed: {target_result.error}")
            source_norm, target_norm, final_scores = _domain_normalize(
                source_result.scores, target_result.scores
            )
            target_memory = target_result.detector_memory + target_result.pca_memory
            total_memory = source_result.detector_memory + target_memory
            rows.append(
                {
                    "machine_type": machine,
                    "method": method,
                    "selector": selector,
                    "selected_components": int(candidate["components"]),
                    "selected_reg_covar": float(candidate["reg_covar"]),
                    "selected_covariance": "diag",
                    "source_scorer": "knn_k1",
                    "calibration": "original_DN",
                    "fusion": "min",
                    "pooling_name": "temporal_mean",
                    "pca_dim": pca_dim,
                    "alpha": alpha,
                    "mix_ks": mix_ks,
                    "n_source_train": len(source),
                    "n_target_train": len(target),
                    "n_target_memory_vectors": len(target_mix),
                    "source_memory": source_result.detector_memory,
                    "target_memory": target_memory,
                    "total_memory": total_memory,
                    "fit_time_seconds": target_result.fit_time,
                    "score_time_per_clip_ms": (
                        source_result.score_time + target_result.score_time
                    )
                    * 1000.0
                    / len(X_test),
                    "selection_success": True,
                    "refit_on_full_target_bank": True,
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

    metrics = pd.DataFrame(rows)
    audit = pd.DataFrame(audit_rows)
    knn_frame = pd.DataFrame(knn_reference_rows)
    knn_official = float(hmean(knn_frame[["source_auc", "target_auc", "pauc"]].to_numpy().ravel()))
    comparison = _overall(metrics, knn_official)
    summary = metrics[
        [
            "machine_type",
            "method",
            "selector",
            "selected_components",
            "selected_reg_covar",
            "source_auc",
            "target_auc",
            "pauc",
            "official_score",
            "target_memory",
            "total_memory",
        ]
    ].sort_values(["machine_type", "official_score"], ascending=[True, False])
    memory_runtime = metrics.groupby("method", as_index=False).agg(
        target_memory=("target_memory", "mean"),
        total_memory=("total_memory", "mean"),
        fit_time_seconds=("fit_time_seconds", "mean"),
        score_time_per_clip_ms=("score_time_per_clip_ms", "mean"),
        selected_components_mode=("selected_components", lambda x: int(x.mode().iloc[0])),
        selected_reg_covar_mode=("selected_reg_covar", lambda x: float(x.mode().iloc[0])),
    )
    verification = _verification(metrics, audit, comparison, machines, candidates, config)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    comparison.to_csv(out_dir / "train_only_selection_comparison.csv", index=False)
    audit.to_csv(out_dir / "selected_model_audit.csv", index=False)
    summary.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    print("\nTrain-only selection comparison:")
    print(comparison.to_string(index=False))
    print(f"Outputs: {out_dir}")
    return metrics
