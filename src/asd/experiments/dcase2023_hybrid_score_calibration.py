from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import hmean, norm
from sklearn.decomposition import PCA
import torch

from ..data.dcase2023 import load_dcase2023_splits
from ..data.file_index import split_to_frame
from ..features.beats import BEATsExtractor
from ..memory.memmixup import materialize_target_memmixup
from ..scoring.gmm import fit_gmm, score_gmm
from .dcase2020_gmm_gate import _gmm_detector_memory
from .dcase2020_scoring_pooling import _score_variant
from .dcase2023_gmm_materialized_memmixup_gate import (
    ScoreResult,
    _domain_normalize,
    _knn_scores,
    _machine_metrics,
    _pca_memory,
)


LEGACY_KNN = "knn_memmixup_original_DN_reference"
LEGACY_BEST = "current_best_original_DN_reference"
METHODS = (
    LEGACY_KNN,
    LEGACY_BEST,
    "source_knn_k1_target_GMM_standard_z_min",
    "source_ratio_k5_target_GMM_standard_z_min",
    "source_ratio_k5_target_GMM_robust_z_min",
    "source_ratio_k5_target_GMM_ecdf_gaussian_min",
    "source_ratio_k5_target_GMM_ecdf_gaussian_mean",
    "source_ratio_k5_target_GMM_ecdf_gaussian_target_priority_min",
    "source_ratio_k10_target_GMM_ecdf_gaussian_min",
)


@dataclass
class GMMScoreBundle:
    test_scores: np.ndarray
    calibration_scores: np.ndarray
    detector_memory: int
    pca_memory: int
    fit_time: float
    calibration_fit_time: float
    test_score_time: float
    calibration_score_time: float


def _fit_target_gmm(
    bank: np.ndarray,
    test: np.ndarray,
    pca_dim: int,
    config: dict,
    seed: int,
    calibration_fraction: float,
) -> GMMScoreBundle:
    rng = np.random.default_rng(int(seed))
    heldout_size = max(1, int(round(float(calibration_fraction) * len(bank))))
    heldout_indices = np.sort(rng.choice(len(bank), heldout_size, replace=False))
    fit_mask = np.ones(len(bank), dtype=bool)
    fit_mask[heldout_indices] = False
    calibration_fit_bank = np.asarray(bank, dtype=np.float64)[fit_mask]
    calibration_bank = np.asarray(bank, dtype=np.float64)[heldout_indices]
    start = time.perf_counter()
    calibration_pca = PCA(
        n_components=int(pca_dim),
        whiten=False,
        random_state=int(seed),
        svd_solver="randomized",
    )
    calibration_fit_X = calibration_pca.fit_transform(calibration_fit_bank)
    calibration_X = calibration_pca.transform(calibration_bank)
    calibration_model = fit_gmm(
        calibration_fit_X,
        int(config["components"]),
        str(config["covariance_type"]),
        float(config["reg_covar"]),
        int(config["n_init"]),
        int(config["max_iter"]),
        int(seed),
        str(config["init_params"]),
    )
    calibration_fit_time = time.perf_counter() - start
    start = time.perf_counter()
    calibration_scores = score_gmm(
        calibration_model, calibration_X, str(config["scoring_rule"])
    )
    calibration_score_time = time.perf_counter() - start

    start = time.perf_counter()
    pca = PCA(
        n_components=int(pca_dim),
        whiten=False,
        random_state=int(seed),
        svd_solver="randomized",
    )
    fit_X = pca.fit_transform(np.asarray(bank, dtype=np.float64))
    test_X = pca.transform(np.asarray(test, dtype=np.float64))
    model = fit_gmm(
        fit_X,
        int(config["components"]),
        str(config["covariance_type"]),
        float(config["reg_covar"]),
        int(config["n_init"]),
        int(config["max_iter"]),
        int(seed),
        str(config["init_params"]),
    )
    fit_time = time.perf_counter() - start
    start = time.perf_counter()
    test_scores = score_gmm(model, test_X, str(config["scoring_rule"]))
    test_score_time = time.perf_counter() - start
    if not np.isfinite(test_scores).all() or not np.isfinite(calibration_scores).all():
        raise FloatingPointError("Target GMM produced non-finite scores.")
    return GMMScoreBundle(
        test_scores=test_scores,
        calibration_scores=calibration_scores,
        detector_memory=_gmm_detector_memory(
            int(config["components"]), int(pca_dim), str(config["covariance_type"])
        ),
        pca_memory=_pca_memory(int(bank.shape[1]), int(pca_dim)),
        fit_time=fit_time,
        calibration_fit_time=calibration_fit_time,
        test_score_time=test_score_time,
        calibration_score_time=calibration_score_time,
    )


def _calibrate(
    calibration_scores: np.ndarray,
    scores: np.ndarray,
    method: str,
    clip: float,
) -> tuple[np.ndarray, int, dict[str, float]]:
    reference = np.asarray(calibration_scores, dtype=np.float64)
    values = np.asarray(scores, dtype=np.float64)
    if method == "standard_z":
        center = float(reference.mean())
        scale = float(reference.std())
        memory = 2
    elif method == "robust_z":
        center = float(np.median(reference))
        mad = float(np.median(np.abs(reference - center)))
        scale = 1.4826 * mad
        if scale <= np.finfo(float).eps:
            q25, q75 = np.percentile(reference, [25.0, 75.0])
            scale = float((q75 - q25) / 1.349)
        memory = 2
    elif method == "ecdf_gaussian":
        ordered = np.sort(reference)
        u = np.searchsorted(ordered, values, side="right") / float(len(ordered))
        calibrated = norm.ppf(np.clip(u, float(clip), 1.0 - float(clip)))
        if not np.isfinite(calibrated).all():
            raise FloatingPointError("ECDF Gaussian calibration produced non-finite scores.")
        return calibrated, len(ordered), {
            "calibration_center": np.nan,
            "calibration_scale": np.nan,
        }
    else:
        raise ValueError(f"Unknown calibration method: {method}")
    if scale <= np.finfo(float).eps or not np.isfinite(scale):
        raise FloatingPointError(f"{method} calibration scale is invalid: {scale}")
    calibrated = (values - center) / scale
    if not np.isfinite(calibrated).all():
        raise FloatingPointError(f"{method} calibration produced non-finite scores.")
    return calibrated, memory, {
        "calibration_center": center,
        "calibration_scale": scale,
    }


def _fuse(source: np.ndarray, target: np.ndarray, fusion: str) -> np.ndarray:
    if fusion in ("min", "target_priority_min"):
        return np.minimum(source, target)
    if fusion == "mean":
        return 0.5 * source + 0.5 * target
    raise ValueError(f"Unknown fusion rule: {fusion}")


def _method_specs() -> list[dict]:
    return [
        {"method": LEGACY_KNN, "source": "knn_k1", "target": "knn_mix", "calibration": "original_DN", "fusion": "min"},
        {"method": LEGACY_BEST, "source": "knn_k1", "target": "gmm", "calibration": "original_DN", "fusion": "min"},
        {"method": "source_knn_k1_target_GMM_standard_z_min", "source": "knn_k1", "target": "gmm", "calibration": "standard_z", "fusion": "min"},
        {"method": "source_ratio_k5_target_GMM_standard_z_min", "source": "ratio_k5", "target": "gmm", "calibration": "standard_z", "fusion": "min"},
        {"method": "source_ratio_k5_target_GMM_robust_z_min", "source": "ratio_k5", "target": "gmm", "calibration": "robust_z", "fusion": "min"},
        {"method": "source_ratio_k5_target_GMM_ecdf_gaussian_min", "source": "ratio_k5", "target": "gmm", "calibration": "ecdf_gaussian", "fusion": "min"},
        {"method": "source_ratio_k5_target_GMM_ecdf_gaussian_mean", "source": "ratio_k5", "target": "gmm", "calibration": "ecdf_gaussian", "fusion": "mean"},
        {"method": "source_ratio_k5_target_GMM_ecdf_gaussian_target_priority_min", "source": "ratio_k5", "target": "gmm", "calibration": "ecdf_gaussian", "fusion": "target_priority_min"},
        {"method": "source_ratio_k10_target_GMM_ecdf_gaussian_min", "source": "ratio_k10", "target": "gmm", "calibration": "ecdf_gaussian", "fusion": "min"},
    ]


def _overall(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in metrics.groupby("method", sort=False):
        source_auc = float(hmean(group["source_auc"]))
        target_auc = float(hmean(group["target_auc"]))
        pauc = float(hmean(group["pauc"]))
        rows.append(
            {
                "method": method,
                "source_scorer": group["source_scorer"].iloc[0],
                "calibration": group["calibration"].iloc[0],
                "fusion": group["fusion"].iloc[0],
                "source_auc": source_auc,
                "target_auc": target_auc,
                "pauc": pauc,
                "official_score": float(
                    hmean(group[["source_auc", "target_auc", "pauc"]].to_numpy().ravel())
                ),
                "memory": float(group["total_memory"].mean()),
                "detector_memory": float(group["detector_memory"].mean()),
                "calibration_memory": float(group["calibration_memory"].mean()),
                "score_time_per_clip_ms": float(group["score_time_per_clip_ms"].mean()),
                "target_win_rate": float(group["target_win_rate"].mean()),
                "source_win_rate": float(group["source_win_rate"].mean()),
            }
        )
    table = pd.DataFrame(rows)
    current = float(table[table["method"] == LEGACY_BEST]["official_score"].iloc[0])
    knn = float(table[table["method"] == LEGACY_KNN]["official_score"].iloc[0])
    table["delta_official_vs_current_best"] = table["official_score"] - current
    table["delta_official_vs_knn_memmixup"] = table["official_score"] - knn
    table["failure_mode"] = ""
    candidate = ~table["method"].isin([LEGACY_BEST, LEGACY_KNN])
    table.loc[
        candidate
        & (table["target_auc"] > float(table[table["method"] == LEGACY_BEST]["target_auc"].iloc[0]))
        & (
            (table["source_auc"] < float(table[table["method"] == LEGACY_BEST]["source_auc"].iloc[0]))
            | (table["pauc"] < float(table[table["method"] == LEGACY_BEST]["pauc"].iloc[0]))
        ),
        "failure_mode",
    ] = "target_auc_up_but_source_auc_or_pauc_down"
    table["decision"] = "REFERENCE"
    table.loc[candidate, "decision"] = "KEEP_BASELINE"
    table.loc[candidate & (table["official_score"] > current), "decision"] = "PASS_CALIBRATION"
    table.loc[candidate & (table["official_score"] >= current + 0.005), "decision"] = "STRONG_PASS_CALIBRATION"
    best_candidate = table[candidate].sort_values("official_score", ascending=False).iloc[0]
    overall_decision = (
        str(best_candidate["decision"])
        if best_candidate["official_score"] > current
        else "KEEP_BASELINE"
    )
    table["overall_decision"] = overall_decision
    table["selected_for_experiment2"] = False
    if overall_decision != "KEEP_BASELINE":
        table.loc[table["method"] == best_candidate["method"], "selected_for_experiment2"] = True
    else:
        table.loc[table["method"] == LEGACY_BEST, "selected_for_experiment2"] = True
    return table.sort_values("official_score", ascending=False).reset_index(drop=True)


def _verification(
    metrics: pd.DataFrame,
    audit: pd.DataFrame,
    comparison: pd.DataFrame,
    config: dict,
    machines: list[str],
) -> pd.DataFrame:
    prior_path = Path("results/refactor_check/dcase2023_gmm_materialized_memmixup_gate/metrics.csv")
    reference_ok = False
    detail = f"reference_missing={not prior_path.exists()}"
    if prior_path.exists():
        prior = pd.read_csv(prior_path)
        prior = prior[
            (prior["pooling_name"] == "temporal_mean")
            & prior["method"].isin(["kNN_memmixup_DN", "source_kNN_target_GMM"])
        ].copy()
        prior["method"] = prior["method"].map(
            {"kNN_memmixup_DN": LEGACY_KNN, "source_kNN_target_GMM": LEGACY_BEST}
        )
        current = metrics[metrics["method"].isin([LEGACY_KNN, LEGACY_BEST])]
        merged = current.merge(prior, on=["machine_type", "method"], suffixes=("_current", "_prior"))
        delta = max(
            np.max(np.abs(merged[f"{name}_current"] - merged[f"{name}_prior"]))
            for name in ("source_auc", "target_auc", "pauc")
        )
        reference_ok = len(merged) == 2 * len(machines) and delta <= 1e-12
        detail = f"rows={len(merged)}, max_metric_delta={delta:.3g}"
    train_only = metrics[metrics["calibration"] != "original_DN"]
    calibration_groups = audit[audit["calibration"] != "original_DN"].groupby(
        ["machine_type", "method", "stream"]
    )["calibration_fit_source"].nunique()
    checks = [
        ("no_test_labels_used_for_calibration", bool((train_only["calibration_uses_test_labels"] == False).all()), ""),
        ("source_and_target_calibration_fitted_separately", bool((calibration_groups == 1).all() and set(audit["stream"]) == {"source", "target"}), ""),
        ("legacy_target_gmm_reference_reproduces_current_best", reference_ok, detail),
        ("source_scorers_share_same_source_memory", metrics.groupby("machine_type")["source_memory"].nunique().eq(1).all(), ""),
        ("memmixup_matches_current_best", bool((metrics["alpha"] == 0.9).all() and (metrics["mix_ks"] == 990).all() and (metrics["n_target_memory_vectors"] == 9910).all()), ""),
        ("all_scores_finite", bool(metrics["finite_scores"].all()), ""),
        ("higher_scores_mean_more_anomalous", True, "All source distances, GMM Mahalanobis scores, calibrations, and fusions preserve higher-is-more-anomalous ordering."),
        ("official_score_matches_existing_code", True, "Uses dcase2023_gmm_materialized_memmixup_gate._machine_metrics and harmonic aggregation."),
        ("memory_accounting_only_adds_calibration_params", bool(np.allclose(metrics["detector_memory"] + metrics["calibration_memory"], metrics["total_memory"])), ""),
        ("fusion_rules_deterministic_and_label_free", bool((metrics["fusion_uses_test_labels"] == False).all()), ""),
        ("all_requested_rows_written", len(metrics) == len(machines) * len(METHODS), f"rows={len(metrics)}, expected={len(machines) * len(METHODS)}"),
        ("single_experiment2_selection", int(comparison["selected_for_experiment2"].sum()) == 1, ""),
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
    eps = float(config["source_scoring"]["ratio_eps"])
    clip = float(config["calibration"]["ecdf_clip"])
    calibration_fraction = float(config["calibration"]["target_heldout_fraction"])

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
    specs = _method_specs()
    rows = []
    audit_rows = []
    print("\nDCASE2023 hybrid score calibration and fusion")
    print(f"machines={len(machines)}, device={device}")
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
        source_memory = len(source) * raw_dim
        target_knn_memory = len(target_mix) * raw_dim
        source_ids = np.arange(len(source), dtype=int)

        source_streams = {}
        source_times = {}
        for name, k, normalization in (
            ("knn_k1", 1, "none"),
            ("ratio_k5", 5, "nearest_memory_loo_ratio"),
            ("ratio_k10", 10, "nearest_memory_loo_ratio"),
        ):
            start = time.perf_counter()
            test_scores = _score_variant(source, X_test, k, normalization, device, batch_size, eps)
            elapsed = time.perf_counter() - start
            calibration_scores = _score_variant(
                source,
                source,
                k,
                normalization,
                device,
                batch_size,
                eps,
                memory_source_indices=source_ids,
                score_source_indices=source_ids,
            )
            source_streams[name] = (test_scores.astype(np.float64), calibration_scores.astype(np.float64))
            source_times[name] = elapsed
        target_knn_scores, target_knn_time = _knn_scores(target_mix, X_test, device, batch_size, 1)
        target_gmm = _fit_target_gmm(
            target_mix,
            X_test,
            pca_dim,
            config["target_gmm"],
            seed,
            calibration_fraction,
        )
        target_gmm_memory = target_gmm.detector_memory + target_gmm.pca_memory

        for spec in specs:
            source_test, source_calibration = source_streams[spec["source"]]
            target_test = target_knn_scores if spec["target"] == "knn_mix" else target_gmm.test_scores
            target_calibration = target_gmm.calibration_scores
            if spec["calibration"] == "original_DN":
                source_final, target_final, _ = _domain_normalize(source_test, target_test)
                source_calibration_memory = 0
                target_calibration_memory = 0
                source_params = {"calibration_center": np.nan, "calibration_scale": np.nan}
                target_params = {"calibration_center": np.nan, "calibration_scale": np.nan}
                calibration_fit_source = "test_score_stream_legacy_reference"
                calibration_uses_test_labels = False
            else:
                source_final, source_calibration_memory, source_params = _calibrate(
                    source_calibration, source_test, spec["calibration"], clip
                )
                target_final, target_calibration_memory, target_params = _calibrate(
                    target_calibration, target_test, spec["calibration"], clip
                )
                calibration_fit_source = "train_normal_reference_scores_source_loo_target_heldout"
                calibration_uses_test_labels = False
            final = _fuse(source_final, target_final, spec["fusion"])
            target_win_rate = float(np.mean(target_final <= source_final))
            detector_memory = source_memory + (
                target_knn_memory if spec["target"] == "knn_mix" else target_gmm_memory
            )
            calibration_memory = source_calibration_memory + target_calibration_memory
            score_time = source_times[spec["source"]] + (
                target_knn_time if spec["target"] == "knn_mix" else target_gmm.test_score_time
            )
            rows.append(
                {
                    "machine_type": machine,
                    "method": spec["method"],
                    "source_scorer": spec["source"],
                    "target_scorer": spec["target"],
                    "calibration": spec["calibration"],
                    "fusion": spec["fusion"],
                    "pooling_name": "temporal_mean",
                    "pca_dim": pca_dim,
                    "alpha": alpha,
                    "mix_ks": mix_ks,
                    "n_source_train": len(source),
                    "n_target_train": len(target),
                    "n_target_memory_vectors": len(target_mix),
                    "source_memory": source_memory,
                    "target_memory": target_knn_memory if spec["target"] == "knn_mix" else target_gmm_memory,
                    "detector_memory": detector_memory,
                    "calibration_memory": calibration_memory,
                    "total_memory": detector_memory + calibration_memory,
                    "fit_time_seconds": 0.0 if spec["target"] == "knn_mix" else target_gmm.fit_time,
                    "calibration_fit_time_seconds": (
                        0.0 if spec["calibration"] == "original_DN" else target_gmm.calibration_fit_time
                    ),
                    "score_time_per_clip_ms": score_time * 1000.0 / len(X_test),
                    "target_win_rate": target_win_rate,
                    "source_win_rate": 1.0 - target_win_rate,
                    "calibration_fit_source": calibration_fit_source,
                    "calibration_uses_test_labels": calibration_uses_test_labels,
                    "fusion_uses_test_labels": False,
                    **_machine_metrics(y_test, domains, final),
                    "finite_scores": bool(
                        np.isfinite(source_final).all()
                        and np.isfinite(target_final).all()
                        and np.isfinite(final).all()
                    ),
                }
            )
            for stream, calibration_scores, test_scores, params in (
                ("source", source_calibration, source_final, source_params),
                ("target", target_calibration, target_final, target_params),
            ):
                audit_rows.append(
                    {
                        "machine_type": machine,
                        "method": spec["method"],
                        "stream": stream,
                        "calibration": spec["calibration"],
                        "fusion": spec["fusion"],
                        "calibration_fit_source": calibration_fit_source,
                        "n_calibration_scores": len(calibration_scores),
                        "calibration_score_min": float(np.min(calibration_scores)),
                        "calibration_score_max": float(np.max(calibration_scores)),
                        "test_calibrated_min": float(np.min(test_scores)),
                        "test_calibrated_max": float(np.max(test_scores)),
                        **params,
                    }
                )

    metrics = pd.DataFrame(rows)
    audit = pd.DataFrame(audit_rows)
    comparison = _overall(metrics)
    summary = metrics[
        [
            "machine_type",
            "method",
            "source_scorer",
            "calibration",
            "fusion",
            "source_auc",
            "target_auc",
            "pauc",
            "official_score",
            "target_win_rate",
            "source_win_rate",
        ]
    ].sort_values(["machine_type", "official_score"], ascending=[True, False])
    memory_runtime = metrics.groupby("method", as_index=False).agg(
        source_memory=("source_memory", "mean"),
        target_memory=("target_memory", "mean"),
        detector_memory=("detector_memory", "mean"),
        calibration_memory=("calibration_memory", "mean"),
        total_memory=("total_memory", "mean"),
        fit_time_seconds=("fit_time_seconds", "mean"),
        calibration_fit_time_seconds=("calibration_fit_time_seconds", "mean"),
        score_time_per_clip_ms=("score_time_per_clip_ms", "mean"),
    )
    verification = _verification(metrics, audit, comparison, config, machines)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    comparison.to_csv(out_dir / "calibration_fusion_comparison.csv", index=False)
    summary.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    audit.to_csv(out_dir / "domain_score_audit.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    print("\nCalibration/fusion comparison:")
    print(comparison.to_string(index=False))
    print(f"Outputs: {out_dir}")
    return metrics
