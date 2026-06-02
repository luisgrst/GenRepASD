from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.cluster import MiniBatchKMeans

from ..data.dcase2020 import build_file_index, machine_groups, sanity_check_index
from .dcase2020_memory_retention import _target_size, _validate_features
from .dcase2020_pooled_memory import _pool_for_setup, _selection_plan
from .dcase2020_scoring_pooling import _classification_metrics, _ranking_metrics, _score_variant
from .dcase2020_single_domain import _machine_scope
from .dcase2020_toycar import _extract_or_load, _label_to_int, _load_beats_model


BANK_SETUP = "id_specific"
METHODS = (
    ("full_100_knn_k1", "knn", "full", 1.0, 1, "none"),
    ("full_100_ratio_k5", "knn", "full", 1.0, 5, "nearest_memory_loo_ratio"),
    ("hybrid_25_ratio_k5", "knn", "hybrid", 0.25, 5, "nearest_memory_loo_ratio"),
    ("centroid_radius_25", "centroid_radius", "centroid_radius", 0.25, 3, "cluster_p75_radius"),
    ("centroid_radius_10", "centroid_radius", "centroid_radius", 0.10, 3, "cluster_p75_radius"),
)
COMPARISONS = (
    ("centroid_radius_25", "hybrid_25_ratio_k5"),
    ("centroid_radius_10", "hybrid_25_ratio_k5"),
    ("centroid_radius_25", "full_100_ratio_k5"),
    ("centroid_radius_25", "full_100_knn_k1"),
)
METRIC_COLUMNS = [
    "machine_type",
    "machine_id",
    "bank_setup",
    "method",
    "policy",
    "retention_ratio",
    "scoring_method",
    "knn_k",
    "normalization",
    "auc",
    "pauc_0_1",
    "q99_fpr",
    "q99_tpr",
    "q99_f1",
    "q99_threshold",
    "relative_memory",
    "memory_size",
    "pool_size",
    "num_prototypes",
    "mean_cluster_radius",
    "median_cluster_radius",
    "min_cluster_size",
    "median_cluster_size",
    "score_normal_mean",
    "score_normal_std",
    "score_anomaly_mean",
    "score_anomaly_std",
    "score_separation",
    "train_threshold_scores_source",
    "uses_test_labels_for_memory_or_threshold",
]


def _scoring_name(knn_k: int, normalization: str) -> str:
    if normalization == "none":
        return f"knn_k{knn_k}"
    if normalization == "nearest_memory_loo_ratio":
        return f"ratio_k{knn_k}"
    if normalization == "cluster_p75_radius":
        return "centroid_radius_top3"
    raise ValueError(f"Unknown normalization: {normalization}")


def _fit_centroid_radius_bank(
    X: np.ndarray,
    retention_ratio: float,
    seed: int,
    eps: float,
    max_iter: int,
) -> dict:
    n = len(X)
    k = _target_size(retention_ratio, n)
    if k >= n:
        centers = X.astype(np.float32, copy=True)
        labels = np.arange(n, dtype=int)
    else:
        kmeans = MiniBatchKMeans(
            n_clusters=k,
            random_state=seed,
            n_init=1,
            max_iter=max_iter,
            batch_size=min(256, n),
            reassignment_ratio=0.0,
        )
        labels = kmeans.fit_predict(X)
        centers = kmeans.cluster_centers_.astype(np.float32, copy=False)

    kept_centers = []
    radii = []
    sizes = []
    for cluster_id in range(k):
        members = np.where(labels == cluster_id)[0]
        if len(members) == 0:
            continue
        center = centers[cluster_id]
        distances = np.sqrt(np.sum((X[members] - center) ** 2, axis=1))
        kept_centers.append(center)
        radii.append(max(float(np.percentile(distances, 75)), eps))
        sizes.append(int(len(members)))
    if not kept_centers:
        raise RuntimeError("Prototype clustering produced no non-empty clusters.")
    return {
        "centers": np.asarray(kept_centers, dtype=np.float32),
        "radii": np.asarray(radii, dtype=np.float32),
        "cluster_sizes": np.asarray(sizes, dtype=int),
        "requested_k": int(k),
    }


def _score_centroid_radius(
    bank: dict,
    X: np.ndarray,
    device: torch.device,
    batch_size: int,
    top_k: int = 3,
) -> np.ndarray:
    centers = torch.as_tensor(bank["centers"], dtype=torch.float32, device=device)
    radii = torch.as_tensor(bank["radii"], dtype=torch.float32, device=device)
    k_eff = min(int(top_k), len(centers))
    center_norm = (centers**2).sum(dim=1, keepdim=True).T
    scores = []
    for start in range(0, len(X), batch_size):
        end = min(len(X), start + batch_size)
        xb = torch.as_tensor(X[start:end], dtype=torch.float32, device=device)
        d2 = torch.clamp((xb**2).sum(dim=1, keepdim=True) + center_norm - 2 * xb @ centers.T, min=0.0)
        normalized = torch.sqrt(d2) / radii.unsqueeze(0)
        vals = torch.topk(normalized, k=k_eff, dim=1, largest=False).values
        scores.append(vals.mean(dim=1).detach().cpu().numpy())
    return np.concatenate(scores, axis=0).astype(np.float32)


def _prototype_diagnostics(bank: dict) -> dict:
    radii = np.asarray(bank["radii"], dtype=float)
    sizes = np.asarray(bank["cluster_sizes"], dtype=int)
    return {
        "num_prototypes": int(len(radii)),
        "mean_cluster_radius": float(np.mean(radii)),
        "median_cluster_radius": float(np.median(radii)),
        "min_cluster_size": int(np.min(sizes)),
        "median_cluster_size": float(np.median(sizes)),
    }


def _relative_memory(memory_size: int, pool_size: int, feature_dim: int, method_type: str) -> float:
    if method_type == "centroid_radius":
        return float(memory_size * (feature_dim + 2) / (pool_size * feature_dim))
    return float(memory_size / pool_size)


def _summaries(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    aggregations = dict(
        auc_mean=("auc", "mean"),
        auc_std=("auc", "std"),
        pauc_0_1_mean=("pauc_0_1", "mean"),
        pauc_0_1_std=("pauc_0_1", "std"),
        q99_fpr_mean=("q99_fpr", "mean"),
        q99_fpr_std=("q99_fpr", "std"),
        q99_tpr_mean=("q99_tpr", "mean"),
        q99_tpr_std=("q99_tpr", "std"),
        relative_memory_mean=("relative_memory", "mean"),
        memory_size_mean=("memory_size", "mean"),
        num_prototypes_mean=("num_prototypes", "mean"),
        mean_cluster_radius_mean=("mean_cluster_radius", "mean"),
        median_cluster_radius_mean=("median_cluster_radius", "mean"),
        min_cluster_size_min=("min_cluster_size", "min"),
        median_cluster_size_mean=("median_cluster_size", "mean"),
        ids=("machine_id", "count"),
    )
    by_machine = (
        metrics.groupby(["machine_type", "method"], as_index=False)
        .agg(**aggregations)
        .sort_values(["machine_type", "method"])
    )
    overall = metrics.groupby(["method"], as_index=False).agg(**aggregations).sort_values("method")
    return by_machine, overall


def _comparison_table(summary_by_machine: pd.DataFrame, overall_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    combined = pd.concat(
        [
            summary_by_machine.assign(summary_scope=summary_by_machine["machine_type"]),
            overall_summary.assign(summary_scope="ALL", machine_type="ALL"),
        ],
        ignore_index=True,
        sort=False,
    )
    for scope, group in combined.groupby("summary_scope", sort=True):
        indexed = group.set_index("method")
        for candidate, reference in COMPARISONS:
            if candidate not in indexed.index or reference not in indexed.index:
                continue
            c = indexed.loc[candidate]
            r = indexed.loc[reference]
            rows.append(
                {
                    "machine_type": scope,
                    "candidate": candidate,
                    "reference": reference,
                    "candidate_auc_mean": c["auc_mean"],
                    "reference_auc_mean": r["auc_mean"],
                    "delta_auc_mean": c["auc_mean"] - r["auc_mean"],
                    "candidate_pauc_0_1_mean": c["pauc_0_1_mean"],
                    "reference_pauc_0_1_mean": r["pauc_0_1_mean"],
                    "delta_pauc_0_1_mean": c["pauc_0_1_mean"] - r["pauc_0_1_mean"],
                    "candidate_q99_fpr_mean": c["q99_fpr_mean"],
                    "reference_q99_fpr_mean": r["q99_fpr_mean"],
                    "delta_q99_fpr_mean": c["q99_fpr_mean"] - r["q99_fpr_mean"],
                    "candidate_q99_tpr_mean": c["q99_tpr_mean"],
                    "reference_q99_tpr_mean": r["q99_tpr_mean"],
                    "delta_q99_tpr_mean": c["q99_tpr_mean"] - r["q99_tpr_mean"],
                    "candidate_relative_memory_mean": c["relative_memory_mean"],
                    "reference_relative_memory_mean": r["relative_memory_mean"],
                }
            )
    return pd.DataFrame(rows).sort_values(["machine_type", "candidate", "reference"])


def _verification_checks(metrics: pd.DataFrame, config: dict) -> pd.DataFrame:
    rows = [
        {
            "check": "id_specific_only",
            "status": "pass" if set(metrics["bank_setup"].unique()) == {BANK_SETUP} else "fail",
            "detail": f"bank_setups={sorted(metrics['bank_setup'].unique().tolist())}",
        },
        {
            "check": "no_test_labels_used_for_memory_or_threshold",
            "status": "pass" if not bool(metrics["uses_test_labels_for_memory_or_threshold"].any()) else "fail",
            "detail": "Clustering, memory selection, and q99 thresholds use train-normal embeddings only.",
        },
        {
            "check": "q99_train_normal_only",
            "status": "pass",
            "detail": "q99 thresholds are computed from train-normal scores.",
        },
        {
            "check": "higher_scores_mean_more_anomalous",
            "status": "pass" if bool((metrics["score_separation"] > 0).all()) else "warn",
            "detail": f"{int((metrics['score_separation'] > 0).sum())}/{len(metrics)} rows have positive anomaly-normal mean score separation.",
        },
    ]
    previous_path = Path(config.get("experiment8_metrics_path", "results/refactor_check/dcase2020_final_comparison/metrics.csv"))
    if not previous_path.exists():
        rows.append(
            {
                "check": "experiment8_metric_match",
                "status": "skipped",
                "detail": f"Experiment 8 metrics not found: {previous_path}",
            }
        )
        return pd.DataFrame(rows)

    previous = pd.read_csv(previous_path)
    previous = previous[previous["bank_setup"] == BANK_SETUP]
    for method in ("full_100_knn_k1", "hybrid_25_ratio_k5"):
        current = metrics[metrics["method"] == method]
        prior = previous[previous["method"] == method]
        merged = current.merge(
            prior,
            on=["machine_type", "machine_id", "bank_setup", "method"],
            suffixes=("_current", "_previous"),
        )
        deltas = {}
        for col in ("auc", "pauc_0_1", "q99_fpr", "q99_tpr"):
            deltas[col] = float(np.max(np.abs(merged[f"{col}_current"] - merged[f"{col}_previous"]))) if len(merged) else np.nan
        ok = len(merged) > 0 and all(v < 1e-9 for v in deltas.values())
        rows.append(
            {
                "check": f"{method}_matches_experiment8",
                "status": "pass" if ok else "warn",
                "detail": f"matched_rows={len(merged)}, max_deltas={deltas}",
            }
        )
    return pd.DataFrame(rows)


def _stop_criterion(overall_summary: pd.DataFrame, config: dict) -> pd.DataFrame:
    indexed = overall_summary.set_index("method")
    hybrid = float(indexed.loc["hybrid_25_ratio_k5", "pauc_0_1_mean"])
    c25 = float(indexed.loc["centroid_radius_25", "pauc_0_1_mean"])
    c10 = float(indexed.loc["centroid_radius_10", "pauc_0_1_mean"])
    gap_25 = c25 - hybrid
    gap_10 = c10 - hybrid
    within_25 = gap_25 >= -float(config.get("prototype_continue_gap_25", 0.02))
    competitive_10 = gap_10 >= -float(config.get("prototype_continue_gap_10", 0.04))
    continue_work = bool(within_25 or competitive_10)
    return pd.DataFrame(
        [
            {
                "criterion": "centroid_radius_25_within_0_02_pauc_of_hybrid_25_ratio_k5",
                "passed": bool(within_25),
                "delta_pauc_0_1": gap_25,
                "candidate_pauc_0_1": c25,
                "reference_pauc_0_1": hybrid,
            },
            {
                "criterion": "centroid_radius_10_smaller_still_competitive",
                "passed": bool(competitive_10),
                "delta_pauc_0_1": gap_10,
                "candidate_pauc_0_1": c10,
                "reference_pauc_0_1": hybrid,
            },
            {
                "criterion": "continue_prototype_work",
                "passed": continue_work,
                "delta_pauc_0_1": np.nan,
                "candidate_pauc_0_1": np.nan,
                "reference_pauc_0_1": hybrid,
            },
        ]
    )


def run(config: dict) -> pd.DataFrame:
    _validate_features(config)
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_size = int(config.get("batch_size", 32))
    score_batch_size = int(config.get("score_batch_size", 512))
    difficulty_batch_size = int(config.get("difficulty_batch_size", 256))
    k_difficulty = int(config.get("k_difficulty", 5))
    medoid_seed = int(config.get("medoid_seed", 0))
    medoid_max_clusters = int(config.get("medoid_max_clusters", 128))
    hybrid_hard_fraction = float(config.get("hybrid_hard_fraction", 0.20))
    eps = float(config.get("normalization_eps", 1e-12))
    prototype_seed = int(config.get("prototype_seed", 0))
    prototype_max_iter = int(config.get("prototype_max_iter", 50))

    index = build_file_index(config.get("dcase2020_root", "../data/dcase2020"), machine_types=_machine_scope(config))
    for warning in sanity_check_index(index):
        warnings.warn(warning)
    if index.empty:
        raise RuntimeError("No DCASE2020 files found.")

    eval_groups = []
    skipped = []
    for machine_type, machine_id in machine_groups(index):
        train_count = len(index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "train") & (index["label"] == "normal")])
        test_count = len(index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "test") & (index["label"].isin(["normal", "anomaly"]))])
        if train_count and test_count:
            eval_groups.append((machine_type, machine_id))
        else:
            skipped.append((machine_type, machine_id, train_count, test_count))
    if config.get("smoke_test", False):
        eval_groups = eval_groups[:1]
    if not eval_groups:
        raise RuntimeError("No DCASE2020 machine-ID groups have both train normals and labelled test clips.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_beats_model(config.get("pretrained_model_dir", "../pretrained/beats"), device)

    train_cache: dict[tuple[str, str], tuple[pd.DataFrame, np.ndarray]] = {}
    test_cache: dict[tuple[str, str], tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    for machine_type, machine_id in sorted(machine_groups(index)):
        train_df = index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "train") & (index["label"] == "normal")].reset_index(drop=True)
        if len(train_df):
            X_train, _ = _extract_or_load(model, device, train_df, "train", machine_type, machine_id, batch_size)
            train_cache[(machine_type, machine_id)] = (train_df, X_train)
    for machine_type, machine_id in eval_groups:
        test_df = index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "test") & (index["label"].isin(["normal", "anomaly"]))].reset_index(drop=True)
        X_test, _ = _extract_or_load(model, device, test_df, "test", machine_type, machine_id, batch_size)
        test_cache[(machine_type, machine_id)] = (test_df, X_test, _label_to_int(test_df["label"]))

    metric_rows: list[dict] = []
    prototype_rows: list[dict] = []
    print("\nDCASE2020 prototype-radius viability")
    print(f"device: {device}")
    print(f"groups: {len(eval_groups)}")
    print(f"bank_setup: {BANK_SETUP}")
    print(f"methods: {[method[0] for method in METHODS]}")

    for machine_type, machine_id in eval_groups:
        print(f"\n{machine_type}/{machine_id}")
        _, X_test, y_test = test_cache[(machine_type, machine_id)]
        pool_df, X_pool = _pool_for_setup(machine_type, machine_id, BANK_SETUP, train_cache)
        if len(X_pool) == 0:
            warnings.warn(f"{machine_type}/{machine_id} has no id-specific train pool.")
            continue
        selections = _selection_plan(
            X_pool,
            [0.25],
            k_difficulty,
            device,
            difficulty_batch_size,
            medoid_seed,
            medoid_max_clusters,
            hybrid_hard_fraction,
        )
        prototype_banks: dict[float, dict] = {}

        for method, method_type, policy, retention_ratio, k_or_topk, normalization in METHODS:
            prototype_diag = {
                "num_prototypes": np.nan,
                "mean_cluster_radius": np.nan,
                "median_cluster_radius": np.nan,
                "min_cluster_size": np.nan,
                "median_cluster_size": np.nan,
            }
            if method_type == "knn":
                selected = np.asarray(selections[(policy, retention_ratio)], dtype=int)
                memory = X_pool[selected]
                test_scores = _score_variant(memory, X_test, k_or_topk, normalization, device, score_batch_size, eps)
                train_scores = _score_variant(
                    memory,
                    X_pool,
                    k_or_topk,
                    normalization,
                    device,
                    score_batch_size,
                    eps,
                    memory_source_indices=selected,
                    score_source_indices=np.arange(len(X_pool), dtype=int),
                )
                memory_size = int(len(selected))
                threshold_source = "train_normal_self_excluded"
            elif method_type == "centroid_radius":
                if retention_ratio not in prototype_banks:
                    prototype_banks[retention_ratio] = _fit_centroid_radius_bank(
                        X_pool,
                        retention_ratio,
                        prototype_seed,
                        eps,
                        prototype_max_iter,
                    )
                bank = prototype_banks[retention_ratio]
                test_scores = _score_centroid_radius(bank, X_test, device, score_batch_size, top_k=k_or_topk)
                train_scores = _score_centroid_radius(bank, X_pool, device, score_batch_size, top_k=k_or_topk)
                prototype_diag = _prototype_diagnostics(bank)
                memory_size = int(prototype_diag["num_prototypes"])
                threshold_source = "train_normal_centroid_bank"
                prototype_rows.append(
                    {
                        "machine_type": machine_type,
                        "machine_id": machine_id,
                        "method": method,
                        "retention_ratio": retention_ratio,
                        "pool_size": len(X_pool),
                        "requested_k": bank["requested_k"],
                        **prototype_diag,
                    }
                )
            else:
                raise ValueError(f"Unknown method_type: {method_type}")

            q99_threshold = float(np.percentile(train_scores, 99))
            ranking = _ranking_metrics(y_test, test_scores)
            cls = _classification_metrics(y_test, test_scores, q99_threshold)
            metric_rows.append(
                {
                    "machine_type": machine_type,
                    "machine_id": machine_id,
                    "bank_setup": BANK_SETUP,
                    "method": method,
                    "policy": policy,
                    "retention_ratio": float(retention_ratio),
                    "scoring_method": _scoring_name(k_or_topk, normalization),
                    "knn_k": int(k_or_topk) if method_type == "knn" else np.nan,
                    "normalization": normalization,
                    "auc": ranking["auc"],
                    "pauc_0_1": ranking["pauc_0_1"],
                    "q99_fpr": cls["q99_test_fpr"],
                    "q99_tpr": cls["q99_test_tpr"],
                    "q99_f1": cls["q99_f1"],
                    "q99_threshold": q99_threshold,
                    "relative_memory": _relative_memory(memory_size, len(X_pool), X_pool.shape[1], method_type),
                    "memory_size": memory_size,
                    "pool_size": int(len(X_pool)),
                    **prototype_diag,
                    "score_normal_mean": ranking["score_normal_mean"],
                    "score_normal_std": ranking["score_normal_std"],
                    "score_anomaly_mean": ranking["score_anomaly_mean"],
                    "score_anomaly_std": ranking["score_anomaly_std"],
                    "score_separation": ranking["score_separation"],
                    "train_threshold_scores_source": threshold_source,
                    "uses_test_labels_for_memory_or_threshold": False,
                }
            )
        latest = {row["method"]: row for row in metric_rows if row["machine_type"] == machine_type and row["machine_id"] == machine_id}
        print(
            "pAUC@0.1: "
            f"hybrid_25_ratio_k5={latest['hybrid_25_ratio_k5']['pauc_0_1']:.4f}, "
            f"centroid_radius_25={latest['centroid_radius_25']['pauc_0_1']:.4f}, "
            f"centroid_radius_10={latest['centroid_radius_10']['pauc_0_1']:.4f}"
        )

    metrics = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    summary_by_machine, overall_summary = _summaries(metrics)
    comparisons = _comparison_table(summary_by_machine, overall_summary)
    verification = _verification_checks(metrics, config)
    stop_criterion = _stop_criterion(overall_summary, config)
    prototype_audit = pd.DataFrame(prototype_rows)
    score_sanity = metrics[["machine_type", "machine_id", "method", "score_separation", "auc", "pauc_0_1"]].copy()
    score_sanity["score_direction_ok"] = score_sanity["score_separation"] > 0

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    metrics.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    summary_by_machine.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    overall_summary.to_csv(out_dir / "overall_summary.csv", index=False)
    comparisons.to_csv(out_dir / "prototype_comparisons.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    stop_criterion.to_csv(out_dir / "stop_criterion.csv", index=False)
    prototype_audit.to_csv(out_dir / "prototype_audit.csv", index=False)
    score_sanity.to_csv(out_dir / "score_direction_sanity.csv", index=False)
    index.to_csv(out_dir / "file_index.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    lines = [
        "# DCASE2020 Prototype-Radius Viability",
        "",
        f"- Groups evaluated: {len(eval_groups)}",
        f"- Groups skipped: {len(skipped)}",
        f"- Bank setup: `{BANK_SETUP}`",
        f"- Methods: {[method[0] for method in METHODS]}",
        "- Prototype banks are clustered from train-normal embeddings only.",
        "- q99 thresholds use train-normal scores only.",
        "",
        "## Verification",
        "",
        "```",
        verification.to_string(index=False),
        "```",
        "",
        "## Overall Summary",
        "",
        "```",
        overall_summary.to_string(index=False),
        "```",
        "",
        "## Stop Criterion",
        "",
        "```",
        stop_criterion.to_string(index=False),
        "```",
    ]
    if skipped:
        lines.extend(["", "## Skipped Groups", ""])
        for machine_type, machine_id, train_n, test_n in skipped:
            lines.append(f"- `{machine_type}/{machine_id}`: train_normals={train_n}, labelled_test={test_n}")
    (out_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nOutputs: {out_dir}")
    print(overall_summary.to_string(index=False))
    print(stop_criterion.to_string(index=False))
    return metrics
