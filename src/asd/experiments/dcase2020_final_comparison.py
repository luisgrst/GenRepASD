from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
import yaml

from ..data.dcase2020 import build_file_index, machine_groups, sanity_check_index
from .dcase2020_memory_retention import _validate_features
from .dcase2020_pooled_memory import _pool_for_setup, _selection_plan
from .dcase2020_scoring_pooling import _classification_metrics, _ranking_metrics, _score_variant
from .dcase2020_single_domain import _machine_scope
from .dcase2020_toycar import _extract_or_load, _label_to_int, _load_beats_model


BANK_SETUPS = ("id_specific", "machine_type_pooled", "leave_one_id_out")
FINAL_METHODS = (
    ("full_100_knn_k1", "full", 1.0, 1, "none"),
    ("full_100_ratio_k5", "full", 1.0, 5, "nearest_memory_loo_ratio"),
    ("hybrid_25_knn_k1", "hybrid", 0.25, 1, "none"),
    ("hybrid_25_ratio_k5", "hybrid", 0.25, 5, "nearest_memory_loo_ratio"),
    ("medoid_25_ratio_k5", "medoid", 0.25, 5, "nearest_memory_loo_ratio"),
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
    "memory_size",
    "pool_size",
    "relative_memory",
    "auc",
    "pauc_0_1",
    "q99_fpr",
    "q99_tpr",
    "q99_f1",
    "q99_threshold",
    "score_separation",
    "train_threshold_scores_include_self_match",
]


def _scoring_name(knn_k: int, normalization: str) -> str:
    if normalization == "none":
        return f"knn_k{knn_k}"
    if normalization == "nearest_memory_loo_ratio":
        return f"ratio_k{knn_k}"
    raise ValueError(f"Unknown normalization: {normalization}")


def _final_table(metrics: pd.DataFrame) -> pd.DataFrame:
    table = (
        metrics.groupby(["machine_type", "bank_setup", "method"], as_index=False)
        .agg(
            auc=("auc", "mean"),
            pauc_0_1=("pauc_0_1", "mean"),
            q99_fpr=("q99_fpr", "mean"),
            q99_tpr=("q99_tpr", "mean"),
            memory_size=("memory_size", "mean"),
            relative_memory=("relative_memory", "mean"),
            ids=("machine_id", "nunique"),
        )
        .sort_values(["machine_type", "bank_setup", "method"])
    )
    for col in ("auc", "pauc_0_1", "q99_fpr", "q99_tpr", "memory_size", "relative_memory"):
        table[col] = table[col].astype(float)
    return table


def _overall_table(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby(["bank_setup", "method"], as_index=False)
        .agg(
            auc=("auc", "mean"),
            pauc_0_1=("pauc_0_1", "mean"),
            q99_fpr=("q99_fpr", "mean"),
            q99_tpr=("q99_tpr", "mean"),
            memory_size=("memory_size", "mean"),
            relative_memory=("relative_memory", "mean"),
            ids=("machine_id", "count"),
        )
        .sort_values(["bank_setup", "method"])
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
    audit_rows: list[dict] = []
    print("\nDCASE2020 Experiment 8 final comparison table")
    print(f"device: {device}")
    print(f"groups: {len(eval_groups)}")
    print(f"bank_setups: {list(BANK_SETUPS)}")
    print(f"methods: {[method[0] for method in FINAL_METHODS]}")

    for machine_type, machine_id in eval_groups:
        print(f"\n{machine_type}/{machine_id}")
        _, X_test, y_test = test_cache[(machine_type, machine_id)]
        for bank_setup in BANK_SETUPS:
            pool_df, X_pool = _pool_for_setup(machine_type, machine_id, bank_setup, train_cache)
            if len(X_pool) == 0:
                warnings.warn(f"{machine_type}/{machine_id} {bank_setup} has no train pool.")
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
            pool_ids = sorted(pool_df["machine_id"].unique().tolist())
            pool_types = sorted(pool_df["machine_type"].unique().tolist())
            for method, policy, retention_ratio, knn_k, normalization in FINAL_METHODS:
                selected = np.asarray(selections[(policy, retention_ratio)], dtype=int)
                if len(np.unique(selected)) != len(selected):
                    raise RuntimeError(f"Duplicate selection for {machine_type}/{machine_id} {bank_setup} {method}")
                memory = X_pool[selected]
                test_scores = _score_variant(memory, X_test, knn_k, normalization, device, score_batch_size, eps)
                train_scores = _score_variant(
                    memory,
                    X_pool,
                    knn_k,
                    normalization,
                    device,
                    score_batch_size,
                    eps,
                    memory_source_indices=selected,
                    score_source_indices=np.arange(len(X_pool), dtype=int),
                )
                q99_threshold = float(np.percentile(train_scores, 99))
                ranking = _ranking_metrics(y_test, test_scores)
                cls = _classification_metrics(y_test, test_scores, q99_threshold)
                metric_rows.append(
                    {
                        "machine_type": machine_type,
                        "machine_id": machine_id,
                        "bank_setup": bank_setup,
                        "method": method,
                        "policy": policy,
                        "retention_ratio": float(retention_ratio),
                        "scoring_method": _scoring_name(knn_k, normalization),
                        "knn_k": int(knn_k),
                        "normalization": normalization,
                        "memory_size": int(len(selected)),
                        "pool_size": int(len(X_pool)),
                        "relative_memory": float(len(selected) / len(X_pool)),
                        "auc": ranking["auc"],
                        "pauc_0_1": ranking["pauc_0_1"],
                        "q99_fpr": cls["q99_test_fpr"],
                        "q99_tpr": cls["q99_test_tpr"],
                        "q99_f1": cls["q99_f1"],
                        "q99_threshold": q99_threshold,
                        "score_separation": ranking["score_separation"],
                        "train_threshold_scores_include_self_match": False,
                    }
                )
            for policy, retention_ratio in {("full", 1.0), ("hybrid", 0.25), ("medoid", 0.25)}:
                selected = np.asarray(selections[(policy, retention_ratio)], dtype=int)
                audit_rows.append(
                    {
                        "machine_type": machine_type,
                        "machine_id": machine_id,
                        "bank_setup": bank_setup,
                        "policy": policy,
                        "retention_ratio": retention_ratio,
                        "pool_size": len(X_pool),
                        "memory_size": len(selected),
                        "relative_memory": len(selected) / len(X_pool),
                        "pool_machine_types": ";".join(pool_types),
                        "pool_machine_ids": ";".join(pool_ids),
                        "num_duplicates": int(len(selected) - len(np.unique(selected))),
                    }
                )

    metrics = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    final_table = _final_table(metrics)
    overall_table = _overall_table(metrics)
    selection_audit = pd.DataFrame(audit_rows)
    score_sanity = metrics[["machine_type", "machine_id", "bank_setup", "method", "score_separation"]].copy()
    score_sanity["score_direction_ok"] = score_sanity["score_separation"] > 0

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    metrics.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    final_table.to_csv(out_dir / "final_comparison_table.csv", index=False)
    overall_table.to_csv(out_dir / "final_comparison_overall.csv", index=False)
    selection_audit.to_csv(out_dir / "selection_audit.csv", index=False)
    score_sanity.to_csv(out_dir / "score_direction_sanity.csv", index=False)
    index.to_csv(out_dir / "file_index.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    lines = [
        "# DCASE2020 Experiment 8 Final Comparison Table",
        "",
        "This is a consolidation run over final candidates only.",
        "",
        f"- Groups evaluated: {len(eval_groups)}",
        f"- Groups skipped: {len(skipped)}",
        f"- Bank setups: {list(BANK_SETUPS)}",
        f"- Methods: {[method[0] for method in FINAL_METHODS]}",
        "- q99 thresholds use train-normal pool scores only and exclude selected-memory self-matches.",
        "",
        "## Final Table",
        "",
        "```",
        final_table.to_string(index=False),
        "```",
        "",
        "## Overall",
        "",
        "```",
        overall_table.to_string(index=False),
        "```",
    ]
    if skipped:
        lines.extend(["", "## Skipped Groups", ""])
        for machine_type, machine_id, train_n, test_n in skipped:
            lines.append(f"- `{machine_type}/{machine_id}`: train_normals={train_n}, labelled_test={test_n}")
    (out_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nOutputs: {out_dir}")
    print(final_table.to_string(index=False))
    return metrics
