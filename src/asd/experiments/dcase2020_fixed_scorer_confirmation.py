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


BANK_SETUPS = ("id_specific", "machine_type_pooled")
POLICY_COMBOS = (("full", 1.0), ("medoid", 0.25), ("hybrid", 0.25))
SCORING_METHODS = (
    ("knn_k1", 1, "none"),
    ("ratio_knn_k3", 3, "nearest_memory_loo_ratio"),
    ("ratio_knn_k5", 5, "nearest_memory_loo_ratio"),
)
METRIC_COLUMNS = [
    "machine_type",
    "machine_id",
    "bank_setup",
    "policy",
    "retention_ratio",
    "memory_size_actual",
    "scoring_method",
    "knn_k",
    "normalization",
    "auc",
    "pauc_0_1",
    "q99_threshold",
    "q99_fpr",
    "q99_tpr",
    "q99_f1",
    "score_separation",
    "train_threshold_scores_include_self_match",
]


def _summary_by_machine(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby(
            ["machine_type", "bank_setup", "policy", "retention_ratio", "scoring_method"],
            as_index=False,
        )
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            pauc_0_1_mean=("pauc_0_1", "mean"),
            pauc_0_1_std=("pauc_0_1", "std"),
            q99_fpr_mean=("q99_fpr", "mean"),
            q99_fpr_std=("q99_fpr", "std"),
            q99_tpr_mean=("q99_tpr", "mean"),
            q99_tpr_std=("q99_tpr", "std"),
        )
        .sort_values(["machine_type", "bank_setup", "policy", "retention_ratio", "scoring_method"])
    )


def _comparison_table(summary: pd.DataFrame) -> pd.DataFrame:
    comparisons = [
        (
            "hybrid_25_ratio_k5_vs_hybrid_25_knn_k1",
            ("hybrid", 0.25, "ratio_knn_k5"),
            ("hybrid", 0.25, "knn_k1"),
        ),
        (
            "hybrid_25_ratio_k5_vs_full_100_knn_k1",
            ("hybrid", 0.25, "ratio_knn_k5"),
            ("full", 1.0, "knn_k1"),
        ),
        (
            "full_100_ratio_k5_vs_full_100_knn_k1",
            ("full", 1.0, "ratio_knn_k5"),
            ("full", 1.0, "knn_k1"),
        ),
    ]
    rows = []
    metric_cols = ["auc_mean", "pauc_0_1_mean", "q99_fpr_mean", "q99_tpr_mean"]
    for (machine_type, bank_setup), group in summary.groupby(["machine_type", "bank_setup"], sort=True):
        for name, left_key, right_key in comparisons:
            left = group[
                (group["policy"] == left_key[0])
                & np.isclose(group["retention_ratio"], left_key[1])
                & (group["scoring_method"] == left_key[2])
            ]
            right = group[
                (group["policy"] == right_key[0])
                & np.isclose(group["retention_ratio"], right_key[1])
                & (group["scoring_method"] == right_key[2])
            ]
            if left.empty or right.empty:
                continue
            left_row = left.iloc[0]
            right_row = right.iloc[0]
            row = {
                "machine_type": machine_type,
                "bank_setup": bank_setup,
                "comparison": name,
                "candidate": f"{left_key[0]}_{int(left_key[1] * 100)}_{left_key[2]}",
                "baseline": f"{right_key[0]}_{int(right_key[1] * 100)}_{right_key[2]}",
            }
            for metric in metric_cols:
                short = metric.removesuffix("_mean")
                row[f"candidate_{short}"] = left_row[metric]
                row[f"baseline_{short}"] = right_row[metric]
                row[f"delta_{short}"] = left_row[metric] - right_row[metric]
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["machine_type", "bank_setup", "comparison"])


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
    print("\nDCASE2020 Experiment 7b fixed scorer confirmation")
    print(f"device: {device}")
    print(f"groups: {len(eval_groups)}")
    print(f"bank_setups: {list(BANK_SETUPS)}")
    print(f"scoring_methods: {[x[0] for x in SCORING_METHODS]}")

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
            for policy, retention_ratio in POLICY_COMBOS:
                selected = np.asarray(selections[(policy, retention_ratio)], dtype=int)
                memory = X_pool[selected]
                if len(np.unique(selected)) != len(selected):
                    raise RuntimeError(f"Duplicate selection for {machine_type}/{machine_id} {bank_setup} {policy}")
                audit_rows.append(
                    {
                        "machine_type": machine_type,
                        "machine_id": machine_id,
                        "bank_setup": bank_setup,
                        "policy": policy,
                        "retention_ratio": retention_ratio,
                        "pool_size": len(X_pool),
                        "memory_size_actual": len(selected),
                        "pool_machine_types": ";".join(sorted(pool_df["machine_type"].unique().tolist())),
                        "pool_machine_ids": ";".join(sorted(pool_df["machine_id"].unique().tolist())),
                        "num_duplicates": int(len(selected) - len(np.unique(selected))),
                    }
                )
                for scoring_method, knn_k, normalization in SCORING_METHODS:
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
                            "policy": policy,
                            "retention_ratio": float(retention_ratio),
                            "memory_size_actual": int(len(selected)),
                            "scoring_method": scoring_method,
                            "knn_k": int(knn_k),
                            "normalization": normalization,
                            "auc": ranking["auc"],
                            "pauc_0_1": ranking["pauc_0_1"],
                            "q99_threshold": q99_threshold,
                            "q99_fpr": cls["q99_test_fpr"],
                            "q99_tpr": cls["q99_test_tpr"],
                            "q99_f1": cls["q99_f1"],
                            "score_separation": ranking["score_separation"],
                            "train_threshold_scores_include_self_match": False,
                        }
                    )

    metrics = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    summary = _summary_by_machine(metrics)
    comparisons = _comparison_table(summary)
    audit = pd.DataFrame(audit_rows)
    sanity = metrics[["machine_type", "machine_id", "bank_setup", "policy", "scoring_method", "score_separation"]].copy()
    sanity["score_direction_ok"] = sanity["score_separation"] > 0

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    metrics.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    summary.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    comparisons.to_csv(out_dir / "main_comparisons.csv", index=False)
    audit.to_csv(out_dir / "selection_audit.csv", index=False)
    sanity.to_csv(out_dir / "score_direction_sanity.csv", index=False)
    index.to_csv(out_dir / "file_index.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    lines = [
        "# DCASE2020 Experiment 7b Fixed Scorer Confirmation",
        "",
        f"- Groups evaluated: {len(eval_groups)}",
        f"- Groups skipped: {len(skipped)}",
        f"- Bank setups: {list(BANK_SETUPS)}",
        f"- Policy combos: {list(POLICY_COMBOS)}",
        f"- Scoring methods: {[x[0] for x in SCORING_METHODS]}",
        "- Threshold: q99 calibrated on train-normal pool scores with selected-memory self-matches excluded.",
        "",
        "## Main Comparisons",
        "",
        "```",
        comparisons.to_string(index=False),
        "```",
    ]
    if skipped:
        lines.extend(["", "## Skipped Groups", ""])
        for machine_type, machine_id, train_n, test_n in skipped:
            lines.append(f"- `{machine_type}/{machine_id}`: train_normals={train_n}, labelled_test={test_n}")
    (out_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nOutputs: {out_dir}")
    print(comparisons.to_string(index=False))
    return metrics
