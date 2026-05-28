from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
import yaml

from ..data.dcase2020 import build_file_index, machine_groups, sanity_check_index
from .dcase2020_toycar import (
    _extract_or_load,
    _knn1_scores,
    _label_to_int,
    _load_beats_model,
    _safe_ranking_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _machine_scope(config: dict) -> list[str] | None:
    scope = config.get("machine_scope", "all")
    if scope in (None, "all"):
        return None
    if isinstance(scope, str):
        return [scope]
    return list(scope)


def _metric_row(
    machine_type: str,
    machine_id: str,
    train_count: int,
    test_count: int,
    embedding_dim: int,
    y_test: np.ndarray,
    scores: np.ndarray,
) -> dict:
    row = {
        "dataset": "dcase2020",
        "machine_type": machine_type,
        "machine_id": machine_id,
        "variant": "full_train_knn",
        "oracle_ablation": False,
        "seed_count": "all",
        "hard_K": 0,
        "num_train_normals_total": train_count,
        "num_memory_vectors": train_count,
        "num_test_clips": test_count,
        "embedding_dim": embedding_dim,
    }
    row.update(_safe_ranking_metrics(y_test, scores))
    return row


def _summaries(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric = [
        "AUC",
        "pAUC",
        "Recall@0.1%FPR",
        "Recall@0.5%FPR",
        "Recall@1%FPR",
        "Recall@5%FPR",
        "Recall@10%FPR",
        "FPR@80%Recall",
        "FPR@90%Recall",
        "FPR@95%Recall",
        "score_gap",
        "standardized_gap",
        "num_train_normals_total",
        "num_memory_vectors",
        "num_test_clips",
    ]
    by_machine = (
        metrics.groupby(["machine_type", "variant"], as_index=False)[numeric]
        .mean(numeric_only=True)
        .sort_values(["machine_type", "variant"])
    )
    overall = (
        metrics.groupby("variant", as_index=False)[numeric]
        .mean(numeric_only=True)
        .sort_values("variant")
    )
    return by_machine, overall


def run(config: dict) -> pd.DataFrame:
    features = config.get("features", {})
    backend = features.get("backend", "beats_ft1")
    layer = int(features.get("layer", 4))
    pooling = features.get("pooling", "temporal")
    if backend != "beats_ft1" or layer != 4 or pooling != "temporal":
        raise ValueError(
            "DCASE2020 full kNN baseline currently supports only "
            "BEATs ft1, temporal pooling, layer 4."
        )

    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    machine_types = _machine_scope(config)
    index = build_file_index(config.get("dcase2020_root", "../data/dcase2020"), machine_types=machine_types)
    warnings_list = sanity_check_index(index)
    for warning in warnings_list:
        warnings.warn(warning)
    if index.empty:
        raise RuntimeError("No DCASE2020 files found.")

    groups = []
    skipped = []
    for machine_type, machine_id in machine_groups(index):
        train_df = index[
            (index["machine_type"] == machine_type)
            & (index["machine_id"] == machine_id)
            & (index["split"] == "train")
            & (index["label"] == "normal")
        ]
        test_df = index[
            (index["machine_type"] == machine_type)
            & (index["machine_id"] == machine_id)
            & (index["split"] == "test")
            & (index["label"].isin(["normal", "anomaly"]))
        ]
        if len(train_df) and len(test_df):
            groups.append((machine_type, machine_id))
        else:
            skipped.append((machine_type, machine_id, len(train_df), len(test_df)))

    if config.get("smoke_test", False):
        groups = groups[:1]
    if not groups:
        raise RuntimeError("No DCASE2020 machine-ID groups have both train normals and labelled test clips.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_beats_model(config.get("pretrained_model_dir", "../pretrained/beats"), device)
    rows: list[dict] = []

    for machine_type, machine_id in groups:
        train_df = index[
            (index["machine_type"] == machine_type)
            & (index["machine_id"] == machine_id)
            & (index["split"] == "train")
            & (index["label"] == "normal")
        ].reset_index(drop=True)
        test_df = index[
            (index["machine_type"] == machine_type)
            & (index["machine_id"] == machine_id)
            & (index["split"] == "test")
            & (index["label"].isin(["normal", "anomaly"]))
        ].reset_index(drop=True)
        X_train, _ = _extract_or_load(
            model,
            device,
            train_df,
            "train",
            machine_type,
            machine_id,
            int(config.get("batch_size", 32)),
        )
        X_test, _ = _extract_or_load(
            model,
            device,
            test_df,
            "test",
            machine_type,
            machine_id,
            int(config.get("batch_size", 32)),
        )
        y_test = _label_to_int(test_df["label"])
        scores = _knn1_scores(X_train, X_test, device, batch_size=int(config.get("score_batch_size", 512)))
        rows.append(_metric_row(machine_type, machine_id, len(X_train), len(X_test), X_train.shape[1], y_test, scores))

    metrics = pd.DataFrame(rows)
    by_machine, overall = _summaries(metrics)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    by_machine.to_csv(out_dir / "summary_by_machine.csv", index=False)
    overall.to_csv(out_dir / "summary.csv", index=False)
    index.to_csv(out_dir / "file_index.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    lines = [
        "# DCASE2020 Full kNN GenRep Baseline",
        "",
        f"- Backend: `{backend}`",
        f"- Layer: `{layer}`",
        f"- Pooling: `{pooling}`",
        f"- Device: `{device}`",
        f"- Groups evaluated: {len(groups)}",
        f"- Groups skipped: {len(skipped)}",
        "",
        "## Overall",
        "",
        "```",
        overall.to_string(index=False),
        "```",
    ]
    if skipped:
        lines.extend(["", "## Skipped Groups", ""])
        for machine_type, machine_id, train_n, test_n in skipped:
            lines.append(f"- `{machine_type}/{machine_id}`: train_normals={train_n}, labelled_test={test_n}")
    (out_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("\nDCASE2020 full kNN GenRep baseline")
    print(f"device: {device}")
    print(f"outputs: {out_dir}")
    print(overall[["variant", "AUC", "pAUC", "Recall@5%FPR"]].to_string(index=False))
    return metrics
