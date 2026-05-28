from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
import yaml

from ..data.dcase2020 import build_file_index, machine_groups, sanity_check_index
from .dcase2020_pooled_memory import BANK_SETUPS, _pool_for_setup, _selection_plan
from .dcase2020_single_domain import _machine_scope
from .dcase2020_toycar import _extract_or_load, _label_to_int, _load_beats_model
from .dcase2020_memory_retention import _distance_scores, _ranking_row, _sanitize_name, _validate_features


POLICIES = ("full", "medoid", "hybrid")
THRESHOLD_RULES = ("q95", "q99", "q995", "mean_plus_3std")
METRIC_COLUMNS = [
    "machine_type",
    "machine_id",
    "bank_setup",
    "policy",
    "retention_ratio",
    "memory_size_actual",
    "threshold_rule",
    "threshold_value",
    "train_score_mean",
    "train_score_std",
    "train_score_p95",
    "train_score_p99",
    "train_score_p995",
    "test_auc",
    "test_pauc_0_1",
    "test_fpr",
    "test_tpr",
    "precision",
    "recall",
    "f1",
    "tp",
    "fp",
    "tn",
    "fn",
    "num_test_normal",
    "num_test_anomaly",
    "train_threshold_scores_include_self_match",
]


def _scores_excluding_self(
    memory: np.ndarray,
    X: np.ndarray,
    memory_source_indices: np.ndarray,
    score_source_indices: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if len(memory) == 0:
        raise ValueError("Cannot score against an empty memory bank.")
    mem = torch.as_tensor(memory, dtype=torch.float32, device=device)
    mem_index_to_pos = {int(src): pos for pos, src in enumerate(memory_source_indices)}
    out = []
    m_norm = (mem**2).sum(dim=1, keepdim=True).T
    for start in range(0, len(X), batch_size):
        end = min(len(X), start + batch_size)
        xb = torch.as_tensor(X[start:end], dtype=torch.float32, device=device)
        d2 = torch.clamp((xb**2).sum(dim=1, keepdim=True) + m_norm - 2 * xb @ mem.T, min=0.0)
        d = torch.sqrt(d2)
        for local_row, source_idx in enumerate(score_source_indices[start:end]):
            mem_pos = mem_index_to_pos.get(int(source_idx))
            if mem_pos is not None:
                d[local_row, mem_pos] = torch.inf
        vals = d.min(dim=1).values
        if torch.isinf(vals).any():
            raise RuntimeError("Self-exclusion produced an infinite threshold score; memory bank is too small.")
        out.append(vals.detach().cpu().numpy())
    return np.concatenate(out, axis=0)


def _threshold_values(train_scores: np.ndarray) -> dict[str, float]:
    return {
        "q95": float(np.percentile(train_scores, 95)),
        "q99": float(np.percentile(train_scores, 99)),
        "q995": float(np.percentile(train_scores, 99.5)),
        "mean_plus_3std": float(np.mean(train_scores) + 3.0 * np.std(train_scores)),
    }


def _classification_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=int)
    pred = scores >= threshold
    pos = y == 1
    neg = y == 0
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & neg))
    tn = int(np.sum(~pred & neg))
    fn = int(np.sum(~pred & pos))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "test_fpr": fp / (fp + tn) if (fp + tn) else np.nan,
        "test_tpr": tp / (tp + fn) if (tp + fn) else np.nan,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "num_test_normal": int(np.sum(neg)),
        "num_test_anomaly": int(np.sum(pos)),
    }


def _result_rows(
    machine_type: str,
    machine_id: str,
    bank_setup: str,
    policy: str,
    retention_ratio: float,
    memory_size_actual: int,
    train_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    include_self_match: bool,
) -> list[dict]:
    ranking = _ranking_row(
        machine_type,
        machine_id,
        policy,
        retention_ratio,
        memory_size_actual,
        None,
        y_test,
        test_scores,
    )
    train_stats = {
        "train_score_mean": float(np.mean(train_scores)),
        "train_score_std": float(np.std(train_scores)),
        "train_score_p95": float(np.percentile(train_scores, 95)),
        "train_score_p99": float(np.percentile(train_scores, 99)),
        "train_score_p995": float(np.percentile(train_scores, 99.5)),
    }
    rows = []
    for rule, threshold in _threshold_values(train_scores).items():
        cls = _classification_metrics(y_test, test_scores, threshold)
        rows.append(
            {
                "machine_type": machine_type,
                "machine_id": machine_id,
                "bank_setup": bank_setup,
                "policy": policy,
                "retention_ratio": float(retention_ratio),
                "memory_size_actual": int(memory_size_actual),
                "threshold_rule": rule,
                "threshold_value": threshold,
                **train_stats,
                "test_auc": ranking["auc"],
                "test_pauc_0_1": ranking["pauc_0_1"],
                **cls,
                "train_threshold_scores_include_self_match": bool(include_self_match),
            }
        )
    return rows


def _summary_tables(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    machine = (
        metrics.groupby(["machine_type", "bank_setup", "policy", "retention_ratio", "threshold_rule"], as_index=False)
        .agg(
            test_fpr_mean=("test_fpr", "mean"),
            test_fpr_std=("test_fpr", "std"),
            test_tpr_mean=("test_tpr", "mean"),
            test_tpr_std=("test_tpr", "std"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
            f1_mean=("f1", "mean"),
            test_auc_mean=("test_auc", "mean"),
            test_pauc_0_1_mean=("test_pauc_0_1", "mean"),
        )
        .sort_values(["machine_type", "bank_setup", "policy", "retention_ratio", "threshold_rule"])
    )
    stability = (
        metrics.groupby(["bank_setup", "policy", "retention_ratio", "threshold_rule"], as_index=False)
        .agg(
            test_fpr_mean=("test_fpr", "mean"),
            test_fpr_std=("test_fpr", "std"),
            test_fpr_max=("test_fpr", "max"),
            test_tpr_mean=("test_tpr", "mean"),
            test_tpr_std=("test_tpr", "std"),
            f1_mean=("f1", "mean"),
        )
        .sort_values(["bank_setup", "policy", "retention_ratio", "threshold_rule"])
    )

    worst_rows = []
    group_cols = ["bank_setup", "policy", "retention_ratio", "threshold_rule"]
    for keys, group in metrics.groupby(group_cols, sort=True):
        row = group.sort_values(["test_fpr", "test_tpr"], ascending=[False, True]).iloc[0]
        worst_rows.append(
            {
                "bank_setup": keys[0],
                "policy": keys[1],
                "retention_ratio": keys[2],
                "threshold_rule": keys[3],
                "worst_fpr_machine_type": row["machine_type"],
                "worst_fpr_machine_id": row["machine_id"],
                "worst_test_fpr": row["test_fpr"],
                "corresponding_test_tpr": row["test_tpr"],
                "corresponding_f1": row["f1"],
            }
        )
    worst = pd.DataFrame(worst_rows).sort_values(group_cols)
    return machine, stability, worst


def _plot_bar_summary(data: pd.DataFrame, value_col: str, title: str, out_path: Path) -> None:
    rows = data.sort_values(["threshold_rule", "bank_setup", "policy", "retention_ratio"]).reset_index(drop=True)
    width = 1180
    row_h = 18
    left, right, top, bottom = 360, 40, 42, 40
    height = top + bottom + max(1, len(rows)) * row_h
    plot_w = width - left - right
    values = rows[value_col].fillna(0).to_numpy(dtype=float)
    vmax = max(0.01, float(np.max(values)) if len(values) else 0.01)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="24" font-family="Arial" font-size="18" font-weight="700">{title}</text>',
    ]
    for i, row in rows.iterrows():
        y = top + i * row_h + 12
        value = float(row[value_col])
        bar_w = value * plot_w / vmax
        label = f"{row.threshold_rule} {row.bank_setup} {row.policy} {row.retention_ratio:g}"
        lines.append(f'<text x="{left - 8}" y="{y + 3}" text-anchor="end" font-family="Arial" font-size="10">{label}</text>')
        lines.append(f'<rect x="{left}" y="{y - 7}" width="{bar_w:.1f}" height="10" fill="#4E79A7"/>')
        lines.append(f'<text x="{left + bar_w + 5:.1f}" y="{y + 3}" font-family="Arial" font-size="10">{value:.3f}</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _plot_scatter(metrics: pd.DataFrame, out_path: Path) -> None:
    data = metrics[
        (metrics["threshold_rule"].isin(["q95", "q99"]))
        & (
            ((metrics["policy"] == "full") & (metrics["retention_ratio"] == 1.0))
            | ((metrics["policy"] == "hybrid") & (metrics["retention_ratio"] == 0.25))
        )
    ].copy()
    width, height = 820, 560
    left, right, top, bottom = 70, 230, 42, 62
    plot_w = width - left - right
    plot_h = height - top - bottom
    colors = {"id_specific": "#4E79A7", "machine_type_pooled": "#59A14F", "leave_one_id_out": "#E15759"}
    shapes = {("full", "q95"): 4.0, ("full", "q99"): 6.0, ("hybrid", "q95"): 4.0, ("hybrid", "q99"): 6.0}

    def x_pos(v: float) -> float:
        return left + min(max(v, 0.0), 1.0) * plot_w

    def y_pos(v: float) -> float:
        return top + (1.0 - min(max(v, 0.0), 1.0)) * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="24" font-family="Arial" font-size="18" font-weight="700">FPR vs TPR, q95/q99 full vs hybrid_25</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#222"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#222"/>',
    ]
    for tick in np.linspace(0, 1, 6):
        x = x_pos(float(tick))
        y = y_pos(float(tick))
        lines.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#eee"/>')
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#eee"/>')
        lines.append(f'<text x="{x:.1f}" y="{top + plot_h + 20}" text-anchor="middle" font-family="Arial" font-size="10">{tick:.1f}</text>')
        lines.append(f'<text x="{left - 10}" y="{y + 3:.1f}" text-anchor="end" font-family="Arial" font-size="10">{tick:.1f}</text>')
    for row in data.itertuples(index=False):
        color = colors[row.bank_setup]
        radius = shapes[(row.policy, row.threshold_rule)]
        opacity = "0.85" if row.policy == "hybrid" else "0.45"
        lines.append(
            f'<circle cx="{x_pos(row.test_fpr):.1f}" cy="{y_pos(row.test_tpr):.1f}" '
            f'r="{radius}" fill="{color}" opacity="{opacity}"/>'
        )
    lines.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family="Arial" font-size="12">test FPR</text>')
    lines.append(f'<text x="18" y="{top + plot_h / 2:.1f}" transform="rotate(-90 18 {top + plot_h / 2:.1f})" text-anchor="middle" font-family="Arial" font-size="12">test TPR</text>')
    legend_x = left + plot_w + 24
    for i, (setup, color) in enumerate(colors.items()):
        y = top + 18 + i * 22
        lines.append(f'<circle cx="{legend_x}" cy="{y}" r="5" fill="{color}"/>')
        lines.append(f'<text x="{legend_x + 14}" y="{y + 4}" font-family="Arial" font-size="12">{setup}</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_plots(metrics: pd.DataFrame, stability: pd.DataFrame, out_dir: Path) -> None:
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    _plot_bar_summary(stability, "test_fpr_mean", "Mean test FPR by threshold rule", plot_dir / "test_fpr_by_threshold.svg")
    _plot_bar_summary(stability, "test_tpr_mean", "Mean test TPR by threshold rule", plot_dir / "test_tpr_by_threshold.svg")
    _plot_bar_summary(stability, "f1_mean", "Mean F1 by threshold rule", plot_dir / "f1_by_threshold.svg")
    _plot_scatter(metrics, plot_dir / "fpr_tpr_scatter_q95_q99_full_vs_hybrid25.svg")


def run(config: dict) -> pd.DataFrame:
    _validate_features(config)
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    retention_ratio = float(config.get("retention_ratio", 0.25))
    k_difficulty = int(config.get("k_difficulty", 5))
    batch_size = int(config.get("batch_size", 32))
    score_batch_size = int(config.get("score_batch_size", 512))
    difficulty_batch_size = int(config.get("difficulty_batch_size", 256))
    medoid_seed = int(config.get("medoid_seed", 0))
    medoid_max_clusters = int(config.get("medoid_max_clusters", 128))
    hybrid_hard_fraction = float(config.get("hybrid_hard_fraction", 0.20))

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
    for machine_type, machine_id in machine_groups(index):
        train_df = index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "train") & (index["label"] == "normal")].reset_index(drop=True)
        if len(train_df):
            X_train, _ = _extract_or_load(model, device, train_df, "train", machine_type, machine_id, batch_size)
            train_cache[(machine_type, machine_id)] = (train_df, X_train)

    test_cache: dict[tuple[str, str], tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    for machine_type, machine_id in eval_groups:
        test_df = index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "test") & (index["label"].isin(["normal", "anomaly"]))].reset_index(drop=True)
        X_test, _ = _extract_or_load(model, device, test_df, "test", machine_type, machine_id, batch_size)
        test_cache[(machine_type, machine_id)] = (test_df, X_test, _label_to_int(test_df["label"]))

    rows: list[dict] = []
    audit_rows: list[dict] = []
    print("\nDCASE2020 threshold stability")
    print(f"device: {device}")
    print(f"groups: {len(eval_groups)}")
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
                [retention_ratio],
                k_difficulty,
                device,
                difficulty_batch_size,
                medoid_seed,
                medoid_max_clusters,
                hybrid_hard_fraction,
            )
            pool_ids = sorted(pool_df["machine_id"].unique().tolist())
            pool_types = sorted(pool_df["machine_type"].unique().tolist())
            for policy, ratio in (("full", 1.0), ("medoid", retention_ratio), ("hybrid", retention_ratio)):
                selected = np.asarray(selections[(policy, ratio)], dtype=int)
                memory = X_pool[selected]
                test_scores = _distance_scores(memory, X_test, device, score_batch_size)
                train_scores = _scores_excluding_self(
                    memory,
                    X_pool,
                    selected,
                    np.arange(len(X_pool), dtype=int),
                    device,
                    score_batch_size,
                )
                rows.extend(
                    _result_rows(
                        machine_type,
                        machine_id,
                        bank_setup,
                        policy,
                        ratio,
                        len(selected),
                        train_scores,
                        y_test,
                        test_scores,
                        include_self_match=False,
                    )
                )
                audit_rows.append(
                    {
                        "machine_type": machine_type,
                        "machine_id": machine_id,
                        "bank_setup": bank_setup,
                        "policy": policy,
                        "retention_ratio": ratio,
                        "pool_size": len(X_pool),
                        "pool_machine_types": ";".join(pool_types),
                        "pool_machine_ids": ";".join(pool_ids),
                        "includes_test_machine_id": machine_id in set(pool_ids),
                        "includes_other_machine_type": any(mt != machine_type for mt in pool_types),
                        "memory_size_actual": len(selected),
                        "num_duplicates": int(len(selected) - len(np.unique(selected))),
                        "train_threshold_scores_include_self_match": False,
                        "prediction_rule": "score >= threshold",
                    }
                )
            full_auc = rows[-12]["test_auc"] if rows else np.nan
            print(f"{bank_setup}: pool={len(X_pool)} full_auc={full_auc:.4f}")

    metrics = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    machine_summary, stability_summary, worst_case = _summary_tables(metrics)
    audit = pd.DataFrame(audit_rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    metrics.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    machine_summary.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    stability_summary.to_csv(out_dir / "threshold_stability_summary.csv", index=False)
    worst_case.to_csv(out_dir / "worst_case_thresholds.csv", index=False)
    audit.to_csv(out_dir / "selection_audit.csv", index=False)
    index.to_csv(out_dir / "file_index.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    _write_plots(metrics, stability_summary, out_dir)

    lines = [
        "# DCASE2020 Threshold Stability",
        "",
        f"- Groups evaluated: {len(eval_groups)}",
        f"- Groups skipped: {len(skipped)}",
        f"- Policies: {list(POLICIES)}",
        f"- Threshold rules: {list(THRESHOLD_RULES)}",
        f"- Compressed retention ratio: {retention_ratio}",
        "- Train threshold scores exclude self-matches when a scored train sample is present in memory.",
        "",
        "## Threshold Stability Summary",
        "",
        "```",
        stability_summary.to_string(index=False),
        "```",
        "",
        "## Worst Cases",
        "",
        "```",
        worst_case.to_string(index=False),
        "```",
    ]
    if skipped:
        lines.extend(["", "## Skipped Groups", ""])
        for machine_type, machine_id, train_n, test_n in skipped:
            lines.append(f"- `{machine_type}/{machine_id}`: train_normals={train_n}, labelled_test={test_n}")
    (out_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nOutputs: {out_dir}")
    print(stability_summary.to_string(index=False))
    return metrics
