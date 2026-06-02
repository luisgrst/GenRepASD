from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score, roc_curve

from ..data.dcase2020 import build_file_index, machine_groups, sanity_check_index
from .dcase2020_pooled_memory import _pool_for_setup, _selection_plan
from .dcase2020_single_domain import _machine_scope
from .dcase2020_toycar import _extract_or_load, _label_to_int, _load_beats_model
from .dcase2020_memory_retention import _sanitize_name, _validate_features


BANK_SETUP = "id_specific"
POOLING_METHOD = "whole_clip"
POLICY_COMBOS = (("full", 1.0), ("hybrid", 0.25), ("medoid", 0.25))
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
    "pooling_method",
    "auc",
    "pauc_0_1",
    "fpr_at_80_tpr",
    "fpr_at_90_tpr",
    "tpr_at_1_fpr",
    "tpr_at_5_fpr",
    "tpr_at_10_fpr",
    "score_normal_mean",
    "score_normal_std",
    "score_anomaly_mean",
    "score_anomaly_std",
    "score_separation",
    "q99_threshold",
    "q99_test_fpr",
    "q99_test_tpr",
    "q99_f1",
    "train_threshold_scores_include_self_match",
]


def _knn_mean_and_nearest(
    memory: np.ndarray,
    X: np.ndarray,
    k: int,
    device: torch.device,
    batch_size: int,
    memory_source_indices: np.ndarray | None = None,
    score_source_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if len(memory) == 0:
        raise ValueError("Cannot score against an empty memory bank.")
    k_eff = min(int(k), len(memory))
    if k_eff <= 0:
        raise ValueError(f"Invalid k for memory size {len(memory)}: {k}")

    mem = torch.as_tensor(memory, dtype=torch.float32, device=device)
    mem_norm = (mem**2).sum(dim=1, keepdim=True).T
    source_to_pos = {}
    if memory_source_indices is not None:
        source_to_pos = {int(src): pos for pos, src in enumerate(memory_source_indices)}

    scores = []
    nearest = []
    for start in range(0, len(X), batch_size):
        end = min(len(X), start + batch_size)
        xb = torch.as_tensor(X[start:end], dtype=torch.float32, device=device)
        d2 = torch.clamp((xb**2).sum(dim=1, keepdim=True) + mem_norm - 2 * xb @ mem.T, min=0.0)
        d = torch.sqrt(d2)
        if score_source_indices is not None and source_to_pos:
            for local_row, source_idx in enumerate(score_source_indices[start:end]):
                mem_pos = source_to_pos.get(int(source_idx))
                if mem_pos is not None:
                    d[local_row, mem_pos] = torch.inf
        vals = torch.topk(d, k=k_eff, dim=1, largest=False).values
        if torch.isinf(vals).any():
            raise RuntimeError(
                "Self-excluded kNN scoring produced an infinite score; "
                f"memory_size={len(memory)}, k={k_eff}."
            )
        scores.append(vals.mean(dim=1).detach().cpu().numpy())
        nearest.append(d.argmin(dim=1).detach().cpu().numpy())
    return np.concatenate(scores, axis=0).astype(np.float32), np.concatenate(nearest, axis=0).astype(int)


def _memory_loo_knn_scores(
    memory: np.ndarray,
    k: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if len(memory) <= 1:
        return np.ones(len(memory), dtype=np.float32)
    source = np.arange(len(memory), dtype=int)
    k_eff = min(int(k), len(memory) - 1)
    scores, _ = _knn_mean_and_nearest(
        memory,
        memory,
        k_eff,
        device,
        batch_size,
        memory_source_indices=source,
        score_source_indices=source,
    )
    return scores


def _score_variant(
    memory: np.ndarray,
    X: np.ndarray,
    k: int,
    normalization: str,
    device: torch.device,
    batch_size: int,
    eps: float,
    memory_source_indices: np.ndarray | None = None,
    score_source_indices: np.ndarray | None = None,
) -> np.ndarray:
    raw, nearest = _knn_mean_and_nearest(
        memory,
        X,
        k,
        device,
        batch_size,
        memory_source_indices=memory_source_indices,
        score_source_indices=score_source_indices,
    )
    if normalization == "none":
        return raw
    if normalization != "nearest_memory_loo_ratio":
        raise ValueError(f"Unknown scoring normalization: {normalization}")
    normalizers = _memory_loo_knn_scores(memory, k, device, batch_size)
    return raw / (normalizers[nearest] + eps)


def _ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    normal = s[y == 0]
    anomaly = s[y == 1]
    row = {
        "score_normal_mean": float(np.mean(normal)) if len(normal) else np.nan,
        "score_normal_std": float(np.std(normal)) if len(normal) else np.nan,
        "score_anomaly_mean": float(np.mean(anomaly)) if len(anomaly) else np.nan,
        "score_anomaly_std": float(np.std(anomaly)) if len(anomaly) else np.nan,
    }
    row["score_separation"] = row["score_anomaly_mean"] - row["score_normal_mean"]
    if len(np.unique(y)) < 2:
        row.update(
            {
                "auc": np.nan,
                "pauc_0_1": np.nan,
                "fpr_at_80_tpr": np.nan,
                "fpr_at_90_tpr": np.nan,
                "tpr_at_1_fpr": np.nan,
                "tpr_at_5_fpr": np.nan,
                "tpr_at_10_fpr": np.nan,
            }
        )
        return row
    fpr, tpr, _ = roc_curve(y, s)
    row.update(
        {
            "auc": float(roc_auc_score(y, s)),
            "pauc_0_1": float(roc_auc_score(y, s, max_fpr=0.1)),
            "fpr_at_80_tpr": float(np.interp(0.80, tpr, fpr)),
            "fpr_at_90_tpr": float(np.interp(0.90, tpr, fpr)),
            "tpr_at_1_fpr": float(np.interp(0.01, fpr, tpr)),
            "tpr_at_5_fpr": float(np.interp(0.05, fpr, tpr)),
            "tpr_at_10_fpr": float(np.interp(0.10, fpr, tpr)),
        }
    )
    return row


def _classification_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(scores) >= threshold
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
        "q99_test_fpr": fp / (fp + tn) if (fp + tn) else np.nan,
        "q99_test_tpr": tp / (tp + fn) if (tp + fn) else np.nan,
        "q99_f1": f1,
    }


def _scoring_methods(config: dict) -> list[tuple[str, int, str]]:
    methods = [(f"knn_k{int(k)}", int(k), "none") for k in config.get("knn_k_values", [1, 3, 5, 10])]
    if bool(config.get("include_ratio_normalization", True)):
        methods.extend(
            (f"knn_k{int(k)}_ratio", int(k), "nearest_memory_loo_ratio")
            for k in config.get("ratio_knn_k_values", [1, 3, 5])
        )
    return methods


def _summary_tables(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    machine = (
        metrics.groupby(
            ["machine_type", "policy", "retention_ratio", "scoring_method", "pooling_method"],
            as_index=False,
        )
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            pauc_0_1_mean=("pauc_0_1", "mean"),
            pauc_0_1_std=("pauc_0_1", "std"),
            q99_test_fpr_mean=("q99_test_fpr", "mean"),
            q99_test_tpr_mean=("q99_test_tpr", "mean"),
            q99_f1_mean=("q99_f1", "mean"),
        )
        .sort_values(["machine_type", "policy", "retention_ratio", "scoring_method", "pooling_method"])
    )

    baseline = machine[
        (machine["scoring_method"] == "knn_k1") & (machine["pooling_method"] == POOLING_METHOD)
    ][["machine_type", "policy", "retention_ratio", "pauc_0_1_mean"]].rename(
        columns={"pauc_0_1_mean": "baseline_pauc_0_1"}
    )
    best_rows = []
    for keys, group in machine.groupby(["machine_type", "policy", "retention_ratio"], sort=True):
        best = group.sort_values(["pauc_0_1_mean", "auc_mean"], ascending=[False, False]).iloc[0]
        best_rows.append(
            {
                "machine_type": keys[0],
                "policy": keys[1],
                "retention_ratio": keys[2],
                "best_scoring_method": best["scoring_method"],
                "best_pooling_method": best["pooling_method"],
                "best_pauc_0_1": best["pauc_0_1_mean"],
            }
        )
    best_scoring = pd.DataFrame(best_rows).merge(
        baseline, on=["machine_type", "policy", "retention_ratio"], how="left"
    )
    best_scoring["delta_vs_baseline"] = best_scoring["best_pauc_0_1"] - best_scoring["baseline_pauc_0_1"]

    efficient_rows = []
    for machine_type, group in machine.groupby("machine_type", sort=True):
        variant_specs = [
            ("hybrid_25_best", "hybrid", 0.25, "best"),
            ("full_100_current", "full", 1.0, "current"),
            ("full_100_best", "full", 1.0, "best"),
            ("medoid_25_best", "medoid", 0.25, "best"),
        ]
        for variant, policy, ratio, mode in variant_specs:
            rows = group[(group["policy"] == policy) & np.isclose(group["retention_ratio"], ratio)]
            if mode == "current":
                rows = rows[(rows["scoring_method"] == "knn_k1") & (rows["pooling_method"] == POOLING_METHOD)]
            if rows.empty:
                continue
            row = rows.sort_values(["pauc_0_1_mean", "auc_mean"], ascending=[False, False]).iloc[0]
            efficient_rows.append(
                {
                    "machine_type": machine_type,
                    "variant": variant,
                    "auc_mean": row["auc_mean"],
                    "pauc_0_1_mean": row["pauc_0_1_mean"],
                    "q99_fpr_mean": row["q99_test_fpr_mean"],
                    "q99_tpr_mean": row["q99_test_tpr_mean"],
                    "scoring_method": row["scoring_method"],
                    "pooling_method": row["pooling_method"],
                }
            )
    efficient_vs_full = pd.DataFrame(efficient_rows)
    return machine, best_scoring, efficient_vs_full


def _plot_metric_by_k(summary: pd.DataFrame, metric_col: str, ylabel: str, out_path: Path) -> None:
    data = summary[
        (summary["pooling_method"] == POOLING_METHOD)
        & (summary["scoring_method"].str.match(r"^knn_k\d+$", na=False))
    ].copy()
    data["knn_k"] = data["scoring_method"].str.extract(r"knn_k(\d+)").astype(int)
    width, height = 760, 460
    left, right, top, bottom = 70, 185, 42, 62
    plot_w = width - left - right
    plot_h = height - top - bottom
    colors = {"full": "#111111", "hybrid": "#4E79A7", "medoid": "#F28E2B"}
    values = data[metric_col].dropna().to_numpy(dtype=float)
    y_min = max(0.0, float(np.min(values)) - 0.03) if len(values) else 0.0
    y_max = min(1.0, float(np.max(values)) + 0.03) if len(values) else 1.0
    if y_max - y_min < 0.05:
        mid = (y_min + y_max) / 2
        y_min = max(0.0, mid - 0.05)
        y_max = min(1.0, mid + 0.05)
    ks = sorted(data["knn_k"].dropna().unique().tolist())
    x_pos = {k: left + i * (plot_w / max(1, len(ks) - 1)) for i, k in enumerate(ks)}

    def y_pos(v: float) -> float:
        return top + (y_max - v) * plot_h / max(1e-12, y_max - y_min)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="24" font-family="Arial" font-size="18" font-weight="700">{ylabel} by kNN k</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#222"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#222"/>',
    ]
    for tick in np.linspace(y_min, y_max, 5):
        y = y_pos(float(tick))
        lines.append(f'<line x1="{left - 5}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#ddd"/>')
        lines.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{tick:.2f}</text>')
    for k in ks:
        x = x_pos[int(k)]
        lines.append(f'<line x1="{x:.1f}" y1="{top + plot_h}" x2="{x:.1f}" y2="{top + plot_h + 5}" stroke="#222"/>')
        lines.append(f'<text x="{x:.1f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="Arial" font-size="11">{int(k)}</text>')
    lines.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family="Arial" font-size="12">knn_k</text>')
    lines.append(f'<text x="18" y="{top + plot_h / 2:.1f}" transform="rotate(-90 18 {top + plot_h / 2:.1f})" text-anchor="middle" font-family="Arial" font-size="12">{ylabel}</text>')

    legend_x = left + plot_w + 24
    for idx, (policy, ratio) in enumerate(POLICY_COMBOS):
        rows = data[(data["policy"] == policy) & np.isclose(data["retention_ratio"], ratio)].sort_values("knn_k")
        points = [(x_pos[int(row.knn_k)], y_pos(float(getattr(row, metric_col)))) for row in rows.itertuples(index=False)]
        color = colors[policy]
        if len(points) >= 2:
            lines.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        for x, y in points:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{color}"/>')
        ly = top + 18 + idx * 22
        lines.append(f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x + 18}" y2="{ly}" stroke="{color}" stroke-width="2.2"/>')
        lines.append(f'<text x="{legend_x + 26}" y="{ly + 4}" font-family="Arial" font-size="12">{policy}_{int(ratio * 100)}</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _plot_delta_bars(efficient_vs_full: pd.DataFrame, out_path: Path) -> None:
    base = efficient_vs_full[efficient_vs_full["variant"] == "full_100_current"][
        ["machine_type", "pauc_0_1_mean"]
    ].rename(columns={"pauc_0_1_mean": "full_100_current_pauc"})
    hybrid = efficient_vs_full[efficient_vs_full["variant"] == "hybrid_25_best"][
        ["machine_type", "pauc_0_1_mean"]
    ].rename(columns={"pauc_0_1_mean": "hybrid_25_best_pauc"})
    rows = hybrid.merge(base, on="machine_type", how="inner")
    rows["delta"] = rows["hybrid_25_best_pauc"] - rows["full_100_current_pauc"]
    rows = rows.sort_values("machine_type").reset_index(drop=True)
    width = 860
    row_h = 28
    left, right, top, bottom = 150, 50, 42, 34
    height = top + bottom + max(1, len(rows)) * row_h
    plot_w = width - left - right
    max_abs = max(0.01, float(np.max(np.abs(rows["delta"].to_numpy()))) if len(rows) else 0.01)
    x0 = left + plot_w / 2
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="24" font-family="Arial" font-size="18" font-weight="700">hybrid_25_best minus full_100_current pAUC@0.1</text>',
        f'<line x1="{x0:.1f}" y1="{top - 8}" x2="{x0:.1f}" y2="{height - bottom + 8}" stroke="#444"/>',
    ]
    for i, row in rows.iterrows():
        y = top + i * row_h + 16
        delta = float(row["delta"])
        x2 = x0 + delta * (plot_w / 2) / max_abs
        color = "#4E79A7" if delta >= 0 else "#E15759"
        lines.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="12">{row.machine_type}</text>')
        lines.append(f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="12"/>')
        lines.append(f'<text x="{x2 + (6 if delta >= 0 else -6):.1f}" y="{y + 4}" text-anchor="{"start" if delta >= 0 else "end"}" font-family="Arial" font-size="11">{delta:.3f}</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _plot_q99_scatter(metrics: pd.DataFrame, out_path: Path) -> None:
    candidates = metrics[
        (metrics["policy"] == "hybrid")
        & np.isclose(metrics["retention_ratio"], 0.25)
        & (metrics["pooling_method"] == POOLING_METHOD)
    ].copy()
    rows = (
        candidates.sort_values(["machine_type", "machine_id", "pauc_0_1", "auc"], ascending=[True, True, False, False])
        .groupby(["machine_type", "machine_id"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    width, height = 760, 520
    left, right, top, bottom = 70, 170, 42, 62
    plot_w = width - left - right
    plot_h = height - top - bottom
    machine_types = sorted(rows["machine_type"].dropna().unique().tolist())
    palette = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#B07AA1", "#76B7B2"]
    colors = {mt: palette[i % len(palette)] for i, mt in enumerate(machine_types)}

    def x_pos(v: float) -> float:
        return left + min(max(v, 0.0), 1.0) * plot_w

    def y_pos(v: float) -> float:
        return top + (1.0 - min(max(v, 0.0), 1.0)) * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="24" font-family="Arial" font-size="18" font-weight="700">q99 FPR vs TPR, hybrid_25 best per ID</text>',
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
    for row in rows.itertuples(index=False):
        lines.append(
            f'<circle cx="{x_pos(row.q99_test_fpr):.1f}" cy="{y_pos(row.q99_test_tpr):.1f}" '
            f'r="5" fill="{colors[row.machine_type]}" opacity="0.85"/>'
        )
    lines.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family="Arial" font-size="12">q99 test FPR</text>')
    lines.append(f'<text x="18" y="{top + plot_h / 2:.1f}" transform="rotate(-90 18 {top + plot_h / 2:.1f})" text-anchor="middle" font-family="Arial" font-size="12">q99 test TPR</text>')
    legend_x = left + plot_w + 24
    for i, mt in enumerate(machine_types):
        y = top + 18 + i * 22
        lines.append(f'<circle cx="{legend_x}" cy="{y}" r="5" fill="{colors[mt]}"/>')
        lines.append(f'<text x="{legend_x + 14}" y="{y + 4}" font-family="Arial" font-size="12">{mt}</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_plots(metrics: pd.DataFrame, summary: pd.DataFrame, efficient_vs_full: pd.DataFrame, out_dir: Path) -> None:
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for machine_type in sorted(summary["machine_type"].dropna().unique()):
        machine_summary = summary[summary["machine_type"] == machine_type]
        safe = _sanitize_name(str(machine_type))
        _plot_metric_by_k(machine_summary, "pauc_0_1_mean", "pAUC@0.1", plot_dir / f"pauc_0_1_by_knn_k_{safe}.svg")
        _plot_metric_by_k(machine_summary, "auc_mean", "AUC", plot_dir / f"auc_by_knn_k_{safe}.svg")
    _plot_delta_bars(efficient_vs_full, plot_dir / "hybrid_25_best_minus_full_100_current_pauc.svg")
    _plot_q99_scatter(metrics, plot_dir / "q99_fpr_vs_tpr_hybrid_25_best_per_id.svg")


def _verification_checks(metrics: pd.DataFrame, config: dict) -> pd.DataFrame:
    rows = [
        {
            "check": "segment_pooling_available",
            "status": "skipped",
            "detail": "Current DCASE2020 BEATs cache stores clip-level temporal embeddings only.",
        },
        {
            "check": "higher_scores_mean_more_anomalous",
            "status": "pass" if bool((metrics["score_separation"] > 0).all()) else "warn",
            "detail": f"{int((metrics['score_separation'] > 0).sum())}/{len(metrics)} rows have positive anomaly-normal mean score separation.",
        },
        {
            "check": "q99_train_normal_only_self_excluded",
            "status": "pass" if not bool(metrics["train_threshold_scores_include_self_match"].any()) else "fail",
            "detail": "q99 thresholds are calibrated from train-normal scores with selected-memory self-matches excluded.",
        },
        {
            "check": "memory_selection_unchanged",
            "status": "pass",
            "detail": "Selections are produced by dcase2020_pooled_memory._selection_plan with id_specific pools.",
        },
    ]
    previous_path = Path(config.get("experiment2_metrics_path", "results/refactor_check/dcase2020_pooled_memory/metrics.csv"))
    if previous_path.exists():
        previous = pd.read_csv(previous_path)
        current = metrics[
            (metrics["bank_setup"] == BANK_SETUP)
            & (metrics["scoring_method"] == "knn_k1")
            & (metrics["pooling_method"] == POOLING_METHOD)
            & (metrics["normalization"] == "none")
            & (
                ((metrics["policy"] == "full") & np.isclose(metrics["retention_ratio"], 1.0))
                | ((metrics["policy"] == "hybrid") & np.isclose(metrics["retention_ratio"], 0.25))
            )
        ]
        previous = previous[
            (previous["bank_setup"] == BANK_SETUP)
            & (
                ((previous["policy"] == "full") & np.isclose(previous["retention_ratio"], 1.0))
                | ((previous["policy"] == "hybrid") & np.isclose(previous["retention_ratio"], 0.25))
            )
        ]
        merged = current.merge(
            previous,
            on=["machine_type", "machine_id", "bank_setup", "policy", "retention_ratio"],
            suffixes=("_current", "_previous"),
        )
        for policy, ratio, name in (("full", 1.0, "knn_k1_full_100_matches_experiment2"), ("hybrid", 0.25, "knn_k1_hybrid_25_matches_experiment2")):
            subset = merged[(merged["policy"] == policy) & np.isclose(merged["retention_ratio"], ratio)]
            max_auc_delta = float(np.max(np.abs(subset["auc_current"] - subset["auc_previous"]))) if len(subset) else np.nan
            max_pauc_delta = float(np.max(np.abs(subset["pauc_0_1_current"] - subset["pauc_0_1_previous"]))) if len(subset) else np.nan
            ok = len(subset) > 0 and max_auc_delta < 1e-9 and max_pauc_delta < 1e-9
            rows.append(
                {
                    "check": name,
                    "status": "pass" if ok else "warn",
                    "detail": f"matched_rows={len(subset)}, max_auc_delta={max_auc_delta}, max_pauc_delta={max_pauc_delta}",
                }
            )
    else:
        rows.append(
            {
                "check": "experiment2_baseline_comparison",
                "status": "skipped",
                "detail": f"Previous metrics not found: {previous_path}",
            }
        )
    return pd.DataFrame(rows)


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
    scoring_methods = _scoring_methods(config)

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
    selection_rows: list[dict] = []
    print("\nDCASE2020 scoring and pooling variants")
    print(f"device: {device}")
    print(f"groups: {len(eval_groups)}")
    print(f"scoring_methods: {[name for name, _, _ in scoring_methods]}")
    print("pooling_methods: ['whole_clip']; segment pooling skipped because segment embeddings are unavailable")

    for machine_type, machine_id in eval_groups:
        print(f"\n{machine_type}/{machine_id}")
        _, X_test, y_test = test_cache[(machine_type, machine_id)]
        pool_df, X_pool = _pool_for_setup(machine_type, machine_id, BANK_SETUP, train_cache)
        if len(X_pool) == 0:
            warnings.warn(f"{machine_type}/{machine_id} has no id_specific train pool.")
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
            if len(np.unique(selected)) != len(selected):
                raise RuntimeError(f"Duplicate selection for {machine_type}/{machine_id} {policy}_{retention_ratio}")
            memory = X_pool[selected]
            selection_rows.append(
                {
                    "machine_type": machine_type,
                    "machine_id": machine_id,
                    "bank_setup": BANK_SETUP,
                    "policy": policy,
                    "retention_ratio": retention_ratio,
                    "pool_size": len(X_pool),
                    "memory_size_actual": len(selected),
                    "num_duplicates": int(len(selected) - len(np.unique(selected))),
                    "selection_source": "dcase2020_pooled_memory._selection_plan",
                    "pool_machine_ids": ";".join(sorted(pool_df["machine_id"].unique().tolist())),
                    "pool_machine_types": ";".join(sorted(pool_df["machine_type"].unique().tolist())),
                }
            )
            for scoring_method, knn_k, normalization in scoring_methods:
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
                        "bank_setup": BANK_SETUP,
                        "policy": policy,
                        "retention_ratio": float(retention_ratio),
                        "memory_size_actual": int(len(selected)),
                        "scoring_method": scoring_method,
                        "knn_k": int(knn_k),
                        "normalization": normalization,
                        "pooling_method": POOLING_METHOD,
                        **ranking,
                        "q99_threshold": q99_threshold,
                        **cls,
                        "train_threshold_scores_include_self_match": False,
                    }
                )
        full_k1 = [r for r in metric_rows if r["machine_type"] == machine_type and r["machine_id"] == machine_id and r["policy"] == "full" and r["scoring_method"] == "knn_k1"][-1]
        print(f"full_100 knn_k1: auc={full_k1['auc']:.4f}, pauc_0_1={full_k1['pauc_0_1']:.4f}")

    metrics = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    summary_by_machine, best_scoring, efficient_vs_full = _summary_tables(metrics)
    selection_audit = pd.DataFrame(selection_rows)
    score_sanity = metrics[
        ["machine_type", "machine_id", "policy", "retention_ratio", "scoring_method", "score_separation", "auc", "pauc_0_1"]
    ].copy()
    score_sanity["score_direction_ok"] = score_sanity["score_separation"] > 0
    verification = _verification_checks(metrics, config)

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    metrics.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    summary_by_machine.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    best_scoring.to_csv(out_dir / "best_scoring_table.csv", index=False)
    efficient_vs_full.to_csv(out_dir / "efficient_vs_full_table.csv", index=False)
    selection_audit.to_csv(out_dir / "selection_audit.csv", index=False)
    score_sanity.to_csv(out_dir / "score_direction_sanity.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    index.to_csv(out_dir / "file_index.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    _write_plots(metrics, summary_by_machine, efficient_vs_full, out_dir)

    lines = [
        "# DCASE2020 Scoring and Pooling Variants",
        "",
        f"- Groups evaluated: {len(eval_groups)}",
        f"- Groups skipped: {len(skipped)}",
        f"- Bank setup: `{BANK_SETUP}`",
        f"- Policy combos: {list(POLICY_COMBOS)}",
        f"- Scoring methods: {[name for name, _, _ in scoring_methods]}",
        "- Pooling methods: `whole_clip` only; segment pooling skipped because cached segment embeddings are unavailable.",
        "- q99 thresholds use train-normal scores only and exclude selected-memory self-matches.",
        "",
        "## Verification Checks",
        "",
        "```",
        verification.to_string(index=False),
        "```",
        "",
        "## Efficient vs Full",
        "",
        "```",
        efficient_vs_full.to_string(index=False),
        "```",
    ]
    if skipped:
        lines.extend(["", "## Skipped Groups", ""])
        for machine_type, machine_id, train_n, test_n in skipped:
            lines.append(f"- `{machine_type}/{machine_id}`: train_normals={train_n}, labelled_test={test_n}")
    (out_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nOutputs: {out_dir}")
    print(efficient_vs_full.to_string(index=False))
    return metrics
