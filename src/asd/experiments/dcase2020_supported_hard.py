from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import torch
import yaml

from ..data.dcase2020 import build_file_index, machine_groups, sanity_check_index
from .dcase2020_single_domain import _machine_scope
from .dcase2020_toycar import _extract_or_load, _label_to_int, _load_beats_model
from .dcase2020_memory_retention import (
    RATIO_LABELS,
    _distance_scores,
    _leave_one_out_difficulty,
    _ordered_unique,
    _ranking_row,
    _sanitize_name,
    _select_hybrid,
    _select_medoids,
    _select_random,
    _target_size,
    _validate_features,
)


POLICIES = (
    "full",
    "random",
    "medoid",
    "hard",
    "supported_hard",
    "isolated_hard",
    "hybrid",
    "hybrid_supported_hard",
    "hybrid_isolated_hard",
)
PLOT_POLICIES = (
    "random",
    "medoid",
    "hard",
    "supported_hard",
    "isolated_hard",
    "hybrid",
    "hybrid_supported_hard",
    "hybrid_isolated_hard",
    "full",
)
METRIC_COLUMNS = [
    "machine_type",
    "machine_id",
    "policy",
    "retention_ratio",
    "memory_size_requested",
    "memory_size_actual",
    "seed",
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
    "difficulty_mean_selected",
    "difficulty_std_selected",
    "support_distance_mean_selected",
    "support_distance_std_selected",
    "underfilled",
    "num_duplicates",
]


def _policy_color(policy: str) -> str:
    colors = {
        "full": "#111111",
        "random": "#4E79A7",
        "medoid": "#B07AA1",
        "hard": "#E15759",
        "supported_hard": "#59A14F",
        "isolated_hard": "#F28E2B",
        "hybrid": "#EDC948",
        "hybrid_supported_hard": "#76B7B2",
        "hybrid_isolated_hard": "#9C755F",
    }
    return colors.get(policy, "#333333")


def _select_from_candidates_by_hardness(candidates: np.ndarray, difficulty: np.ndarray, target_size: int) -> np.ndarray:
    candidates = np.asarray(candidates, dtype=int)
    if len(candidates) == 0:
        return candidates
    ordered = candidates[np.argsort(-difficulty[candidates])]
    return ordered[: min(target_size, len(ordered))].astype(int)


def _select_supported_hybrid(
    medoid_order: np.ndarray,
    candidate_order: np.ndarray,
    n: int,
    memory_size: int,
    hard_fraction: float,
) -> np.ndarray:
    hard_count = int(round(memory_size * hard_fraction))
    medoid_count = max(0, memory_size - hard_count)
    primary = list(medoid_order[:medoid_count]) + list(candidate_order[:hard_count])
    return _ordered_unique(primary, [medoid_order, candidate_order], n, memory_size)


def _metric_row(
    machine_type: str,
    machine_id: str,
    policy: str,
    retention_ratio: float,
    requested_size: int,
    selected: np.ndarray,
    seed: int | None,
    y_test: np.ndarray,
    scores: np.ndarray,
    difficulty: np.ndarray,
    support_distance: np.ndarray,
    underfilled: bool,
    num_duplicates: int,
) -> dict:
    base = _ranking_row(
        machine_type,
        machine_id,
        policy,
        retention_ratio,
        len(selected),
        seed,
        y_test,
        scores,
    )
    return {
        "machine_type": machine_type,
        "machine_id": machine_id,
        "policy": policy,
        "retention_ratio": float(retention_ratio),
        "memory_size_requested": int(requested_size),
        "memory_size_actual": int(len(selected)),
        "seed": seed,
        "auc": base["auc"],
        "pauc_0_1": base["pauc_0_1"],
        "fpr_at_80_tpr": base["fpr_at_80_tpr"],
        "fpr_at_90_tpr": base["fpr_at_90_tpr"],
        "tpr_at_1_fpr": base["tpr_at_1_fpr"],
        "tpr_at_5_fpr": base["tpr_at_5_fpr"],
        "tpr_at_10_fpr": base["tpr_at_10_fpr"],
        "score_normal_mean": base["score_normal_mean"],
        "score_normal_std": base["score_normal_std"],
        "score_anomaly_mean": base["score_anomaly_mean"],
        "score_anomaly_std": base["score_anomaly_std"],
        "score_separation": base["score_separation"],
        "difficulty_mean_selected": float(np.mean(difficulty[selected])) if len(selected) else np.nan,
        "difficulty_std_selected": float(np.std(difficulty[selected])) if len(selected) else np.nan,
        "support_distance_mean_selected": float(np.mean(support_distance[selected])) if len(selected) else np.nan,
        "support_distance_std_selected": float(np.std(support_distance[selected])) if len(selected) else np.nan,
        "underfilled": bool(underfilled),
        "num_duplicates": int(num_duplicates),
    }


def _summary_tables(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    full_by_id = metrics[metrics["policy"] == "full"][
        ["machine_type", "machine_id", "pauc_0_1"]
    ].rename(columns={"pauc_0_1": "full_pauc_0_1"})
    by_id = (
        metrics.groupby(["machine_type", "machine_id", "policy", "retention_ratio"], as_index=False)
        .agg(
            auc=("auc", "mean"),
            pauc_0_1=("pauc_0_1", "mean"),
            memory_size_requested_mean=("memory_size_requested", "mean"),
            memory_size_actual_mean=("memory_size_actual", "mean"),
            runs=("auc", "count"),
        )
        .merge(full_by_id, on=["machine_type", "machine_id"], how="left")
    )
    by_id["relative_to_full_pauc"] = by_id["pauc_0_1"] - by_id["full_pauc_0_1"]
    by_id = by_id.sort_values(["machine_type", "machine_id", "policy", "retention_ratio"])

    by_machine = (
        metrics.groupby(["machine_type", "policy", "retention_ratio"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            pauc_0_1_mean=("pauc_0_1", "mean"),
            pauc_0_1_std=("pauc_0_1", "std"),
            memory_size_actual_mean=("memory_size_actual", "mean"),
        )
    )
    full_by_machine = by_machine[by_machine["policy"] == "full"][
        ["machine_type", "pauc_0_1_mean"]
    ].rename(columns={"pauc_0_1_mean": "full_pauc_0_1_mean"})
    by_machine = by_machine.merge(full_by_machine, on="machine_type", how="left")
    by_machine["relative_to_full_pauc"] = by_machine["pauc_0_1_mean"] - by_machine["full_pauc_0_1_mean"]
    by_machine = by_machine.sort_values(["machine_type", "policy", "retention_ratio"])
    return by_id, by_machine


def _supported_delta_table(summary_by_machine: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "supported_hard",
        "isolated_hard",
        "hard",
        "medoid",
        "hybrid_supported_hard",
        "hybrid_isolated_hard",
        "hybrid",
    ]
    wide = (
        summary_by_machine[summary_by_machine["policy"].isin(keep)]
        .pivot_table(
            index=["machine_type", "retention_ratio"],
            columns="policy",
            values="pauc_0_1_mean",
            aggfunc="mean",
        )
        .reset_index()
    )
    for policy in keep:
        if policy not in wide.columns:
            wide[policy] = np.nan
    out = wide.rename(
        columns={
            "supported_hard": "supported_hard_pauc",
            "isolated_hard": "isolated_hard_pauc",
            "hard": "hard_pauc",
            "medoid": "medoid_pauc",
            "hybrid_supported_hard": "hybrid_supported_hard_pauc",
            "hybrid_isolated_hard": "hybrid_isolated_hard_pauc",
            "hybrid": "hybrid_pauc",
        }
    )
    out["supported_minus_isolated"] = out["supported_hard_pauc"] - out["isolated_hard_pauc"]
    out["hybrid_supported_minus_hybrid_isolated"] = (
        out["hybrid_supported_hard_pauc"] - out["hybrid_isolated_hard_pauc"]
    )
    out["hybrid_supported_minus_medoid"] = out["hybrid_supported_hard_pauc"] - out["medoid_pauc"]
    out["hybrid_supported_minus_original_hybrid"] = out["hybrid_supported_hard_pauc"] - out["hybrid_pauc"]
    cols = [
        "machine_type",
        "retention_ratio",
        "supported_hard_pauc",
        "isolated_hard_pauc",
        "hard_pauc",
        "medoid_pauc",
        "hybrid_supported_hard_pauc",
        "hybrid_isolated_hard_pauc",
        "supported_minus_isolated",
        "hybrid_supported_minus_hybrid_isolated",
        "hybrid_supported_minus_medoid",
        "hybrid_supported_minus_original_hybrid",
    ]
    return out[cols].sort_values(["machine_type", "retention_ratio"])


def _plot_lines(
    data: pd.DataFrame,
    policies: tuple[str, ...],
    ratios: list[float],
    metric_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    width, height = 880, 500
    left, right, top, bottom = 70, 260, 42, 62
    plot_w = width - left - right
    plot_h = height - top - bottom
    values = data[metric_col].dropna().to_numpy(dtype=float)
    y_min = max(0.0, float(np.min(values)) - 0.03) if len(values) else 0.0
    y_max = min(1.0, float(np.max(values)) + 0.03) if len(values) else 1.0
    if y_max - y_min < 0.05:
        mid = (y_min + y_max) / 2
        y_min = max(0.0, mid - 0.05)
        y_max = min(1.0, mid + 0.05)
    x_pos = {ratio: left + i * (plot_w / max(1, len(ratios) - 1)) for i, ratio in enumerate(ratios)}

    def y_pos(v: float) -> float:
        return top + (y_max - v) * plot_h / max(1e-12, y_max - y_min)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="24" font-family="Arial" font-size="18" font-weight="700">{title}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#222"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#222"/>',
    ]
    for tick in np.linspace(y_min, y_max, 5):
        y = y_pos(float(tick))
        lines.append(f'<line x1="{left - 5}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#ddd"/>')
        lines.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{tick:.2f}</text>'
        )
    for ratio in ratios:
        x = x_pos[ratio]
        label = RATIO_LABELS.get(float(ratio), f"{ratio:g}")
        lines.append(f'<line x1="{x:.1f}" y1="{top + plot_h}" x2="{x:.1f}" y2="{top + plot_h + 5}" stroke="#222"/>')
        lines.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="Arial" font-size="11">{label}</text>'
        )
    lines.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family="Arial" font-size="12">retention_ratio</text>'
    )
    lines.append(
        f'<text x="18" y="{top + plot_h / 2:.1f}" transform="rotate(-90 18 {top + plot_h / 2:.1f})" text-anchor="middle" font-family="Arial" font-size="12">{ylabel}</text>'
    )

    legend_x = left + plot_w + 24
    legend_y = top + 14
    for legend_idx, policy in enumerate(policies):
        policy_df = data[data["policy"] == policy].sort_values("retention_ratio")
        points = []
        for row in policy_df.itertuples(index=False):
            val = getattr(row, metric_col)
            if pd.isna(val):
                continue
            points.append((x_pos[float(row.retention_ratio)], y_pos(float(val))))
        color = _policy_color(policy)
        if len(points) >= 2:
            lines.append(
                f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" '
                f'fill="none" stroke="{color}" stroke-width="2.2"/>'
            )
        for x, y in points:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.3" fill="{color}"/>')
        ly = legend_y + legend_idx * 22
        lines.append(f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x + 18}" y2="{ly}" stroke="{color}" stroke-width="2.2"/>')
        lines.append(f'<text x="{legend_x + 26}" y="{ly + 4}" font-family="Arial" font-size="12">{policy}</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _plot_delta_bars(data: pd.DataFrame, value_col: str, title: str, out_path: Path) -> None:
    rows = data.sort_values(["retention_ratio", "machine_type"]).reset_index(drop=True)
    width = 1040
    row_h = 22
    left, right, top, bottom = 220, 40, 42, 40
    height = top + bottom + max(1, len(rows)) * row_h
    plot_w = width - left - right
    values = rows[value_col].fillna(0).to_numpy(dtype=float)
    max_abs = max(0.01, float(np.max(np.abs(values))) if len(values) else 0.01)
    x0 = left + plot_w / 2
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="24" font-family="Arial" font-size="18" font-weight="700">{title}</text>',
        f'<line x1="{x0:.1f}" y1="{top - 8}" x2="{x0:.1f}" y2="{height - bottom + 6}" stroke="#444"/>',
    ]
    for i, row in rows.iterrows():
        y = top + i * row_h + 13
        value = float(row[value_col])
        x2 = x0 + value * (plot_w / 2) / max_abs
        color = "#4E79A7" if value >= 0 else "#E15759"
        label = f"{row.machine_type} {RATIO_LABELS.get(float(row.retention_ratio), row.retention_ratio)}"
        lines.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11">{label}</text>')
        lines.append(f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="8"/>')
        lines.append(f'<text x="{x2 + (5 if value >= 0 else -5):.1f}" y="{y + 4}" text-anchor="{"start" if value >= 0 else "end"}" font-family="Arial" font-size="10">{value:.3f}</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_plots(summary_by_machine: pd.DataFrame, delta_table: pd.DataFrame, ratios: list[float], out_dir: Path) -> None:
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for machine_type in sorted(summary_by_machine["machine_type"].dropna().unique()):
        safe = _sanitize_name(str(machine_type))
        machine_df = summary_by_machine[summary_by_machine["machine_type"] == machine_type]
        _plot_lines(
            machine_df,
            PLOT_POLICIES,
            ratios + [1.0],
            "pauc_0_1_mean",
            "pAUC@0.1",
            f"{machine_type} supported-hard pAUC@0.1",
            plot_dir / f"pauc_0_1_{safe}.svg",
        )
        _plot_lines(
            machine_df,
            PLOT_POLICIES,
            ratios + [1.0],
            "auc_mean",
            "AUC",
            f"{machine_type} supported-hard AUC",
            plot_dir / f"auc_{safe}.svg",
        )
        _plot_lines(
            machine_df[machine_df["policy"].isin(("supported_hard", "isolated_hard", "hard", "full"))],
            ("supported_hard", "isolated_hard", "hard", "full"),
            ratios + [1.0],
            "pauc_0_1_mean",
            "pAUC@0.1",
            f"{machine_type} supported vs isolated hard pAUC@0.1",
            plot_dir / f"supported_vs_isolated_pauc_0_1_{safe}.svg",
        )
        _plot_lines(
            machine_df[machine_df["policy"].isin(("hybrid_supported_hard", "medoid", "hybrid", "full"))],
            ("hybrid_supported_hard", "medoid", "hybrid", "full"),
            ratios + [1.0],
            "pauc_0_1_mean",
            "pAUC@0.1",
            f"{machine_type} hybrid supported-hard pAUC@0.1",
            plot_dir / f"hybrid_supported_vs_baselines_pauc_0_1_{safe}.svg",
        )

    _plot_delta_bars(
        delta_table,
        "supported_minus_isolated",
        "supported_hard minus isolated_hard pAUC@0.1",
        plot_dir / "supported_minus_isolated_pauc.svg",
    )
    _plot_delta_bars(
        delta_table,
        "hybrid_supported_minus_medoid",
        "hybrid_supported_hard minus medoid pAUC@0.1",
        plot_dir / "hybrid_supported_minus_medoid_pauc.svg",
    )
    _plot_delta_bars(
        delta_table,
        "hybrid_supported_minus_original_hybrid",
        "hybrid_supported_hard minus original hybrid pAUC@0.1",
        plot_dir / "hybrid_supported_minus_hybrid_pauc.svg",
    )


def run(config: dict) -> pd.DataFrame:
    _validate_features(config)
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ratios = [float(x) for x in config.get("retention_ratios", [0.05, 0.10, 0.25])]
    random_seeds = [int(x) for x in config.get("random_seeds", [0, 1, 2, 3, 4])]
    k_difficulty = int(config.get("k_difficulty", 5))
    k_support = int(config.get("k_support", 20))
    hard_pool_fraction = float(config.get("hard_pool_fraction", 0.20))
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

    groups = []
    skipped = []
    for machine_type, machine_id in machine_groups(index):
        train_count = len(index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "train") & (index["label"] == "normal")])
        test_count = len(index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "test") & (index["label"].isin(["normal", "anomaly"]))])
        if train_count and test_count:
            groups.append((machine_type, machine_id))
        else:
            skipped.append((machine_type, machine_id, train_count, test_count))
    if config.get("smoke_test", False):
        groups = groups[:1]
    if not groups:
        raise RuntimeError("No DCASE2020 machine-ID groups have both train normals and labelled test clips.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_beats_model(config.get("pretrained_model_dir", "../pretrained/beats"), device)
    rows: list[dict] = []
    sanity_rows: list[dict] = []
    selection_rows: list[dict] = []
    candidate_rows: list[dict] = []

    print("\nDCASE2020 supported-hard vs isolated-hard normal selection")
    print(f"device: {device}")
    print(f"groups: {len(groups)}")
    for machine_type, machine_id in groups:
        print(f"\n{machine_type}/{machine_id}")
        train_df = index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "train") & (index["label"] == "normal")].reset_index(drop=True)
        test_df = index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "test") & (index["label"].isin(["normal", "anomaly"]))].reset_index(drop=True)
        X_train, _ = _extract_or_load(model, device, train_df, "train", machine_type, machine_id, batch_size)
        X_test, _ = _extract_or_load(model, device, test_df, "test", machine_type, machine_id, batch_size)
        y_test = _label_to_int(test_df["label"])
        n_train = len(X_train)

        difficulty = _leave_one_out_difficulty(X_train, k_difficulty, device, difficulty_batch_size)
        support_distance = _leave_one_out_difficulty(X_train, k_support, device, difficulty_batch_size)
        hard_order = np.argsort(-difficulty)
        hard_pool_size = max(1, int(np.ceil(hard_pool_fraction * n_train)))
        hard_pool = hard_order[:hard_pool_size]
        support_median = float(np.median(support_distance[hard_pool]))
        supported_candidates = hard_pool[support_distance[hard_pool] <= support_median]
        isolated_candidates = hard_pool[support_distance[hard_pool] > support_median]
        supported_order = _select_from_candidates_by_hardness(supported_candidates, difficulty, len(supported_candidates))
        isolated_order = _select_from_candidates_by_hardness(isolated_candidates, difficulty, len(isolated_candidates))
        medoid_cache: dict[int, np.ndarray] = {}
        candidate_rows.append(
            {
                "machine_type": machine_type,
                "machine_id": machine_id,
                "num_train_normals": n_train,
                "hard_pool_fraction": hard_pool_fraction,
                "hard_pool_size": len(hard_pool),
                "support_median_in_hard_pool": support_median,
                "supported_hard_candidates": len(supported_order),
                "isolated_hard_candidates": len(isolated_order),
                "difficulty_mean_hard_pool": float(np.mean(difficulty[hard_pool])),
                "support_distance_mean_supported": float(np.mean(support_distance[supported_order])) if len(supported_order) else np.nan,
                "support_distance_mean_isolated": float(np.mean(support_distance[isolated_order])) if len(isolated_order) else np.nan,
            }
        )

        for retention_ratio in ratios:
            requested_size = _target_size(retention_ratio, n_train)
            selections: list[tuple[str, int | None, np.ndarray, str | None]] = []
            for seed in random_seeds:
                selections.append(("random", seed, _select_random(n_train, requested_size, seed), None))
            if requested_size not in medoid_cache:
                medoid_cache[requested_size] = _select_medoids(X_train, requested_size, medoid_seed, medoid_max_clusters)
            medoid_order = medoid_cache[requested_size]
            selections.extend(
                [
                    ("medoid", None, medoid_order[:requested_size], None),
                    ("hard", None, hard_order[:requested_size], None),
                    (
                        "supported_hard",
                        None,
                        _select_from_candidates_by_hardness(supported_order, difficulty, requested_size),
                        None,
                    ),
                    (
                        "isolated_hard",
                        None,
                        _select_from_candidates_by_hardness(isolated_order, difficulty, requested_size),
                        None,
                    ),
                    (
                        "hybrid",
                        None,
                        _select_hybrid(medoid_order, hard_order, n_train, requested_size, hybrid_hard_fraction),
                        None,
                    ),
                    (
                        "hybrid_supported_hard",
                        None,
                        _select_supported_hybrid(
                            medoid_order,
                            supported_order,
                            n_train,
                            requested_size,
                            hybrid_hard_fraction,
                        ),
                        "medoid_fill_if_supported_exhausted",
                    ),
                    (
                        "hybrid_isolated_hard",
                        None,
                        _select_supported_hybrid(
                            medoid_order,
                            isolated_order,
                            n_train,
                            requested_size,
                            hybrid_hard_fraction,
                        ),
                        "medoid_fill_if_isolated_exhausted",
                    ),
                ]
            )

            for policy, seed, selected, fallback_policy in selections:
                selected = np.asarray(selected, dtype=int)
                if len(selected) == 0:
                    continue
                unique_count = len(np.unique(selected))
                num_duplicates = len(selected) - unique_count
                if num_duplicates:
                    raise RuntimeError(f"Duplicate selection for {machine_type}/{machine_id} {policy} {retention_ratio}")
                underfilled = len(selected) < requested_size
                candidate_count = np.nan
                if policy in {"supported_hard", "hybrid_supported_hard"}:
                    candidate_count = len(supported_order)
                elif policy in {"isolated_hard", "hybrid_isolated_hard"}:
                    candidate_count = len(isolated_order)
                selection_rows.append(
                    {
                        "machine_type": machine_type,
                        "machine_id": machine_id,
                        "policy": policy,
                        "retention_ratio": retention_ratio,
                        "seed": seed,
                        "memory_size_requested": requested_size,
                        "memory_size_actual": len(selected),
                        "candidate_count": candidate_count,
                        "underfilled": underfilled,
                        "num_duplicates": num_duplicates,
                        "fallback_policy": fallback_policy,
                        "fallback_used": bool(
                            policy == "hybrid_supported_hard"
                            and int(round(requested_size * hybrid_hard_fraction)) > len(supported_order)
                        )
                        or bool(
                            policy == "hybrid_isolated_hard"
                            and int(round(requested_size * hybrid_hard_fraction)) > len(isolated_order)
                        ),
                    }
                )
                scores = _distance_scores(X_train[selected], X_test, device, score_batch_size)
                rows.append(
                    _metric_row(
                        machine_type,
                        machine_id,
                        policy,
                        retention_ratio,
                        requested_size,
                        selected,
                        seed,
                        y_test,
                        scores,
                        difficulty,
                        support_distance,
                        underfilled,
                        num_duplicates,
                    )
                )

        full_scores = _distance_scores(X_train, X_test, device, score_batch_size)
        full_selected = np.arange(n_train, dtype=int)
        full_row = _metric_row(
            machine_type,
            machine_id,
            "full",
            1.0,
            n_train,
            full_selected,
            None,
            y_test,
            full_scores,
            difficulty,
            support_distance,
            False,
            0,
        )
        rows.append(full_row)
        sanity_rows.append(
            {
                "machine_type": machine_type,
                "machine_id": machine_id,
                "mean_normal_score": full_row["score_normal_mean"],
                "mean_anomaly_score": full_row["score_anomaly_mean"],
                "score_separation": full_row["score_separation"],
                "auc": full_row["auc"],
                "pauc_0_1": full_row["pauc_0_1"],
                "score_direction_ok": full_row["score_separation"] > 0,
            }
        )
        print(
            "full: "
            f"normal_mean={full_row['score_normal_mean']:.4f}, "
            f"anomaly_mean={full_row['score_anomaly_mean']:.4f}, "
            f"auc={full_row['auc']:.4f}, pauc_0_1={full_row['pauc_0_1']:.4f}"
        )

    metrics = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    summary_by_id, summary_by_machine = _summary_tables(metrics)
    delta_table = _supported_delta_table(summary_by_machine)
    score_sanity = pd.DataFrame(sanity_rows)
    selection_audit = pd.DataFrame(selection_rows)
    candidate_inventory = pd.DataFrame(candidate_rows)

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    metrics.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    summary_by_id.to_csv(out_dir / "summary_by_id.csv", index=False)
    summary_by_machine.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    delta_table.to_csv(out_dir / "supported_vs_isolated_delta.csv", index=False)
    score_sanity.to_csv(out_dir / "score_direction_sanity.csv", index=False)
    selection_audit.to_csv(out_dir / "selection_audit.csv", index=False)
    candidate_inventory.to_csv(out_dir / "candidate_inventory.csv", index=False)
    index.to_csv(out_dir / "file_index.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    _write_plots(summary_by_machine, delta_table, ratios, out_dir)

    lines = [
        "# DCASE2020 Supported-Hard vs Isolated-Hard",
        "",
        f"- Groups evaluated: {len(groups)}",
        f"- Groups skipped: {len(skipped)}",
        f"- Retention ratios: {ratios}",
        f"- Random seeds: {random_seeds}",
        f"- Difficulty k: {k_difficulty}",
        f"- Support k: {k_support}",
        f"- Hard pool fraction: {hard_pool_fraction}",
        f"- Hybrid hard fraction: {hybrid_hard_fraction}",
        "",
        "## Full-Memory Score Direction",
        "",
        "```",
        score_sanity.to_string(index=False),
        "```",
        "",
        "## Supported vs Isolated Delta",
        "",
        "```",
        delta_table.to_string(index=False),
        "```",
    ]
    if skipped:
        lines.extend(["", "## Skipped Groups", ""])
        for machine_type, machine_id, train_n, test_n in skipped:
            lines.append(f"- `{machine_type}/{machine_id}`: train_normals={train_n}, labelled_test={test_n}")
    (out_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nOutputs: {out_dir}")
    print(delta_table.to_string(index=False))
    return metrics
