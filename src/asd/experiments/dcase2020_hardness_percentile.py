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
    _ranking_row,
    _sanitize_name,
    _select_hybrid,
    _select_medoids,
    _select_random,
    _target_size,
    _validate_features,
)


BANDS = (
    ("band_00_10", 0.0, 10.0),
    ("band_10_30", 10.0, 30.0),
    ("band_30_70", 30.0, 70.0),
    ("band_70_90", 70.0, 90.0),
    ("band_90_100", 90.0, 100.0),
)
BASELINE_POLICIES = ("random", "medoid", "hybrid", "hard", "full")
PLOT_POLICIES = tuple([b[0] for b in BANDS] + list(BASELINE_POLICIES))
METRIC_COLUMNS = [
    "machine_type",
    "machine_id",
    "policy",
    "retention_ratio",
    "memory_size_requested",
    "memory_size_actual",
    "difficulty_band_low",
    "difficulty_band_high",
    "seed",
    "auc",
    "pauc_0_1",
    "fpr_at_80_tpr",
    "fpr_at_90_tpr",
    "tpr_at_1_fpr",
    "tpr_at_5_fpr",
    "tpr_at_10_fpr",
    "score_normal_mean",
    "score_anomaly_mean",
    "score_separation",
]


def _band_members(sorted_idx: np.ndarray, low: float, high: float) -> np.ndarray:
    n = len(sorted_idx)
    start = int(np.floor((low / 100.0) * n))
    end = int(np.ceil((high / 100.0) * n))
    start = max(0, min(start, n))
    end = max(start, min(end, n))
    return sorted_idx[start:end]


def _even_band_selection(members: np.ndarray, target_size: int) -> np.ndarray:
    members = np.asarray(members, dtype=int)
    if len(members) <= target_size:
        return members.copy()
    positions = np.linspace(0, len(members) - 1, target_size)
    return members[np.rint(positions).astype(int)]


def _metric_row(
    machine_type: str,
    machine_id: str,
    policy: str,
    retention_ratio: float,
    requested_size: int,
    selected: np.ndarray,
    band_low: float | None,
    band_high: float | None,
    seed: int | None,
    y_test: np.ndarray,
    scores: np.ndarray,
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
        "difficulty_band_low": band_low,
        "difficulty_band_high": band_high,
        "seed": seed,
        "auc": base["auc"],
        "pauc_0_1": base["pauc_0_1"],
        "fpr_at_80_tpr": base["fpr_at_80_tpr"],
        "fpr_at_90_tpr": base["fpr_at_90_tpr"],
        "tpr_at_1_fpr": base["tpr_at_1_fpr"],
        "tpr_at_5_fpr": base["tpr_at_5_fpr"],
        "tpr_at_10_fpr": base["tpr_at_10_fpr"],
        "score_normal_mean": base["score_normal_mean"],
        "score_anomaly_mean": base["score_anomaly_mean"],
        "score_separation": base["score_separation"],
    }


def _summary_tables(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_id = (
        metrics.groupby(["machine_type", "machine_id", "policy", "retention_ratio"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            pauc_0_1_mean=("pauc_0_1", "mean"),
            pauc_0_1_std=("pauc_0_1", "std"),
            memory_size_requested_mean=("memory_size_requested", "mean"),
            memory_size_actual_mean=("memory_size_actual", "mean"),
            runs=("auc", "count"),
        )
        .sort_values(["machine_type", "machine_id", "policy", "retention_ratio"])
    )
    by_machine = (
        metrics.groupby(["machine_type", "policy", "retention_ratio"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            pauc_0_1_mean=("pauc_0_1", "mean"),
            pauc_0_1_std=("pauc_0_1", "std"),
            memory_size_actual_mean=("memory_size_actual", "mean"),
        )
        .sort_values(["machine_type", "policy", "retention_ratio"])
    )
    return by_id, by_machine


def _policy_color(policy: str) -> str:
    colors = {
        "band_00_10": "#59A14F",
        "band_10_30": "#8CD17D",
        "band_30_70": "#4E79A7",
        "band_70_90": "#F28E2B",
        "band_90_100": "#E15759",
        "random": "#76B7B2",
        "medoid": "#B07AA1",
        "hybrid": "#EDC948",
        "hard": "#9C755F",
        "full": "#111111",
    }
    return colors.get(policy, "#333333")


def _plot_lines(
    data: pd.DataFrame,
    policies: tuple[str, ...],
    ratios: list[float],
    metric_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    width, height = 820, 480
    left, right, top, bottom = 70, 230, 42, 62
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


def _plot_delta_bars(
    data: pd.DataFrame,
    value_col: str,
    title: str,
    out_path: Path,
) -> None:
    sort_cols = [c for c in ("retention_ratio", "machine_type", "policy") if c in data.columns]
    rows = data.sort_values(sort_cols).reset_index(drop=True)
    width = 1120
    row_h = 20
    left, right, top, bottom = 250, 40, 42, 40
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
        x1 = x0
        x2 = x0 + value * (plot_w / 2) / max_abs
        color = "#4E79A7" if value >= 0 else "#E15759"
        policy = getattr(row, "policy", "70-90 minus 90-100")
        label = f"{row.machine_type} {policy} {RATIO_LABELS.get(float(row.retention_ratio), row.retention_ratio)}"
        lines.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="11">{label}</text>')
        lines.append(f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="8"/>')
        lines.append(f'<text x="{x2 + (5 if value >= 0 else -5):.1f}" y="{y + 4}" text-anchor="{"start" if value >= 0 else "end"}" font-family="Arial" font-size="10">{value:.3f}</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_plots(summary_by_machine: pd.DataFrame, ratios: list[float], out_dir: Path) -> None:
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    band_policies = tuple(b[0] for b in BANDS)
    for machine_type in sorted(summary_by_machine["machine_type"].dropna().unique()):
        safe = _sanitize_name(str(machine_type))
        machine_df = summary_by_machine[summary_by_machine["machine_type"] == machine_type]
        _plot_lines(
            machine_df[machine_df["policy"].isin(band_policies)],
            band_policies,
            ratios,
            "pauc_0_1_mean",
            "pAUC@0.1",
            f"{machine_type} hardness bands pAUC@0.1",
            plot_dir / f"bands_pauc_0_1_{safe}.svg",
        )
        _plot_lines(
            machine_df[machine_df["policy"].isin(band_policies)],
            band_policies,
            ratios,
            "auc_mean",
            "AUC",
            f"{machine_type} hardness bands AUC",
            plot_dir / f"bands_auc_{safe}.svg",
        )
        _plot_lines(
            machine_df[machine_df["policy"].isin(("band_70_90", "band_90_100", "hard", "full"))],
            ("band_70_90", "band_90_100", "hard", "full"),
            ratios + [1.0],
            "pauc_0_1_mean",
            "pAUC@0.1",
            f"{machine_type} moderate vs extreme hard pAUC@0.1",
            plot_dir / f"moderate_vs_extreme_pauc_0_1_{safe}.svg",
        )


def _comparison_tables(summary_by_machine: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    full = summary_by_machine[summary_by_machine["policy"] == "full"][
        ["machine_type", "pauc_0_1_mean"]
    ].rename(columns={"pauc_0_1_mean": "full_pauc_0_1"})
    band_delta = summary_by_machine[summary_by_machine["policy"].str.startswith("band_")].merge(full, on="machine_type")
    band_delta["pauc_0_1_delta_vs_full"] = band_delta["pauc_0_1_mean"] - band_delta["full_pauc_0_1"]
    moderate = summary_by_machine[summary_by_machine["policy"] == "band_70_90"][
        ["machine_type", "retention_ratio", "pauc_0_1_mean"]
    ].rename(columns={"pauc_0_1_mean": "band_70_90_pauc_0_1"})
    extreme = summary_by_machine[summary_by_machine["policy"] == "band_90_100"][
        ["machine_type", "retention_ratio", "pauc_0_1_mean"]
    ].rename(columns={"pauc_0_1_mean": "band_90_100_pauc_0_1"})
    mod_minus_ext = moderate.merge(extreme, on=["machine_type", "retention_ratio"])
    mod_minus_ext["band_70_90_minus_band_90_100_pauc_0_1"] = (
        mod_minus_ext["band_70_90_pauc_0_1"] - mod_minus_ext["band_90_100_pauc_0_1"]
    )
    return band_delta, mod_minus_ext


def run(config: dict) -> pd.DataFrame:
    _validate_features(config)
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ratios = [float(x) for x in config.get("retention_ratios", [0.01, 0.05, 0.10, 0.25])]
    random_seeds = [int(x) for x in config.get("random_seeds", [0, 1, 2, 3, 4])]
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
    band_inventory_rows: list[dict] = []

    print("\nDCASE2020 hardness percentile sweep")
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
        sorted_idx = np.argsort(difficulty)
        hard_order = np.argsort(-difficulty)
        medoid_cache: dict[int, np.ndarray] = {}
        band_members = {name: _band_members(sorted_idx, low, high) for name, low, high in BANDS}
        for name, low, high in BANDS:
            members = band_members[name]
            band_inventory_rows.append(
                {
                    "machine_type": machine_type,
                    "machine_id": machine_id,
                    "policy": name,
                    "difficulty_band_low": low,
                    "difficulty_band_high": high,
                    "band_candidate_count": len(members),
                    "num_train_normals": n_train,
                    "difficulty_min": float(difficulty[members].min()) if len(members) else np.nan,
                    "difficulty_max": float(difficulty[members].max()) if len(members) else np.nan,
                }
            )

        for retention_ratio in ratios:
            requested_size = _target_size(retention_ratio, n_train)
            selections: list[tuple[str, int | None, np.ndarray, float | None, float | None]] = []
            for seed in random_seeds:
                selections.append(("random", seed, _select_random(n_train, requested_size, seed), None, None))
            selections.append(("hard", None, hard_order[:requested_size], 90.0, 100.0))
            if requested_size not in medoid_cache:
                medoid_cache[requested_size] = _select_medoids(X_train, requested_size, medoid_seed, medoid_max_clusters)
            medoid_order = medoid_cache[requested_size]
            selections.append(("medoid", None, medoid_order[:requested_size], None, None))
            selections.append(
                (
                    "hybrid",
                    None,
                    _select_hybrid(medoid_order, hard_order, n_train, requested_size, hybrid_hard_fraction),
                    None,
                    None,
                )
            )
            for name, low, high in BANDS:
                selected = _even_band_selection(band_members[name], requested_size)
                selections.append((name, None, selected, low, high))

            for policy, seed, selected, low, high in selections:
                selected = np.asarray(selected, dtype=int)
                if len(selected) == 0:
                    continue
                unique_count = len(np.unique(selected))
                if unique_count != len(selected):
                    raise RuntimeError(f"Duplicate selection for {machine_type}/{machine_id} {policy} {retention_ratio}")
                selection_rows.append(
                    {
                        "machine_type": machine_type,
                        "machine_id": machine_id,
                        "policy": policy,
                        "retention_ratio": retention_ratio,
                        "seed": seed,
                        "memory_size_requested": requested_size,
                        "memory_size_actual": len(selected),
                        "difficulty_band_low": low,
                        "difficulty_band_high": high,
                        "has_duplicates": False,
                        "underfilled": len(selected) < requested_size,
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
                        low,
                        high,
                        seed,
                        y_test,
                        scores,
                    )
                )

        full_scores = _distance_scores(X_train, X_test, device, score_batch_size)
        full_row = _metric_row(
            machine_type,
            machine_id,
            "full",
            1.0,
            n_train,
            np.arange(n_train, dtype=int),
            None,
            None,
            None,
            y_test,
            full_scores,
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
    band_delta, moderate_minus_extreme = _comparison_tables(summary_by_machine)
    score_sanity = pd.DataFrame(sanity_rows)
    selection_audit = pd.DataFrame(selection_rows)
    band_inventory = pd.DataFrame(band_inventory_rows)

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    metrics.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    summary_by_id.to_csv(out_dir / "summary_by_id.csv", index=False)
    summary_by_machine.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    band_delta.to_csv(out_dir / "band_delta_vs_full.csv", index=False)
    moderate_minus_extreme.to_csv(out_dir / "band_70_90_minus_90_100.csv", index=False)
    score_sanity.to_csv(out_dir / "score_direction_sanity.csv", index=False)
    selection_audit.to_csv(out_dir / "selection_audit.csv", index=False)
    band_inventory.to_csv(out_dir / "band_inventory.csv", index=False)
    index.to_csv(out_dir / "file_index.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    _write_plots(summary_by_machine, ratios, out_dir)
    plot_dir = out_dir / "plots"
    _plot_delta_bars(
        band_delta[band_delta["retention_ratio"].isin(ratios)],
        "pauc_0_1_delta_vs_full",
        "Band pAUC@0.1 delta vs full",
        plot_dir / "band_pauc_delta_vs_full.svg",
    )
    _plot_delta_bars(
        moderate_minus_extreme,
        "band_70_90_minus_band_90_100_pauc_0_1",
        "band_70_90 minus band_90_100 pAUC@0.1",
        plot_dir / "band_70_90_minus_90_100_pauc.svg",
    )

    lines = [
        "# DCASE2020 Hardness Percentile Sweep",
        "",
        f"- Groups evaluated: {len(groups)}",
        f"- Groups skipped: {len(skipped)}",
        f"- Retention ratios: {ratios}",
        f"- Random seeds: {random_seeds}",
        f"- Difficulty k: {k_difficulty}",
        "",
        "## Full-Memory Score Direction",
        "",
        "```",
        score_sanity.to_string(index=False),
        "```",
        "",
        "## band_70_90 minus band_90_100 pAUC@0.1",
        "",
        "```",
        moderate_minus_extreme.to_string(index=False),
        "```",
    ]
    if skipped:
        lines.extend(["", "## Skipped Groups", ""])
        for machine_type, machine_id, train_n, test_n in skipped:
            lines.append(f"- `{machine_type}/{machine_id}`: train_normals={train_n}, labelled_test={test_n}")
    (out_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nOutputs: {out_dir}")
    print(moderate_minus_extreme.to_string(index=False))
    return metrics
