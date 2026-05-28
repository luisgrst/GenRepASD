from __future__ import annotations

from pathlib import Path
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
    _target_size,
    _validate_features,
)


BANK_SETUPS = ("id_specific", "machine_type_pooled", "leave_one_id_out")
POLICIES = ("full", "medoid", "hybrid", "hard")
METRIC_COLUMNS = [
    "machine_type",
    "machine_id",
    "bank_setup",
    "policy",
    "retention_ratio",
    "memory_size_requested",
    "memory_size_actual",
    "auc",
    "pauc_0_1",
    "fpr_at_80_tpr",
    "fpr_at_90_tpr",
    "tpr_at_1_fpr",
    "tpr_at_5_fpr",
    "tpr_at_10_fpr",
]


def _metric_row(
    machine_type: str,
    machine_id: str,
    bank_setup: str,
    policy: str,
    retention_ratio: float,
    requested_size: int,
    selected: np.ndarray,
    y_test: np.ndarray,
    scores: np.ndarray,
) -> dict:
    base = _ranking_row(
        machine_type,
        machine_id,
        policy,
        retention_ratio,
        len(selected),
        None,
        y_test,
        scores,
    )
    return {
        "machine_type": machine_type,
        "machine_id": machine_id,
        "bank_setup": bank_setup,
        "policy": policy,
        "retention_ratio": float(retention_ratio),
        "memory_size_requested": int(requested_size),
        "memory_size_actual": int(len(selected)),
        "auc": base["auc"],
        "pauc_0_1": base["pauc_0_1"],
        "fpr_at_80_tpr": base["fpr_at_80_tpr"],
        "fpr_at_90_tpr": base["fpr_at_90_tpr"],
        "tpr_at_1_fpr": base["tpr_at_1_fpr"],
        "tpr_at_5_fpr": base["tpr_at_5_fpr"],
        "tpr_at_10_fpr": base["tpr_at_10_fpr"],
    }


def _pool_for_setup(
    machine_type: str,
    machine_id: str,
    bank_setup: str,
    train_cache: dict[tuple[str, str], tuple[pd.DataFrame, np.ndarray]],
) -> tuple[pd.DataFrame, np.ndarray]:
    parts_df = []
    parts_x = []
    for (mt, mid), (df, X) in train_cache.items():
        if mt != machine_type:
            continue
        if bank_setup == "id_specific" and mid != machine_id:
            continue
        if bank_setup == "leave_one_id_out" and mid == machine_id:
            continue
        parts_df.append(df)
        parts_x.append(X)
    if not parts_x:
        return pd.DataFrame(), np.empty((0, 0), dtype=np.float32)
    pool_df = pd.concat(parts_df, ignore_index=True)
    pool_X = np.concatenate(parts_x, axis=0).astype(np.float32, copy=False)
    return pool_df, pool_X


def _selection_plan(
    X_pool: np.ndarray,
    ratios: list[float],
    k_difficulty: int,
    device: torch.device,
    difficulty_batch_size: int,
    medoid_seed: int,
    medoid_max_clusters: int,
    hybrid_hard_fraction: float,
) -> dict[tuple[str, float], np.ndarray]:
    n_pool = len(X_pool)
    difficulty = _leave_one_out_difficulty(X_pool, k_difficulty, device, difficulty_batch_size)
    hard_order = np.argsort(-difficulty)
    selections: dict[tuple[str, float], np.ndarray] = {("full", 1.0): np.arange(n_pool, dtype=int)}
    medoid_cache: dict[int, np.ndarray] = {}
    for ratio in ratios:
        target = _target_size(ratio, n_pool)
        if target not in medoid_cache:
            medoid_cache[target] = _select_medoids(X_pool, target, medoid_seed, medoid_max_clusters)
        medoid_order = medoid_cache[target]
        selections[("medoid", ratio)] = medoid_order[:target]
        selections[("hard", ratio)] = hard_order[:target]
        selections[("hybrid", ratio)] = _select_hybrid(
            medoid_order,
            hard_order,
            n_pool,
            target,
            hybrid_hard_fraction,
        )
    return selections


def _summary_tables(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    full_id = metrics[(metrics["bank_setup"] == "id_specific") & (metrics["policy"] == "full")][
        ["machine_type", "machine_id", "pauc_0_1"]
    ].rename(columns={"pauc_0_1": "id_specific_full_pauc"})
    full_setup = metrics[metrics["policy"] == "full"][
        ["machine_type", "machine_id", "bank_setup", "pauc_0_1"]
    ].rename(columns={"pauc_0_1": "same_setup_full_pauc"})
    id_same_policy = metrics[metrics["bank_setup"] == "id_specific"][
        ["machine_type", "machine_id", "policy", "retention_ratio", "pauc_0_1"]
    ].rename(columns={"pauc_0_1": "id_specific_same_policy_pauc"})

    per_id = (
        metrics.groupby(["machine_type", "machine_id", "bank_setup", "policy", "retention_ratio"], as_index=False)
        .agg(auc=("auc", "mean"), pauc_0_1=("pauc_0_1", "mean"))
        .merge(full_id, on=["machine_type", "machine_id"], how="left")
        .merge(full_setup, on=["machine_type", "machine_id", "bank_setup"], how="left")
        .merge(id_same_policy, on=["machine_type", "machine_id", "policy", "retention_ratio"], how="left")
    )
    per_id["relative_to_id_specific_full_pauc"] = per_id["pauc_0_1"] - per_id["id_specific_full_pauc"]
    per_id["relative_to_same_setup_full_pauc"] = per_id["pauc_0_1"] - per_id["same_setup_full_pauc"]
    per_id["delta_vs_id_specific_same_policy"] = per_id["pauc_0_1"] - per_id["id_specific_same_policy_pauc"]
    per_id = per_id.sort_values(["machine_type", "machine_id", "bank_setup", "policy", "retention_ratio"])

    machine = (
        metrics.groupby(["machine_type", "bank_setup", "policy", "retention_ratio"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            pauc_0_1_mean=("pauc_0_1", "mean"),
            pauc_0_1_std=("pauc_0_1", "std"),
        )
        .sort_values(["machine_type", "bank_setup", "policy", "retention_ratio"])
    )
    full_id_machine = machine[(machine["bank_setup"] == "id_specific") & (machine["policy"] == "full")][
        ["machine_type", "pauc_0_1_mean"]
    ].rename(columns={"pauc_0_1_mean": "id_specific_full_pauc"})
    full_setup_machine = machine[machine["policy"] == "full"][
        ["machine_type", "bank_setup", "pauc_0_1_mean"]
    ].rename(columns={"pauc_0_1_mean": "same_setup_full_pauc"})
    id_policy_machine = machine[machine["bank_setup"] == "id_specific"][
        ["machine_type", "policy", "retention_ratio", "pauc_0_1_mean"]
    ].rename(columns={"pauc_0_1_mean": "id_specific_same_policy_pauc"})
    machine = (
        machine.merge(full_id_machine, on="machine_type", how="left")
        .merge(full_setup_machine, on=["machine_type", "bank_setup"], how="left")
        .merge(id_policy_machine, on=["machine_type", "policy", "retention_ratio"], how="left")
    )
    machine["relative_to_id_specific_full_pauc"] = machine["pauc_0_1_mean"] - machine["id_specific_full_pauc"]
    machine["relative_to_same_setup_full_pauc"] = machine["pauc_0_1_mean"] - machine["same_setup_full_pauc"]
    machine["delta_vs_id_specific_same_policy"] = machine["pauc_0_1_mean"] - machine["id_specific_same_policy_pauc"]
    return per_id, machine


def _mismatch_penalty_table(summary_by_machine: pd.DataFrame) -> pd.DataFrame:
    wide = summary_by_machine.pivot_table(
        index=["machine_type", "policy", "retention_ratio"],
        columns="bank_setup",
        values="pauc_0_1_mean",
        aggfunc="mean",
    ).reset_index()
    for setup in BANK_SETUPS:
        if setup not in wide.columns:
            wide[setup] = np.nan
    out = wide.rename(
        columns={
            "id_specific": "id_specific_pauc",
            "machine_type_pooled": "pooled_pauc",
            "leave_one_id_out": "leave_one_id_out_pauc",
        }
    )
    out["pooled_minus_id_specific"] = out["pooled_pauc"] - out["id_specific_pauc"]
    out["leave_one_out_minus_id_specific"] = out["leave_one_id_out_pauc"] - out["id_specific_pauc"]
    cols = [
        "machine_type",
        "policy",
        "retention_ratio",
        "id_specific_pauc",
        "pooled_pauc",
        "leave_one_id_out_pauc",
        "pooled_minus_id_specific",
        "leave_one_out_minus_id_specific",
    ]
    return out[cols].sort_values(["machine_type", "policy", "retention_ratio"])


def _plot_lines(
    data: pd.DataFrame,
    setups: tuple[str, ...],
    ratios: list[float],
    metric_col: str,
    title: str,
    out_path: Path,
) -> None:
    colors = {
        "id_specific": "#4E79A7",
        "machine_type_pooled": "#59A14F",
        "leave_one_id_out": "#E15759",
    }
    width, height = 780, 460
    left, right, top, bottom = 70, 210, 42, 62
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
        lines.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{tick:.2f}</text>')
    for ratio in ratios:
        x = x_pos[ratio]
        lines.append(f'<line x1="{x:.1f}" y1="{top + plot_h}" x2="{x:.1f}" y2="{top + plot_h + 5}" stroke="#222"/>')
        lines.append(f'<text x="{x:.1f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="Arial" font-size="11">{RATIO_LABELS.get(float(ratio), ratio)}</text>')
    lines.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family="Arial" font-size="12">retention_ratio</text>')
    lines.append(f'<text x="18" y="{top + plot_h / 2:.1f}" transform="rotate(-90 18 {top + plot_h / 2:.1f})" text-anchor="middle" font-family="Arial" font-size="12">pAUC@0.1</text>')

    legend_x = left + plot_w + 24
    legend_y = top + 14
    for legend_idx, setup in enumerate(setups):
        setup_df = data[data["bank_setup"] == setup].sort_values("retention_ratio")
        points = []
        for row in setup_df.itertuples(index=False):
            val = getattr(row, metric_col)
            if pd.isna(val):
                continue
            points.append((x_pos[float(row.retention_ratio)], y_pos(float(val))))
        color = colors[setup]
        if len(points) >= 2:
            lines.append(
                f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" '
                f'fill="none" stroke="{color}" stroke-width="2.2"/>'
            )
        for x, y in points:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.3" fill="{color}"/>')
        ly = legend_y + legend_idx * 22
        lines.append(f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x + 18}" y2="{ly}" stroke="{color}" stroke-width="2.2"/>')
        lines.append(f'<text x="{legend_x + 26}" y="{ly + 4}" font-family="Arial" font-size="12">{setup}</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _plot_delta_bars(data: pd.DataFrame, value_col: str, title: str, out_path: Path) -> None:
    rows = data.sort_values(["retention_ratio", "machine_type", "policy"]).reset_index(drop=True)
    width = 1120
    row_h = 20
    left, right, top, bottom = 260, 40, 42, 40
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
        label = f"{row.machine_type} {row.policy} {RATIO_LABELS.get(float(row.retention_ratio), row.retention_ratio)}"
        lines.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end" font-family="Arial" font-size="10">{label}</text>')
        lines.append(f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="8"/>')
        lines.append(f'<text x="{x2 + (5 if value >= 0 else -5):.1f}" y="{y + 4}" text-anchor="{"start" if value >= 0 else "end"}" font-family="Arial" font-size="10">{value:.3f}</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_plots(summary_by_machine: pd.DataFrame, mismatch: pd.DataFrame, ratios: list[float], out_dir: Path) -> None:
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for machine_type in sorted(summary_by_machine["machine_type"].dropna().unique()):
        safe = _sanitize_name(str(machine_type))
        machine_df = summary_by_machine[summary_by_machine["machine_type"] == machine_type]
        for policy in POLICIES:
            policy_df = machine_df[machine_df["policy"] == policy]
            if policy_df.empty:
                continue
            policy_ratios = sorted(float(x) for x in policy_df["retention_ratio"].dropna().unique())
            _plot_lines(
                policy_df,
                BANK_SETUPS,
                policy_ratios,
                "pauc_0_1_mean",
                f"{machine_type} {policy} pAUC@0.1 by bank setup",
                plot_dir / f"pauc_0_1_{safe}_{policy}.svg",
            )

    at_25 = summary_by_machine[summary_by_machine["retention_ratio"] == 0.25]
    for policy in ("medoid", "hybrid", "hard"):
        policy_df = at_25[at_25["policy"] == policy]
        _plot_lines(
            policy_df,
            BANK_SETUPS,
            [0.25],
            "pauc_0_1_mean",
            f"{policy} pAUC@0.1 at 25% retention",
            plot_dir / f"pauc_0_1_25pct_{policy}_bank_setup.svg",
        )

    _plot_delta_bars(
        mismatch[mismatch["retention_ratio"].isin(ratios)],
        "pooled_minus_id_specific",
        "Pooled minus ID-specific pAUC@0.1",
        plot_dir / "pooled_minus_id_specific_pauc.svg",
    )
    _plot_delta_bars(
        mismatch[mismatch["retention_ratio"].isin(ratios)],
        "leave_one_out_minus_id_specific",
        "Leave-one-ID-out minus ID-specific pAUC@0.1",
        plot_dir / "leave_one_out_minus_id_specific_pauc.svg",
    )


def run(config: dict) -> pd.DataFrame:
    _validate_features(config)
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ratios = [float(x) for x in config.get("retention_ratios", [0.10, 0.25, 1.0])]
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
    test_cache: dict[tuple[str, str], tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    train_groups = []
    for machine_type, machine_id in machine_groups(index):
        train_df = index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "train") & (index["label"] == "normal")].reset_index(drop=True)
        if len(train_df):
            train_groups.append((machine_type, machine_id))
    for machine_type, machine_id in sorted(train_groups):
        train_df = index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "train") & (index["label"] == "normal")].reset_index(drop=True)
        X_train, _ = _extract_or_load(model, device, train_df, "train", machine_type, machine_id, batch_size)
        train_cache[(machine_type, machine_id)] = (train_df, X_train)
    for machine_type, machine_id in eval_groups:
        test_df = index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "test") & (index["label"].isin(["normal", "anomaly"]))].reset_index(drop=True)
        X_test, _ = _extract_or_load(model, device, test_df, "test", machine_type, machine_id, batch_size)
        test_cache[(machine_type, machine_id)] = (test_df, X_test, _label_to_int(test_df["label"]))

    rows: list[dict] = []
    selection_rows: list[dict] = []
    sanity_rows: list[dict] = []

    print("\nDCASE2020 ID-specific vs pooled memory")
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
                ratios,
                k_difficulty,
                device,
                difficulty_batch_size,
                medoid_seed,
                medoid_max_clusters,
                hybrid_hard_fraction,
            )
            pool_machine_types = sorted(pool_df["machine_type"].unique().tolist())
            pool_machine_ids = sorted(pool_df["machine_id"].unique().tolist())
            includes_test_id = machine_id in set(pool_machine_ids)
            includes_other_type = any(mt != machine_type for mt in pool_machine_types)
            for (policy, retention_ratio), selected in selections.items():
                selected = np.asarray(selected, dtype=int)
                unique_count = len(np.unique(selected))
                num_duplicates = len(selected) - unique_count
                if num_duplicates:
                    raise RuntimeError(f"Duplicate selection for {machine_type}/{machine_id} {bank_setup} {policy}")
                requested_size = len(X_pool) if policy == "full" else _target_size(retention_ratio, len(X_pool))
                scores = _distance_scores(X_pool[selected], X_test, device, score_batch_size)
                row = _metric_row(
                    machine_type,
                    machine_id,
                    bank_setup,
                    policy,
                    retention_ratio,
                    requested_size,
                    selected,
                    y_test,
                    scores,
                )
                rows.append(row)
                selection_rows.append(
                    {
                        "machine_type": machine_type,
                        "machine_id": machine_id,
                        "bank_setup": bank_setup,
                        "policy": policy,
                        "retention_ratio": retention_ratio,
                        "pool_size": len(X_pool),
                        "pool_machine_types": ";".join(pool_machine_types),
                        "pool_machine_ids": ";".join(pool_machine_ids),
                        "includes_test_machine_id": includes_test_id,
                        "includes_other_machine_type": includes_other_type,
                        "memory_size_requested": requested_size,
                        "memory_size_actual": len(selected),
                        "num_duplicates": num_duplicates,
                    }
                )
                if policy == "full":
                    sanity_rows.append(
                        {
                            "machine_type": machine_type,
                            "machine_id": machine_id,
                            "bank_setup": bank_setup,
                            "mean_normal_score": float(np.mean(scores[y_test == 0])) if np.any(y_test == 0) else np.nan,
                            "mean_anomaly_score": float(np.mean(scores[y_test == 1])) if np.any(y_test == 1) else np.nan,
                            "score_separation": float(np.mean(scores[y_test == 1]) - np.mean(scores[y_test == 0])) if len(np.unique(y_test)) == 2 else np.nan,
                            "auc": row["auc"],
                            "pauc_0_1": row["pauc_0_1"],
                            "score_direction_ok": bool(
                                len(np.unique(y_test)) == 2
                                and float(np.mean(scores[y_test == 1]) - np.mean(scores[y_test == 0])) > 0
                            ),
                        }
                    )
                    print(
                        f"{bank_setup} full: auc={row['auc']:.4f}, "
                        f"pauc_0_1={row['pauc_0_1']:.4f}, pool={len(X_pool)}"
                    )

    metrics = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    summary_by_id, summary_by_machine = _summary_tables(metrics)
    mismatch = _mismatch_penalty_table(summary_by_machine)
    selection_audit = pd.DataFrame(selection_rows)
    score_sanity = pd.DataFrame(sanity_rows)

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    metrics.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    summary_by_id.to_csv(out_dir / "summary_by_id.csv", index=False)
    summary_by_machine.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    mismatch.to_csv(out_dir / "mismatch_penalty.csv", index=False)
    selection_audit.to_csv(out_dir / "selection_audit.csv", index=False)
    score_sanity.to_csv(out_dir / "score_direction_sanity.csv", index=False)
    index.to_csv(out_dir / "file_index.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    _write_plots(summary_by_machine, mismatch, ratios, out_dir)

    lines = [
        "# DCASE2020 ID-Specific vs Pooled Memory",
        "",
        f"- Groups evaluated: {len(eval_groups)}",
        f"- Groups skipped: {len(skipped)}",
        f"- Retention ratios: {ratios}",
        f"- Policies: {list(POLICIES)}",
        f"- Difficulty k: {k_difficulty}",
        "",
        "## Full-Memory Score Direction",
        "",
        "```",
        score_sanity.to_string(index=False),
        "```",
        "",
        "## Mismatch Penalty",
        "",
        "```",
        mismatch.to_string(index=False),
        "```",
    ]
    if skipped:
        lines.extend(["", "## Skipped Groups", ""])
        for machine_type, machine_id, train_n, test_n in skipped:
            lines.append(f"- `{machine_type}/{machine_id}`: train_normals={train_n}, labelled_test={test_n}")
    (out_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nOutputs: {out_dir}")
    print(mismatch.to_string(index=False))
    return metrics
