from __future__ import annotations

from pathlib import Path
import math
import re
import warnings

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.cluster import MiniBatchKMeans

from ..data.dcase2020 import build_file_index, machine_groups, sanity_check_index
from .dcase2020_single_domain import _machine_scope
from .dcase2020_toycar import _extract_or_load, _label_to_int, _load_beats_model


POLICIES = ("full", "random", "easy", "hard", "medoid", "hybrid")
RATIO_LABELS = {
    0.01: "1%",
    0.02: "2%",
    0.05: "5%",
    0.10: "10%",
    0.25: "25%",
    0.50: "50%",
    1.00: "100%",
}
METRIC_COLUMNS = [
    "machine_type",
    "machine_id",
    "policy",
    "retention_ratio",
    "memory_size",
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
]


def _validate_features(config: dict) -> None:
    features = config.get("features", {})
    backend = features.get("backend", "beats_ft1")
    layer = int(features.get("layer", 4))
    pooling = features.get("pooling", "temporal")
    if backend != "beats_ft1" or layer != 4 or pooling != "temporal":
        raise ValueError(
            "DCASE2020 memory retention currently supports only "
            "BEATs ft1, temporal pooling, layer 4."
        )


def _target_size(retention_ratio: float, n_train: int) -> int:
    return max(1, min(n_train, int(round(float(retention_ratio) * n_train))))


def _distance_scores(memory: np.ndarray, X: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    from .dcase2020_toycar import _knn1_scores

    return _knn1_scores(memory, X, device, batch_size=batch_size)


def _ranking_row(
    machine_type: str,
    machine_id: str,
    policy: str,
    retention_ratio: float,
    memory_size: int,
    seed: int | None,
    y_true: np.ndarray,
    scores: np.ndarray,
) -> dict:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    normal_scores = scores[y_true == 0]
    anomaly_scores = scores[y_true == 1]
    row = {
        "machine_type": machine_type,
        "machine_id": machine_id,
        "policy": policy,
        "retention_ratio": float(retention_ratio),
        "memory_size": int(memory_size),
        "seed": seed,
        "score_normal_mean": float(np.mean(normal_scores)) if len(normal_scores) else np.nan,
        "score_normal_std": float(np.std(normal_scores)) if len(normal_scores) else np.nan,
        "score_anomaly_mean": float(np.mean(anomaly_scores)) if len(anomaly_scores) else np.nan,
        "score_anomaly_std": float(np.std(anomaly_scores)) if len(anomaly_scores) else np.nan,
    }
    row["score_separation"] = row["score_anomaly_mean"] - row["score_normal_mean"]
    if len(np.unique(y_true)) < 2:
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

    from sklearn.metrics import roc_auc_score, roc_curve

    fpr, tpr, _ = roc_curve(y_true, scores)
    row.update(
        {
            "auc": float(roc_auc_score(y_true, scores)),
            "pauc_0_1": float(roc_auc_score(y_true, scores, max_fpr=0.1)),
            "fpr_at_80_tpr": float(np.interp(0.80, tpr, fpr)),
            "fpr_at_90_tpr": float(np.interp(0.90, tpr, fpr)),
            "tpr_at_1_fpr": float(np.interp(0.01, fpr, tpr)),
            "tpr_at_5_fpr": float(np.interp(0.05, fpr, tpr)),
            "tpr_at_10_fpr": float(np.interp(0.10, fpr, tpr)),
        }
    )
    return row


def _leave_one_out_difficulty(
    X: np.ndarray,
    k: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    n = len(X)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    k_eff = min(int(k), n - 1)
    data = torch.as_tensor(X, dtype=torch.float32, device=device)
    all_norm = (data**2).sum(dim=1, keepdim=True).T
    chunks = []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        xb = data[start:end]
        d2 = torch.clamp((xb**2).sum(dim=1, keepdim=True) + all_norm - 2 * xb @ data.T, min=0.0)
        d = torch.sqrt(d2)
        rows = torch.arange(end - start, device=device)
        cols = torch.arange(start, end, device=device)
        d[rows, cols] = torch.inf
        vals = torch.topk(d, k=k_eff, dim=1, largest=False).values
        chunks.append(vals.mean(dim=1).detach().cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _ordered_unique(primary: list[int] | np.ndarray, fill_orders: list[np.ndarray], n: int, target: int) -> np.ndarray:
    selected: list[int] = []
    seen: set[int] = set()
    for order in [np.asarray(primary, dtype=int), *fill_orders, np.arange(n)]:
        for idx in order:
            i = int(idx)
            if i in seen:
                continue
            seen.add(i)
            selected.append(i)
            if len(selected) == target:
                return np.asarray(selected, dtype=int)
    raise RuntimeError(f"Could not select {target} unique samples from {n} candidates.")


def _select_random(n: int, memory_size: int, seed: int) -> np.ndarray:
    if memory_size >= n:
        return np.arange(n, dtype=int)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=memory_size, replace=False)).astype(int)


def _select_medoids(
    X: np.ndarray,
    memory_size: int,
    seed: int,
    max_clusters: int,
) -> np.ndarray:
    n = len(X)
    if memory_size >= n:
        return np.arange(n, dtype=int)
    n_clusters = min(memory_size, int(max_clusters), n)
    if n_clusters <= 1:
        center = np.mean(X, axis=0, keepdims=True)
        d2 = np.sum((X - center) ** 2, axis=1)
        return _ordered_unique(np.argsort(d2), [], n, memory_size)

    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        n_init=1,
        max_iter=50,
        batch_size=min(256, n),
        reassignment_ratio=0.0,
    )
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_.astype(np.float32, copy=False)
    clusters: list[tuple[int, int, np.ndarray]] = []
    for cluster_id in range(n_clusters):
        members = np.where(labels == cluster_id)[0]
        if len(members) == 0:
            continue
        d2 = np.sum((X[members] - centers[cluster_id]) ** 2, axis=1)
        clusters.append((-len(members), cluster_id, members[np.argsort(d2)]))
    clusters.sort(key=lambda item: (item[0], item[1]))

    selected: list[int] = []
    depth = 0
    while len(selected) < memory_size:
        progressed = False
        for _, _, ordered_members in clusters:
            if depth < len(ordered_members):
                selected.append(int(ordered_members[depth]))
                progressed = True
                if len(selected) == memory_size:
                    break
        if not progressed:
            break
        depth += 1
    return _ordered_unique(selected, [], n, memory_size)


def _select_hybrid(
    medoid_order: np.ndarray,
    hard_order: np.ndarray,
    n: int,
    memory_size: int,
    hard_fraction: float,
) -> np.ndarray:
    hard_count = int(round(memory_size * hard_fraction))
    medoid_count = max(0, memory_size - hard_count)
    primary = list(medoid_order[:medoid_count]) + list(hard_order[:hard_count])
    return _ordered_unique(primary, [medoid_order, hard_order], n, memory_size)


def _difficulty_extremes(
    train_df: pd.DataFrame,
    difficulty: np.ndarray,
    machine_type: str,
    machine_id: str,
    top_n: int,
) -> list[dict]:
    rows = []
    easy = np.argsort(difficulty)[:top_n]
    hard = np.argsort(-difficulty)[:top_n]
    for label, order in (("easy_low", easy), ("hard_high", hard)):
        for rank, idx in enumerate(order, start=1):
            rows.append(
                {
                    "machine_type": machine_type,
                    "machine_id": machine_id,
                    "rank_type": label,
                    "rank": rank,
                    "train_index": int(idx),
                    "file_path": train_df.iloc[int(idx)]["file_path"],
                    "difficulty": float(difficulty[int(idx)]),
                }
            )
    return rows


def _summary_tables(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_by_id = (
        metrics.groupby(["machine_type", "machine_id", "policy", "retention_ratio"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            pauc_0_1_mean=("pauc_0_1", "mean"),
            pauc_0_1_std=("pauc_0_1", "std"),
            memory_size_mean=("memory_size", "mean"),
            runs=("auc", "count"),
        )
        .sort_values(["machine_type", "machine_id", "policy", "retention_ratio"])
    )
    summary_by_machine = (
        metrics.groupby(["machine_type", "policy", "retention_ratio"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            pauc_0_1_mean=("pauc_0_1", "mean"),
            pauc_0_1_std=("pauc_0_1", "std"),
        )
        .sort_values(["machine_type", "policy", "retention_ratio"])
    )
    return summary_by_id, summary_by_machine


def _sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _plot_svg(
    data: pd.DataFrame,
    ratios: list[float],
    metric_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    width, height = 760, 460
    left, right, top, bottom = 70, 190, 42, 62
    plot_w = width - left - right
    plot_h = height - top - bottom
    colors = {
        "full": "#111111",
        "random": "#4C78A8",
        "easy": "#59A14F",
        "hard": "#E15759",
        "medoid": "#F28E2B",
        "hybrid": "#B07AA1",
    }
    values = data[metric_col].dropna().to_numpy(dtype=float)
    if len(values) == 0:
        y_min, y_max = 0.0, 1.0
    else:
        y_min = max(0.0, float(np.min(values)) - 0.03)
        y_max = min(1.0, float(np.max(values)) + 0.03)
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
    legend_y = top + 20
    for legend_idx, policy in enumerate(POLICIES):
        policy_df = data[data["policy"] == policy].sort_values("retention_ratio")
        points = []
        for row in policy_df.itertuples(index=False):
            val = getattr(row, metric_col)
            if pd.isna(val):
                continue
            points.append((x_pos[float(row.retention_ratio)], y_pos(float(val))))
        color = colors[policy]
        if len(points) >= 2:
            d = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            lines.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        for x, y in points:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{color}"/>')
        ly = legend_y + legend_idx * 22
        lines.append(f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x + 18}" y2="{ly}" stroke="{color}" stroke-width="2.2"/>')
        lines.append(f'<circle cx="{legend_x + 9}" cy="{ly}" r="3.2" fill="{color}"/>')
        lines.append(
            f'<text x="{legend_x + 26}" y="{ly + 4}" font-family="Arial" font-size="12">{policy}</text>'
        )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_plots(summary_by_machine: pd.DataFrame, ratios: list[float], out_dir: Path) -> None:
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for machine_type in sorted(summary_by_machine["machine_type"].dropna().unique()):
        machine_df = summary_by_machine[summary_by_machine["machine_type"] == machine_type]
        safe = _sanitize_name(str(machine_type))
        _plot_svg(
            machine_df,
            ratios,
            "pauc_0_1_mean",
            "pAUC@0.1",
            f"{machine_type} memory retention pAUC@0.1",
            plot_dir / f"pauc_0_1_{safe}.svg",
        )
        _plot_svg(
            machine_df,
            ratios,
            "auc_mean",
            "AUC",
            f"{machine_type} memory retention AUC",
            plot_dir / f"auc_{safe}.svg",
        )


def run(config: dict) -> pd.DataFrame:
    _validate_features(config)
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ratios = [float(x) for x in config.get("retention_ratios", [0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00])]
    random_seeds = [int(x) for x in config.get("random_seeds", [0, 1, 2, 3, 4])]
    k_difficulty = int(config.get("k_difficulty", 5))
    batch_size = int(config.get("batch_size", 32))
    score_batch_size = int(config.get("score_batch_size", 512))
    difficulty_batch_size = int(config.get("difficulty_batch_size", 256))
    medoid_seed = int(config.get("medoid_seed", 0))
    medoid_max_clusters = int(config.get("medoid_max_clusters", 128))
    hybrid_hard_fraction = float(config.get("hybrid_hard_fraction", 0.20))
    difficulty_log_top_n = int(config.get("difficulty_log_top_n", 10))

    machine_types = _machine_scope(config)
    index = build_file_index(config.get("dcase2020_root", "../data/dcase2020"), machine_types=machine_types)
    for warning in sanity_check_index(index):
        warnings.warn(warning)
    if index.empty:
        raise RuntimeError("No DCASE2020 files found.")

    groups = []
    skipped = []
    for machine_type, machine_id in machine_groups(index):
        train_count = len(
            index[
                (index["machine_type"] == machine_type)
                & (index["machine_id"] == machine_id)
                & (index["split"] == "train")
                & (index["label"] == "normal")
            ]
        )
        test_count = len(
            index[
                (index["machine_type"] == machine_type)
                & (index["machine_id"] == machine_id)
                & (index["split"] == "test")
                & (index["label"].isin(["normal", "anomaly"]))
            ]
        )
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

    metric_rows: list[dict] = []
    difficulty_rows: list[dict] = []
    sanity_rows: list[dict] = []
    selection_audit_rows: list[dict] = []

    print("\nDCASE2020 memory retention curves")
    print(f"device: {device}")
    print(f"groups: {len(groups)}")
    for machine_type, machine_id in groups:
        print(f"\n{machine_type}/{machine_id}")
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
        X_train, _ = _extract_or_load(model, device, train_df, "train", machine_type, machine_id, batch_size)
        X_test, _ = _extract_or_load(model, device, test_df, "test", machine_type, machine_id, batch_size)
        y_test = _label_to_int(test_df["label"])
        n_train = len(X_train)

        difficulty = _leave_one_out_difficulty(X_train, k_difficulty, device, difficulty_batch_size)
        difficulty_rows.extend(
            _difficulty_extremes(train_df, difficulty, machine_type, machine_id, difficulty_log_top_n)
        )
        easy_order = np.argsort(difficulty)
        hard_order = np.argsort(-difficulty)
        medoid_cache: dict[int, np.ndarray] = {}

        for retention_ratio in ratios:
            memory_size = _target_size(retention_ratio, n_train)
            selections: list[tuple[str, int | None, np.ndarray]] = []
            if math.isclose(retention_ratio, 1.0):
                selections.append(("full", None, np.arange(n_train, dtype=int)))
            for seed in random_seeds:
                selections.append(("random", seed, _select_random(n_train, memory_size, seed)))
            selections.append(("easy", None, easy_order[:memory_size]))
            selections.append(("hard", None, hard_order[:memory_size]))
            if memory_size not in medoid_cache:
                medoid_cache[memory_size] = _select_medoids(
                    X_train,
                    memory_size,
                    medoid_seed,
                    medoid_max_clusters,
                )
            medoid_order = medoid_cache[memory_size]
            selections.append(("medoid", None, medoid_order[:memory_size]))
            selections.append(
                (
                    "hybrid",
                    None,
                    _select_hybrid(medoid_order, hard_order, n_train, memory_size, hybrid_hard_fraction),
                )
            )

            for policy, seed, selected in selections:
                selected = np.asarray(selected, dtype=int)
                unique_count = len(np.unique(selected))
                if unique_count != memory_size:
                    raise RuntimeError(
                        f"Duplicate selection for {machine_type}/{machine_id} {policy} "
                        f"retention={retention_ratio}: {unique_count} != {memory_size}"
                    )
                selection_audit_rows.append(
                    {
                        "machine_type": machine_type,
                        "machine_id": machine_id,
                        "policy": policy,
                        "retention_ratio": float(retention_ratio),
                        "seed": seed,
                        "num_train_normals": n_train,
                        "target_memory_size": memory_size,
                        "selected_unique_count": unique_count,
                        "has_duplicates": False,
                    }
                )
                scores = _distance_scores(X_train[selected], X_test, device, score_batch_size)
                row = _ranking_row(
                    machine_type,
                    machine_id,
                    policy,
                    retention_ratio,
                    memory_size,
                    seed,
                    y_test,
                    scores,
                )
                metric_rows.append(row)
                if policy == "full":
                    sanity_rows.append(
                        {
                            "machine_type": machine_type,
                            "machine_id": machine_id,
                            "mean_normal_score": row["score_normal_mean"],
                            "mean_anomaly_score": row["score_anomaly_mean"],
                            "score_separation": row["score_separation"],
                            "auc": row["auc"],
                            "pauc_0_1": row["pauc_0_1"],
                            "score_direction_ok": row["score_separation"] > 0,
                        }
                    )
                    print(
                        "full: "
                        f"normal_mean={row['score_normal_mean']:.4f}, "
                        f"anomaly_mean={row['score_anomaly_mean']:.4f}, "
                        f"auc={row['auc']:.4f}, pauc_0_1={row['pauc_0_1']:.4f}"
                    )

    metrics = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    summary_by_id, summary_by_machine = _summary_tables(metrics)
    difficulty_extremes = pd.DataFrame(difficulty_rows)
    score_sanity = pd.DataFrame(sanity_rows)
    selection_audit = pd.DataFrame(selection_audit_rows)

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    metrics.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    summary_by_id.to_csv(out_dir / "summary_by_id.csv", index=False)
    summary_by_machine.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    difficulty_extremes.to_csv(out_dir / "difficulty_extremes.csv", index=False)
    score_sanity.to_csv(out_dir / "score_direction_sanity.csv", index=False)
    selection_audit.to_csv(out_dir / "selection_audit.csv", index=False)
    index.to_csv(out_dir / "file_index.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    _write_plots(summary_by_machine, ratios, out_dir)

    lines = [
        "# DCASE2020 Memory Retention Curves",
        "",
        f"- Groups evaluated: {len(groups)}",
        f"- Groups skipped: {len(skipped)}",
        f"- Retention ratios: {ratios}",
        f"- Random seeds: {random_seeds}",
        f"- Difficulty k: {k_difficulty}",
        f"- Medoid max clusters: {medoid_max_clusters}",
        f"- Hybrid hard fraction: {hybrid_hard_fraction}",
        "",
        "## Full-Memory Score Direction",
        "",
        "```",
        score_sanity.to_string(index=False),
        "```",
        "",
        "## Machine-Type Summary",
        "",
        "```",
        summary_by_machine.to_string(index=False),
        "```",
    ]
    if skipped:
        lines.extend(["", "## Skipped Groups", ""])
        for machine_type, machine_id, train_n, test_n in skipped:
            lines.append(f"- `{machine_type}/{machine_id}`: train_normals={train_n}, labelled_test={test_n}")
    (out_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nOutputs: {out_dir}")
    print(summary_by_machine.head(30).to_string(index=False))
    return metrics
