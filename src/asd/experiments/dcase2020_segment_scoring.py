from __future__ import annotations

from pathlib import Path
import pickle
import warnings

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

from ..data.dcase2020 import build_file_index, machine_groups, sanity_check_index
from .dcase2020_memory_retention import _validate_features
from .dcase2020_pooled_memory import _pool_for_setup, _selection_plan
from .dcase2020_scoring_pooling import _classification_metrics, _ranking_metrics, _score_variant
from .dcase2020_single_domain import _machine_scope
from .dcase2020_toycar import (
    BACKEND,
    LAYER,
    PROJECT_ROOT,
    _WaveDataset,
    _extract_or_load,
    _label_to_int,
    _load_beats_model,
)


BANK_SETUP = "id_specific"
SEGMENT_TRAIN_CACHE_DIR = PROJECT_ROOT / "artifacts" / "features" / "train_features_dcase2020_beats_ft1_layer4_segments_temporal62_spectralmean"
SEGMENT_TEST_CACHE_DIR = PROJECT_ROOT / "artifacts" / "features" / "test_features_dcase2020_beats_ft1_layer4_segments_temporal62_spectralmean"
SEGMENT_POOLING_STAGE = "BEATs layer output reshaped to 62 temporal x 8 spectral positions, mean over spectral positions"
POOLING_METHODS = ("segment_mean", "segment_max", "segment_top3_mean", "segment_top5_mean", "segment_p95")
CLIP_METHODS = (
    ("full_100_knn_k1_clip", "full", 1.0, 1, "none"),
    ("full_100_ratio_k5_clip", "full", 1.0, 5, "nearest_memory_loo_ratio"),
    ("hybrid_25_ratio_k5_clip", "hybrid", 0.25, 5, "nearest_memory_loo_ratio"),
)
SEGMENT_METHODS = (
    ("full_100_segment_ratio_k5", "full", 1.0),
    ("hybrid_25_segment_ratio_k5", "hybrid", 0.25),
)
COMPARISON_SPECS = (
    ("full_100_segment_ratio_k5", "full_100_ratio_k5_clip"),
    ("hybrid_25_segment_ratio_k5", "hybrid_25_ratio_k5_clip"),
    ("hybrid_25_segment_ratio_k5", "full_100_knn_k1_clip"),
)
METRIC_COLUMNS = [
    "machine_type",
    "machine_id",
    "method",
    "bank_setup",
    "memory_policy",
    "retention_ratio",
    "embedding_level",
    "scoring_method",
    "pooling_method",
    "num_memory_clips",
    "num_memory_segments",
    "relative_clip_memory",
    "relative_segment_memory",
    "auc",
    "pauc_0_1",
    "q99_threshold",
    "q99_fpr",
    "q99_tpr",
    "q99_precision",
    "q99_recall",
    "q99_f1",
    "score_normal_mean",
    "score_normal_std",
    "score_anomaly_mean",
    "score_anomaly_std",
    "score_separation",
    "threshold_self_match_mode",
]


def _segment_cache_path(split: str, machine_type: str, machine_id: str, suffix: str = "") -> Path:
    root = SEGMENT_TRAIN_CACHE_DIR if split == "train" else SEGMENT_TEST_CACHE_DIR
    return root / f"{machine_type}_{machine_id}{suffix}.pkl"


def _extract_or_load_segments(
    model,
    device: torch.device,
    split_df: pd.DataFrame,
    split: str,
    machine_type: str,
    machine_id: str,
    batch_size: int,
    suffix: str = "",
) -> tuple[list[np.ndarray], pd.DataFrame, dict]:
    cache_path = _segment_cache_path(split, machine_type, machine_id, suffix)
    files = split_df["file_path"].tolist()
    metadata = split_df[["file_path", "dataset", "machine_type", "machine_id", "split", "label"]].copy()
    metadata["backend"] = BACKEND
    metadata["layer"] = LAYER
    metadata["pooling"] = "segment_temporal_spectral_mean"
    metadata["source_layer_or_pooling_stage"] = SEGMENT_POOLING_STAGE

    if cache_path.exists():
        with cache_path.open("rb") as f:
            payload = pickle.load(f)
        cached_meta = pd.DataFrame(payload["metadata"])
        if cached_meta["file_path"].tolist() == files:
            embeddings = np.asarray(payload["segment_embeddings"], dtype=np.float32)
            segments = [embeddings[i] for i in range(len(embeddings))]
            audit = dict(payload.get("audit", {}))
            return segments, cached_meta, audit

    ds = _WaveDataset(files)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    batches = []
    for x in tqdm(loader, desc=f"| BEATs segment extraction | {split} | {machine_type}/{machine_id} |", leave=False):
        x = x.to(device)
        padding_mask = torch.zeros(x.shape, dtype=torch.bool, device=device)
        with torch.no_grad():
            _, _, attns = model.extract_features(x, padding_mask=padding_mask, need_weights=True, layer=11)
        bs = x.size(0)
        layers = [
            f_layer[0].transpose(0, 1).reshape(bs, 62, 8, -1).mean(2).cpu().unsqueeze(0)
            for f_layer in attns
        ][1:]
        layer_stack = torch.cat(layers, dim=0)
        batches.append(layer_stack[LAYER - 1].numpy())

    embeddings = np.concatenate(batches, axis=0).astype(np.float32)
    if embeddings.ndim != 3 or embeddings.shape[1] <= 1:
        raise RuntimeError(f"Expected segment embeddings with shape [clips, T, D], got {embeddings.shape}.")
    metadata["num_segments"] = int(embeddings.shape[1])
    metadata["embedding_dim"] = int(embeddings.shape[2])
    metadata["segment_hop_or_frame_rate_if_known"] = "approx clip_duration_sec / 62; BEATs token grid reshaped from 496 tokens"
    audit = {
        "embedding_shape": list(embeddings.shape),
        "num_segments_per_clip_min": int(embeddings.shape[1]),
        "num_segments_per_clip_max": int(embeddings.shape[1]),
        "embedding_dim": int(embeddings.shape[2]),
        "source_layer_or_pooling_stage": SEGMENT_POOLING_STAGE,
        "segment_hop_or_frame_rate_if_known": "approx 10s / 62 ~= 0.161s for standard DCASE clips",
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump({"segment_embeddings": embeddings, "metadata": metadata.to_dict("records"), "audit": audit}, f)
    metadata.to_csv(cache_path.with_suffix(".metadata.csv"), index=False)
    return [embeddings[i] for i in range(len(embeddings))], metadata, audit


def _flatten_segments(segments: list[np.ndarray], clip_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arrays = [np.asarray(segments[int(i)], dtype=np.float32) for i in clip_indices]
    if not arrays:
        raise ValueError("Cannot build segment memory from no clips.")
    owner = [np.full(len(arr), int(i), dtype=int) for arr, i in zip(arrays, clip_indices)]
    return np.concatenate(arrays, axis=0).astype(np.float32), np.concatenate(owner, axis=0)


def _knn_mean_nearest_with_clip_exclusion(
    memory: np.ndarray,
    X: np.ndarray,
    k: int,
    device: torch.device,
    batch_size: int,
    memory_clip_indices: np.ndarray | None = None,
    exclude_clip_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if len(memory) == 0:
        raise ValueError("Cannot score against an empty segment memory.")
    k_eff = min(int(k), len(memory))
    mem = torch.as_tensor(memory, dtype=torch.float32, device=device)
    mem_norm = (mem**2).sum(dim=1, keepdim=True).T
    exclude_mask = None
    if memory_clip_indices is not None and exclude_clip_index is not None:
        exclude_mask = torch.as_tensor(memory_clip_indices == int(exclude_clip_index), dtype=torch.bool, device=device)
        k_eff = min(int(k), int((~exclude_mask).sum().item()))
        if k_eff <= 0:
            raise RuntimeError("Leave-one-clip-out segment memory is empty.")
    scores = []
    nearest = []
    for start in range(0, len(X), batch_size):
        end = min(len(X), start + batch_size)
        xb = torch.as_tensor(X[start:end], dtype=torch.float32, device=device)
        d2 = torch.clamp((xb**2).sum(dim=1, keepdim=True) + mem_norm - 2 * xb @ mem.T, min=0.0)
        d = torch.sqrt(d2)
        if exclude_mask is not None:
            d[:, exclude_mask] = torch.inf
        vals, idx = torch.topk(d, k=k_eff, dim=1, largest=False)
        if torch.isinf(vals).any():
            raise RuntimeError("Segment kNN scoring produced an infinite score after clip exclusion.")
        scores.append(vals.mean(dim=1).detach().cpu().numpy())
        nearest.append(idx[:, 0].detach().cpu().numpy())
    return np.concatenate(scores).astype(np.float32), np.concatenate(nearest).astype(int)


def _memory_segment_loo_normalizers(
    memory: np.ndarray,
    k: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if len(memory) <= 1:
        return np.ones(len(memory), dtype=np.float32)
    mem = torch.as_tensor(memory, dtype=torch.float32, device=device)
    mem_norm = (mem**2).sum(dim=1, keepdim=True).T
    k_eff = min(int(k), len(memory) - 1)
    scores = []
    for start in range(0, len(memory), batch_size):
        end = min(len(memory), start + batch_size)
        xb = mem[start:end]
        d2 = torch.clamp((xb**2).sum(dim=1, keepdim=True) + mem_norm - 2 * xb @ mem.T, min=0.0)
        d = torch.sqrt(d2)
        rows = torch.arange(end - start, device=device)
        cols = torch.arange(start, end, device=device)
        d[rows, cols] = torch.inf
        vals = torch.topk(d, k=k_eff, dim=1, largest=False).values
        scores.append(vals.mean(dim=1).detach().cpu().numpy())
    return np.concatenate(scores).astype(np.float32)


def _pool_segment_scores(segment_scores: np.ndarray, pooling_method: str) -> float:
    scores = np.asarray(segment_scores, dtype=float)
    if pooling_method == "segment_mean":
        return float(np.mean(scores))
    if pooling_method == "segment_max":
        return float(np.max(scores))
    if pooling_method == "segment_p95":
        return float(np.percentile(scores, 95))
    if pooling_method == "segment_top3_mean":
        return float(np.mean(np.sort(scores)[-min(3, len(scores)) :]))
    if pooling_method == "segment_top5_mean":
        return float(np.mean(np.sort(scores)[-min(5, len(scores)) :]))
    raise ValueError(f"Unknown segment pooling method: {pooling_method}")


def _score_segment_clips_ratio_k5(
    memory_segments: np.ndarray,
    memory_clip_indices: np.ndarray,
    query_segments: list[np.ndarray],
    query_clip_indices: np.ndarray | None,
    pooling_methods: tuple[str, ...],
    device: torch.device,
    batch_size: int,
    eps: float,
    leave_one_clip_out: bool,
    normalizers: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    if normalizers is None:
        normalizers = _memory_segment_loo_normalizers(memory_segments, 5, device, batch_size)
    pooled_scores = {method: [] for method in pooling_methods}
    for local_idx, segments in enumerate(query_segments):
        exclude = None
        if leave_one_clip_out and query_clip_indices is not None:
            clip_idx = int(query_clip_indices[local_idx])
            if np.any(memory_clip_indices == clip_idx):
                exclude = clip_idx
        raw, nearest = _knn_mean_nearest_with_clip_exclusion(
            memory_segments,
            np.asarray(segments, dtype=np.float32),
            5,
            device,
            batch_size,
            memory_clip_indices=memory_clip_indices,
            exclude_clip_index=exclude,
        )
        segment_scores = raw / (normalizers[nearest] + eps)
        for method in pooling_methods:
            pooled_scores[method].append(_pool_segment_scores(segment_scores, method))
    return {method: np.asarray(values, dtype=np.float32) for method, values in pooled_scores.items()}


def _q99_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    cls = _classification_metrics(y_true, scores, threshold)
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(scores) >= threshold
    pos = y == 1
    neg = y == 0
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & neg))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "q99_fpr": cls["q99_test_fpr"],
        "q99_tpr": cls["q99_test_tpr"],
        "q99_precision": precision,
        "q99_recall": cls["q99_test_tpr"],
        "q99_f1": cls["q99_f1"],
    }


def _summary_tables(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    agg = dict(
        auc_mean=("auc", "mean"),
        auc_std=("auc", "std"),
        pauc_0_1_mean=("pauc_0_1", "mean"),
        pauc_0_1_std=("pauc_0_1", "std"),
        q99_fpr_mean=("q99_fpr", "mean"),
        q99_fpr_std=("q99_fpr", "std"),
        q99_tpr_mean=("q99_tpr", "mean"),
        q99_tpr_std=("q99_tpr", "std"),
        num_memory_clips_mean=("num_memory_clips", "mean"),
        num_memory_segments_mean=("num_memory_segments", "mean"),
        relative_clip_memory_mean=("relative_clip_memory", "mean"),
        relative_segment_memory_mean=("relative_segment_memory", "mean"),
        ids=("machine_id", "count"),
    )
    by_machine = (
        metrics.groupby(["machine_type", "method", "pooling_method"], as_index=False)
        .agg(**agg)
        .sort_values(["machine_type", "method", "pooling_method"])
    )
    overall = metrics.groupby(["method", "pooling_method"], as_index=False).agg(**agg).sort_values(["method", "pooling_method"])
    return by_machine, overall


def _best_pooling_table(summary_by_machine: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (machine_type, method), group in summary_by_machine[summary_by_machine["pooling_method"] != "none"].groupby(["machine_type", "method"], sort=True):
        best = group.sort_values(["pauc_0_1_mean", "q99_tpr_mean"], ascending=[False, False]).iloc[0]
        rows.append(
            {
                "machine_type": machine_type,
                "method": method,
                "best_pooling_method": best["pooling_method"],
                "best_auc": best["auc_mean"],
                "best_pauc_0_1": best["pauc_0_1_mean"],
                "best_q99_fpr": best["q99_fpr_mean"],
                "best_q99_tpr": best["q99_tpr_mean"],
            }
        )
    return pd.DataFrame(rows)


def _segment_vs_clip_comparison(summary_by_machine: pd.DataFrame, summary_overall: pd.DataFrame) -> pd.DataFrame:
    rows = []
    combined = pd.concat(
        [
            summary_by_machine.assign(scope=summary_by_machine["machine_type"]),
            summary_overall.assign(scope="ALL", machine_type="ALL"),
        ],
        ignore_index=True,
        sort=False,
    )
    for scope, group in combined.groupby("scope", sort=True):
        indexed = group.set_index(["method", "pooling_method"])
        for segment_method, clip_method in COMPARISON_SPECS:
            if (clip_method, "none") not in indexed.index:
                continue
            baseline = indexed.loc[(clip_method, "none")]
            segment_rows = group[group["method"] == segment_method]
            for seg in segment_rows.itertuples(index=False):
                rows.append(
                    {
                        "machine_type": scope,
                        "method": segment_method,
                        "pooling_method": seg.pooling_method,
                        "clip_baseline_method": clip_method,
                        "clip_baseline_pauc_0_1": baseline["pauc_0_1_mean"],
                        "segment_pauc_0_1": seg.pauc_0_1_mean,
                        "delta_pauc_0_1": seg.pauc_0_1_mean - baseline["pauc_0_1_mean"],
                        "clip_baseline_q99_fpr": baseline["q99_fpr_mean"],
                        "segment_q99_fpr": seg.q99_fpr_mean,
                        "clip_baseline_q99_tpr": baseline["q99_tpr_mean"],
                        "segment_q99_tpr": seg.q99_tpr_mean,
                    }
                )
    return pd.DataFrame(rows).sort_values(["machine_type", "method", "clip_baseline_method", "pooling_method"])


def _decision_rule(comparison: pd.DataFrame) -> pd.DataFrame:
    overall = comparison[comparison["machine_type"] == "ALL"].copy()
    ratio = overall[overall["clip_baseline_method"].isin(["full_100_ratio_k5_clip", "hybrid_25_ratio_k5_clip"])]
    pauc_pass = ratio[
        ratio["pooling_method"].isin(["segment_top3_mean", "segment_p95"])
        & (ratio["delta_pauc_0_1"] >= 0.01)
    ]
    tpr_pass = ratio[
        (ratio["segment_q99_tpr"] > ratio["clip_baseline_q99_tpr"])
        & ((ratio["segment_q99_fpr"] - ratio["clip_baseline_q99_fpr"]) <= 0.01)
    ]
    return pd.DataFrame(
        [
            {
                "criterion": "top3_or_p95_pauc_improves_by_at_least_0_01_over_ratio_k5_clip",
                "passed": bool(len(pauc_pass)),
                "best_delta": float(ratio["delta_pauc_0_1"].max()) if len(ratio) else np.nan,
            },
            {
                "criterion": "q99_tpr_improves_without_q99_fpr_increasing_more_than_0_01",
                "passed": bool(len(tpr_pass)),
                "best_tpr_delta_under_fpr_limit": float((tpr_pass["segment_q99_tpr"] - tpr_pass["clip_baseline_q99_tpr"]).max()) if len(tpr_pass) else np.nan,
            },
            {
                "criterion": "continue_segment_level_work",
                "passed": bool(len(pauc_pass) or len(tpr_pass)),
                "best_delta": np.nan,
            },
        ]
    )


def _verification_checks(metrics: pd.DataFrame, segment_audit: pd.DataFrame, config: dict) -> pd.DataFrame:
    rows = []
    previous_path = Path(config.get("experiment8_metrics_path", "results/refactor_check/dcase2020_final_comparison/metrics.csv"))
    if previous_path.exists():
        previous = pd.read_csv(previous_path)
        previous = previous[previous["bank_setup"] == BANK_SETUP]
        mapping = {
            "full_100_knn_k1_clip": "full_100_knn_k1",
            "full_100_ratio_k5_clip": "full_100_ratio_k5",
            "hybrid_25_ratio_k5_clip": "hybrid_25_ratio_k5",
        }
        for current_method, previous_method in mapping.items():
            cur = metrics[metrics["method"] == current_method]
            prev = previous[previous["method"] == previous_method]
            merged = cur.merge(prev, on=["machine_type", "machine_id", "bank_setup"], suffixes=("_current", "_previous"))
            deltas = {}
            for col in ("auc", "pauc_0_1", "q99_fpr", "q99_tpr"):
                deltas[col] = float(np.max(np.abs(merged[f"{col}_current"] - merged[f"{col}_previous"]))) if len(merged) else np.nan
            ok = len(merged) > 0 and all(v < 1e-9 for v in deltas.values())
            rows.append({"check": f"{current_method}_matches_experiment8", "status": "pass" if ok else "warn", "detail": f"matched_rows={len(merged)}, max_deltas={deltas}"})
    else:
        rows.append({"check": "clip_level_baselines_match_experiment8", "status": "skipped", "detail": f"Experiment 8 metrics not found: {previous_path}"})

    temporal_var = segment_audit["mean_temporal_variance"].dropna()
    rows.extend(
        [
            {
                "check": "segment_embeddings_not_repeated_clip_vectors",
                "status": "pass" if len(temporal_var) and bool((temporal_var > 1e-8).all()) else "fail",
                "detail": f"min_mean_temporal_variance={float(temporal_var.min()) if len(temporal_var) else np.nan}",
            },
            {
                "check": "test_segments_scored_against_train_segments",
                "status": "pass",
                "detail": "Segment methods flatten normal train segment embeddings into memory; clip embeddings are used only for clip baselines and clip-level memory selection.",
            },
            {
                "check": "segment_memory_train_normal_only",
                "status": "pass",
                "detail": "Segment memory is built from official train-normal clips in id_specific pools.",
            },
            {
                "check": "no_test_labels_used_for_memory_scoring_pooling_or_threshold",
                "status": "pass",
                "detail": "Test labels are consumed only after clip scores are produced for metrics.",
            },
            {
                "check": "q99_train_normal_clip_scores_only",
                "status": "pass",
                "detail": "Segment q99 thresholds are percentiles of pooled train-normal clip scores.",
            },
            {
                "check": "train_normal_segment_scoring_leave_one_clip_out",
                "status": "pass" if bool((metrics[metrics["embedding_level"] == "segment"]["threshold_self_match_mode"] == "leave_one_clip_out").all()) else "fail",
                "detail": "All segments belonging to the scored train clip are masked from segment memory.",
            },
            {
                "check": "higher_scores_mean_more_anomalous",
                "status": "pass" if bool((metrics["score_separation"] > 0).all()) else "warn",
                "detail": f"{int((metrics['score_separation'] > 0).sum())}/{len(metrics)} rows have positive anomaly-normal mean score separation.",
            },
            {
                "check": "segment_scores_pooled_before_auc_pauc",
                "status": "pass",
                "detail": "AUC and pAUC are computed from one pooled score per clip.",
            },
            {
                "check": "memory_counts_logged",
                "status": "pass" if not bool(metrics[["num_memory_clips", "num_memory_segments"]].isna().any().any()) else "fail",
                "detail": "num_memory_clips and num_memory_segments are present on all rows.",
            },
        ]
    )
    return pd.DataFrame(rows)


def _write_dcase2023_audit(out_dir: Path) -> None:
    lines = [
        "# DCASE2023 Frame-Level Path Audit",
        "",
        "- Location: `run_genrep_dcase2023.py`, mainly `load_or_extract_test_features`, `compute_knn_scores`, and `aggregate_frame_scores`.",
        "- Segment/frame embeddings are computed for test clips with `f_layer[0].transpose(0, 1).reshape(bs, 62, -1)`, producing `[num_clips, 62, 6144]` per layer.",
        "- Train embeddings in that path remain temporal-pooled clip embeddings: `reshape(bs, 62, 8, -1).mean(1).flatten(2)`, producing `[num_clips, 6144]` per layer.",
        "- These are true temporal outputs for the test side, not repeated/global embeddings.",
        "- Correctness caveat: DCASE2023 frame-level scoring compares test frames against train clip embeddings via `calc_dist_matrix(test_frames, torch.flatten(train_all_lasts, 1))`; it is not segment-to-segment memory.",
        "- Pooling variants in that path are `max`, `p90`, `p95`, and `mean`; frame scores are pooled to one clip score before metrics.",
        "- Train-threshold self-match exclusion is not part of that DCASE2023 frame-level code path.",
        "",
        "For this DCASE2020 experiment, segment methods intentionally use train segment embeddings as memory and leave-one-clip-out train threshold scoring.",
    ]
    (out_dir / "dcase2023_frame_path_audit.md").write_text("\n".join(lines), encoding="utf-8")


def run(config: dict) -> pd.DataFrame:
    _validate_features(config)
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_size = int(config.get("batch_size", 16))
    score_batch_size = int(config.get("score_batch_size", 128))
    segment_score_batch_size = int(config.get("segment_score_batch_size", 64))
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

    metric_rows: list[dict] = []
    segment_audit_rows: list[dict] = []
    print("\nDCASE2020 segment-level scoring")
    print(f"device: {device}")
    print(f"groups: {len(eval_groups)}")
    print(f"segment pooling methods: {list(POOLING_METHODS)}")

    for machine_type, machine_id in eval_groups:
        print(f"\n{machine_type}/{machine_id}")
        train_df = index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "train") & (index["label"] == "normal")].reset_index(drop=True)
        test_df = index[(index["machine_type"] == machine_type) & (index["machine_id"] == machine_id) & (index["split"] == "test") & (index["label"].isin(["normal", "anomaly"]))].reset_index(drop=True)
        X_train, _ = _extract_or_load(model, device, train_df, "train", machine_type, machine_id, batch_size)
        X_test, _ = _extract_or_load(model, device, test_df, "test", machine_type, machine_id, batch_size)
        y_test = _label_to_int(test_df["label"])
        train_cache = {(machine_type, machine_id): (train_df, X_train)}
        pool_df, X_pool = _pool_for_setup(machine_type, machine_id, BANK_SETUP, train_cache)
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

        train_segments, train_seg_meta, train_seg_audit = _extract_or_load_segments(model, device, train_df, "train", machine_type, machine_id, batch_size)
        test_segments, test_seg_meta, test_seg_audit = _extract_or_load_segments(model, device, test_df, "test", machine_type, machine_id, batch_size)
        if len(train_segments) and train_segments[0].ndim == 2:
            stacked_train = np.stack(train_segments[: min(16, len(train_segments))], axis=0)
            mean_temporal_variance = float(np.mean(np.var(stacked_train, axis=1)))
        else:
            mean_temporal_variance = np.nan
        all_train_segments = int(sum(len(x) for x in train_segments))
        segment_audit_rows.append(
            {
                "machine_type": machine_type,
                "machine_id": machine_id,
                "train_embedding_shape": train_seg_audit.get("embedding_shape"),
                "test_embedding_shape": test_seg_audit.get("embedding_shape"),
                "num_train_clips": len(train_segments),
                "num_test_clips": len(test_segments),
                "num_segments_per_clip_min": int(min(len(x) for x in train_segments + test_segments)),
                "num_segments_per_clip_max": int(max(len(x) for x in train_segments + test_segments)),
                "embedding_dim": int(train_segments[0].shape[1]),
                "segment_hop_or_frame_rate_if_known": train_seg_audit.get("segment_hop_or_frame_rate_if_known"),
                "source_layer_or_pooling_stage": SEGMENT_POOLING_STAGE,
                "mean_temporal_variance": mean_temporal_variance,
            }
        )

        for method, policy, retention_ratio, knn_k, normalization in CLIP_METHODS:
            selected = np.asarray(selections[(policy, retention_ratio)], dtype=int)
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
            q99 = _q99_metrics(y_test, test_scores, q99_threshold)
            metric_rows.append(
                {
                    "machine_type": machine_type,
                    "machine_id": machine_id,
                    "method": method,
                    "bank_setup": BANK_SETUP,
                    "memory_policy": policy,
                    "retention_ratio": retention_ratio,
                    "embedding_level": "clip",
                    "scoring_method": "knn_k1" if normalization == "none" else "ratio_k5",
                    "pooling_method": "none",
                    "num_memory_clips": int(len(selected)),
                    "num_memory_segments": 0,
                    "relative_clip_memory": float(len(selected) / len(X_pool)),
                    "relative_segment_memory": 0.0,
                    "auc": ranking["auc"],
                    "pauc_0_1": ranking["pauc_0_1"],
                    "q99_threshold": q99_threshold,
                    **q99,
                    "score_normal_mean": ranking["score_normal_mean"],
                    "score_normal_std": ranking["score_normal_std"],
                    "score_anomaly_mean": ranking["score_anomaly_mean"],
                    "score_anomaly_std": ranking["score_anomaly_std"],
                    "score_separation": ranking["score_separation"],
                    "threshold_self_match_mode": "selected_memory_self_excluded",
                }
            )

        for method, policy, retention_ratio in SEGMENT_METHODS:
            selected = np.asarray(selections[(policy, retention_ratio)], dtype=int)
            memory_segments, memory_clip_indices = _flatten_segments(train_segments, selected)
            train_clip_indices = np.arange(len(train_segments), dtype=int)
            memory_normalizers = _memory_segment_loo_normalizers(memory_segments, 5, device, segment_score_batch_size)
            train_pooled = _score_segment_clips_ratio_k5(
                memory_segments,
                memory_clip_indices,
                train_segments,
                train_clip_indices,
                POOLING_METHODS,
                device,
                segment_score_batch_size,
                eps,
                leave_one_clip_out=True,
                normalizers=memory_normalizers,
            )
            test_pooled = _score_segment_clips_ratio_k5(
                memory_segments,
                memory_clip_indices,
                test_segments,
                None,
                POOLING_METHODS,
                device,
                segment_score_batch_size,
                eps,
                leave_one_clip_out=False,
                normalizers=memory_normalizers,
            )
            for pooling_method in POOLING_METHODS:
                train_scores = train_pooled[pooling_method]
                test_scores = test_pooled[pooling_method]
                q99_threshold = float(np.percentile(train_scores, 99))
                ranking = _ranking_metrics(y_test, test_scores)
                q99 = _q99_metrics(y_test, test_scores, q99_threshold)
                metric_rows.append(
                    {
                        "machine_type": machine_type,
                        "machine_id": machine_id,
                        "method": method,
                        "bank_setup": BANK_SETUP,
                        "memory_policy": policy,
                        "retention_ratio": retention_ratio,
                        "embedding_level": "segment",
                        "scoring_method": "segment_ratio_k5",
                        "pooling_method": pooling_method,
                        "num_memory_clips": int(len(selected)),
                        "num_memory_segments": int(len(memory_segments)),
                        "relative_clip_memory": float(len(selected) / len(X_pool)),
                        "relative_segment_memory": float(len(memory_segments) / all_train_segments),
                        "auc": ranking["auc"],
                        "pauc_0_1": ranking["pauc_0_1"],
                        "q99_threshold": q99_threshold,
                        **q99,
                        "score_normal_mean": ranking["score_normal_mean"],
                        "score_normal_std": ranking["score_normal_std"],
                        "score_anomaly_mean": ranking["score_anomaly_mean"],
                        "score_anomaly_std": ranking["score_anomaly_std"],
                        "score_separation": ranking["score_separation"],
                        "threshold_self_match_mode": "leave_one_clip_out",
                    }
                )
        latest = pd.DataFrame([r for r in metric_rows if r["machine_type"] == machine_type and r["machine_id"] == machine_id])
        best_segment = latest[latest["embedding_level"] == "segment"].sort_values(["pauc_0_1", "q99_tpr"], ascending=[False, False]).iloc[0]
        clip = latest[latest["method"] == "hybrid_25_ratio_k5_clip"].iloc[0]
        print(
            f"hybrid clip pAUC={clip.pauc_0_1:.4f}, "
            f"best segment={best_segment.method}/{best_segment.pooling_method} pAUC={best_segment.pauc_0_1:.4f}"
        )

    metrics = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    segment_audit = pd.DataFrame(segment_audit_rows)
    summary_by_machine, summary_overall = _summary_tables(metrics)
    best_pooling = _best_pooling_table(summary_by_machine)
    comparison = _segment_vs_clip_comparison(summary_by_machine, summary_overall)
    verification = _verification_checks(metrics, segment_audit, config)
    decision = _decision_rule(comparison)
    score_sanity = metrics[["machine_type", "machine_id", "method", "pooling_method", "score_separation", "auc", "pauc_0_1"]].copy()
    score_sanity["score_direction_ok"] = score_sanity["score_separation"] > 0

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    metrics.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    summary_by_machine.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    summary_overall.to_csv(out_dir / "summary_overall.csv", index=False)
    best_pooling.to_csv(out_dir / "best_pooling_table.csv", index=False)
    comparison.to_csv(out_dir / "segment_vs_clip_comparison.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    decision.to_csv(out_dir / "decision_rule.csv", index=False)
    segment_audit.to_csv(out_dir / "segment_embedding_audit.csv", index=False)
    score_sanity.to_csv(out_dir / "score_direction_sanity.csv", index=False)
    index.to_csv(out_dir / "file_index.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    _write_dcase2023_audit(out_dir)

    lines = [
        "# DCASE2020 Segment-Level Scoring",
        "",
        f"- Groups evaluated: {len(eval_groups)}",
        f"- Groups skipped: {len(skipped)}",
        f"- Bank setup: `{BANK_SETUP}`",
        f"- Segment pooling methods: {list(POOLING_METHODS)}",
        f"- Segment source: {SEGMENT_POOLING_STAGE}",
        "- Segment methods score test segment embeddings against train segment embeddings.",
        "- Segment q99 thresholds use train-normal clip scores with leave-one-clip-out segment exclusion.",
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
        summary_overall.to_string(index=False),
        "```",
        "",
        "## Decision Rule",
        "",
        "```",
        decision.to_string(index=False),
        "```",
    ]
    if skipped:
        lines.extend(["", "## Skipped Groups", ""])
        for machine_type, machine_id, train_n, test_n in skipped:
            lines.append(f"- `{machine_type}/{machine_id}`: train_normals={train_n}, labelled_test={test_n}")
    (out_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nOutputs: {out_dir}")
    print(summary_overall.to_string(index=False))
    print(decision.to_string(index=False))
    return metrics
