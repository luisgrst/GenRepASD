from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
import warnings

import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

from ..data.dcase2020 import (
    audio_info,
    build_file_index,
    build_toycar_file_index,
    machine_groups,
    sanity_check_index,
    sanity_check_toycar_index,
    summarize_patterns,
    toycar_machine_ids,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results"
FEATURE_CACHE_DIR = PROJECT_ROOT / "artifacts" / "features"
TRAIN_CACHE_DIR = FEATURE_CACHE_DIR / "train_features_dcase2020_beats_ft1_layer4_temporal"
TEST_CACHE_DIR = FEATURE_CACHE_DIR / "test_features_dcase2020_beats_ft1_layer4_temporal"
BACKEND = "beats_ft1"
LAYER = 4
POOLING = "temporal"
EMBEDDING_DIM = 6144
ALPHAS = (0.10, 0.05, 0.01, 0.001)


@dataclass(frozen=True)
class RunLimits:
    groups: list[tuple[str, str]] | None = None
    seed_counts: tuple[int, ...] = (10, 100)
    hard_ks: tuple[int, ...] = (20, 40, 80)
    max_refinement: int | None = None
    max_calibration: int | None = None
    max_test: int | None = None
    hard_smoke_k: int | None = None
    cache_suffix: str = ""


def _label_to_int(labels: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(labels)
    return (arr == "anomaly").astype(int)


def _safe_ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y_true)) < 2:
        return {
            "AUC": np.nan,
            "pAUC": np.nan,
            "Recall@0.1%FPR": np.nan,
            "Recall@0.5%FPR": np.nan,
            "Recall@1%FPR": np.nan,
            "Recall@5%FPR": np.nan,
            "Recall@10%FPR": np.nan,
            "FPR@80%Recall": np.nan,
            "FPR@90%Recall": np.nan,
            "FPR@95%Recall": np.nan,
            "score_gap": np.nan,
            "standardized_gap": np.nan,
        }
    fpr, tpr, _ = roc_curve(y_true, scores)
    normal = scores[y_true == 0]
    anomaly = scores[y_true == 1]
    gap = float(np.mean(anomaly) - np.mean(normal))
    pooled = float(np.std(np.concatenate([normal, anomaly])) + 1e-12)
    return {
        "AUC": float(roc_auc_score(y_true, scores)),
        "pAUC": float(roc_auc_score(y_true, scores, max_fpr=0.1)),
        "Recall@0.1%FPR": float(np.interp(0.001, fpr, tpr)),
        "Recall@0.5%FPR": float(np.interp(0.005, fpr, tpr)),
        "Recall@1%FPR": float(np.interp(0.01, fpr, tpr)),
        "Recall@5%FPR": float(np.interp(0.05, fpr, tpr)),
        "Recall@10%FPR": float(np.interp(0.10, fpr, tpr)),
        "FPR@80%Recall": float(np.interp(0.80, tpr, fpr)),
        "FPR@90%Recall": float(np.interp(0.90, tpr, fpr)),
        "FPR@95%Recall": float(np.interp(0.95, tpr, fpr)),
        "score_gap": gap,
        "standardized_gap": gap / pooled,
    }


def _knn1_scores(memory: np.ndarray, X: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    if memory.shape[0] == 0:
        raise ValueError("Cannot score against an empty memory bank.")
    mem = torch.as_tensor(memory, dtype=torch.float32, device=device)
    out = []
    for start in tqdm(range(0, len(X), batch_size), desc="| kNN1 scoring |", leave=False):
        xb = torch.as_tensor(X[start : start + batch_size], dtype=torch.float32, device=device)
        x_norm = (xb**2).sum(dim=1, keepdim=True)
        m_norm = (mem**2).sum(dim=1, keepdim=True).T
        d2 = torch.clamp(x_norm + m_norm - 2 * xb @ mem.T, min=0.0)
        vals = torch.sqrt(d2).min(dim=1).values
        out.append(vals.detach().cpu().numpy())
    return np.concatenate(out, axis=0)


def _deterministic_split(n: int, seed_count: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    seed_n = min(seed_count, n)
    seed_idx = perm[:seed_n]
    remaining = perm[seed_n:]
    refine_n = int(np.floor(0.70 * len(remaining)))
    refinement_idx = remaining[:refine_n]
    calibration_idx = remaining[refine_n:]
    return seed_idx, refinement_idx, calibration_idx


def _cap_indices(indices: np.ndarray, cap: int | None) -> np.ndarray:
    if cap is None or len(indices) <= cap:
        return indices
    return indices[:cap]


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values
    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def _select_hard_normals(
    seed_memory: np.ndarray,
    refinement_X: np.ndarray,
    refinement_df: pd.DataFrame,
    refinement_scores: np.ndarray,
    hard_k: int,
) -> tuple[np.ndarray, pd.DataFrame, str]:
    if hard_k <= 0 or len(refinement_X) == 0:
        return np.array([], dtype=int), pd.DataFrame(), "none"

    q70, q99 = np.quantile(refinement_scores, [0.70, 0.99])
    candidates = np.where((refinement_scores >= q70) & (refinement_scores <= q99))[0]
    band = "q70-q99"
    if len(candidates) < hard_k:
        q50 = np.quantile(refinement_scores, 0.50)
        candidates = np.where((refinement_scores >= q50) & (refinement_scores <= q99))[0]
        band = "q50-q99"
    if len(candidates) < hard_k:
        candidates = np.arange(len(refinement_scores))
        band = "all_available_warning"

    hard_k_used = min(hard_k, len(candidates))
    cand_X = refinement_X[candidates]
    cand_scores = refinement_scores[candidates]
    hardness_norm = _normalize(cand_scores)
    selected_local: list[int] = []
    selected_basis = seed_memory.copy()

    remaining = list(range(len(candidates)))
    for _ in range(hard_k_used):
        rem_X = cand_X[remaining]
        basis = selected_basis
        d2 = (
            np.sum(rem_X**2, axis=1, keepdims=True)
            + np.sum(basis**2, axis=1)[None, :]
            - 2 * rem_X @ basis.T
        )
        min_dist = np.sqrt(np.maximum(d2, 0.0)).min(axis=1)
        diversity_norm = _normalize(min_dist)
        utility = hardness_norm[remaining] + 0.5 * diversity_norm
        winner_pos = int(np.argmax(utility))
        winner = remaining.pop(winner_pos)
        selected_local.append(winner)
        selected_basis = np.concatenate([selected_basis, cand_X[winner : winner + 1]], axis=0)

    selected_refinement_idx = candidates[np.asarray(selected_local, dtype=int)]
    rows = refinement_df.iloc[selected_refinement_idx].copy().reset_index(drop=True)
    rows["hard_rank"] = np.arange(1, len(rows) + 1)
    rows["selection_band"] = band
    rows["refinement_score"] = refinement_scores[selected_refinement_idx]
    rows["hardness_norm"] = hardness_norm[np.asarray(selected_local, dtype=int)]
    return selected_refinement_idx, rows, band


class _WaveDataset(torch.utils.data.Dataset):
    def __init__(self, files: list[str], audio_length: int = 160000):
        self.files = files
        self.audio_length = audio_length

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        wave, sr = torchaudio.load(self.files[idx])
        wave = wave.mean(dim=0)
        if sr != 16000:
            wave = torchaudio.functional.resample(wave, sr, 16000)
        if wave.numel() < self.audio_length:
            wave = torch.nn.functional.pad(wave, (0, self.audio_length - wave.numel()))
        else:
            wave = wave[: self.audio_length]
        return wave


def _load_beats_model(pretrained_model_dir: str | Path, device: torch.device):
    from beats.BEATs import BEATs, BEATsConfig

    ckpt_path = Path(pretrained_model_dir) / "BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"BEATs checkpoint not found: {ckpt_path}")
    checkpoint = torch.load(str(ckpt_path), map_location=device)
    cfg = BEATsConfig(checkpoint["cfg"])
    model = BEATs(cfg)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def _cache_path(split: str, machine_type: str, machine_id: str, suffix: str = "") -> Path:
    root = TRAIN_CACHE_DIR if split == "train" else TEST_CACHE_DIR
    safe_id = f"{machine_type}_{machine_id}{suffix}"
    return root / f"{safe_id}.pkl"


def _extract_or_load(
    model,
    device: torch.device,
    split_df: pd.DataFrame,
    split: str,
    machine_type: str,
    machine_id: str,
    batch_size: int,
    suffix: str = "",
) -> tuple[np.ndarray, pd.DataFrame]:
    cache_path = _cache_path(split, machine_type, machine_id, suffix)
    files = split_df["file_path"].tolist()
    metadata = split_df[
        ["file_path", "dataset", "machine_type", "machine_id", "split", "label"]
    ].copy()
    metadata["backend"] = BACKEND
    metadata["layer"] = LAYER
    metadata["pooling"] = POOLING

    if cache_path.exists():
        with cache_path.open("rb") as f:
            payload = pickle.load(f)
        cached_meta = pd.DataFrame(payload["metadata"])
        if cached_meta["file_path"].tolist() == files:
            return np.asarray(payload["embeddings"], dtype=np.float32), cached_meta

    ds = _WaveDataset(files)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    batches = []
    for x in tqdm(loader, desc=f"| BEATs extraction | {split} | {machine_type}/{machine_id} |"):
        x = x.to(device)
        padding_mask = torch.zeros(x.shape, dtype=torch.bool, device=device)
        with torch.no_grad():
            _, _, attns = model.extract_features(x, padding_mask=padding_mask, need_weights=True, layer=11)
        bs = x.size(0)
        layers = [
            f_layer[0].transpose(0, 1).reshape(bs, 62, 8, -1).mean(1).cpu().unsqueeze(0)
            for f_layer in attns
        ][1:]
        layer_stack = torch.cat(layers, dim=0).flatten(2)
        batches.append(layer_stack[LAYER - 1].numpy())
    embeddings = np.concatenate(batches, axis=0).astype(np.float32)
    if embeddings.shape[1] != EMBEDDING_DIM:
        raise ValueError(f"Unexpected BEATs embedding dim: {embeddings.shape[1]}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump({"embeddings": embeddings, "metadata": metadata.to_dict("records")}, f)
    metadata.to_csv(cache_path.with_suffix(".metadata.csv"), index=False)
    return embeddings, metadata


def run_scout(
    dcase2020_root: str | Path,
    machine_types: list[str] | None = None,
    output_prefix: str = "dcase2020_toycar",
) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    index = build_file_index(dcase2020_root, machine_types=machine_types)
    index.to_csv(RESULTS_DIR / f"{output_prefix}_file_index.csv", index=False)
    warnings_list = sanity_check_index(index)

    merged = index.copy()
    if len(index):
        sample_paths = (
            index.groupby(["machine_type", "split", "label"], group_keys=False)
            .head(3)["file_path"]
            .tolist()
        )
        info = audio_info(sample_paths)
    else:
        info = pd.DataFrame(columns=["file_path", "sample_rate", "duration_sec"])

    train = merged[merged["split"] == "train"]
    test = merged[merged["split"] == "test"]
    scope = "all machines" if machine_types is None else ", ".join(machine_types)
    lines = [
        f"# DCASE2020 {scope} Scout",
        "",
        f"- Requested root: `{dcase2020_root}`",
        f"- Resolved roots: `{', '.join(sorted(merged['resolved_root'].dropna().unique().tolist())) if len(merged) else 'none'}`",
        f"- Root resolution: `{merged['root_resolution'].iloc[0] if len(merged) else 'missing'}`",
        f"- Train normal files: {len(train[train['label'] == 'normal'])}",
        f"- Test normal files: {len(test[test['label'] == 'normal'])}",
        f"- Test anomaly files: {len(test[test['label'] == 'anomaly'])}",
        f"- Train anomaly-labelled files found: {len(train[train['label'] == 'anomaly'])}",
        f"- Machine groups found: {', '.join([f'{m}/{i}' for m, i in machine_groups(merged)]) if len(merged) else 'none'}",
        f"- Sample rates: {sorted(info['sample_rate'].dropna().astype(int).unique().tolist()) if len(info) else []}",
        f"- Clip durations: {sorted(np.round(info['duration_sec'].dropna().unique(), 4).tolist())[:12] if len(info) else []}",
        f"- Label sources: {merged['label_source'].value_counts().to_dict() if len(merged) else {}}",
        "",
        "## File Path Patterns",
    ]
    for pattern in summarize_patterns(merged["file_path"].tolist() if len(merged) else []):
        lines.append(f"- `{pattern}`")
    lines.extend(["", "## Sanity Checks"])
    if warnings_list:
        for warning in warnings_list:
            lines.append(f"- WARNING: {warning}")
    else:
        lines.append("- PASS: training split contains only normal clips.")
        lines.append("- PASS: test split contains normal and anomaly clips.")
        lines.append("- PASS: each machine ID has train normals and labelled test clips.")

    per_id = (
        merged.groupby(["machine_type", "machine_id", "split", "label"])
        .size()
        .reset_index(name="count")
        .to_string(index=False)
        if len(merged)
        else "No files found."
    )
    lines.extend(["", "## Counts By ID", "", "```", per_id, "```", ""])
    (RESULTS_DIR / f"{output_prefix}_scout.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:14]))
    return index


def _threshold_rows(
    base_row: dict,
    calibration_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
) -> list[dict]:
    if len(calibration_scores) == 0:
        return []
    rows = []
    normal_mask = y_test == 0
    anomaly_mask = y_test == 1
    for alpha in ALPHAS:
        threshold = float(np.quantile(calibration_scores, 1 - alpha))
        pred = test_scores > threshold
        fp = int(np.sum(pred & normal_mask))
        tp = int(np.sum(pred & anomaly_mask))
        positives = int(np.sum(pred))
        test_fpr = fp / max(1, int(np.sum(normal_mask)))
        recall = tp / max(1, int(np.sum(anomaly_mask)))
        precision = tp / positives if positives else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                **{k: base_row[k] for k in ["dataset", "machine_type", "machine_id", "variant"]},
                "alpha": alpha,
                "threshold": threshold,
                "test_FPR": test_fpr,
                "test_recall": recall,
                "test_precision": precision,
                "test_F1": f1,
            }
        )
    return rows


def _make_metric_row(
    machine_type: str,
    machine_id: str,
    variant: str,
    seed_count: int | None,
    hard_k: int,
    train_total: int,
    seed_n: int,
    refinement_n: int,
    calibration_n: int,
    hard_added: int,
    memory_n: int,
    y_test: np.ndarray,
    scores: np.ndarray,
) -> dict:
    row = {
        "dataset": "dcase2020",
        "machine_type": machine_type,
        "machine_id": machine_id,
        "variant": variant,
        "oracle_ablation": False,
        "seed_count": seed_count if seed_count is not None else "all",
        "hard_K": hard_k,
        "num_train_normals_total": train_total,
        "num_seed_normals": seed_n,
        "num_refinement_normals": refinement_n,
        "num_calibration_normals": calibration_n,
        "num_hard_normals_added": hard_added,
        "num_memory_vectors": memory_n,
        "embedding_dim": EMBEDDING_DIM,
    }
    row.update(_safe_ranking_metrics(y_test, scores))
    return row


def _evaluate_one_id(
    model,
    device: torch.device,
    index: pd.DataFrame,
    machine_type: str,
    machine_id: str,
    seed: int,
    batch_size: int,
    limits: RunLimits,
) -> tuple[list[dict], list[dict], list[pd.DataFrame], dict]:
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
    if limits.max_test is not None:
        rng = np.random.default_rng(seed)
        normal_idx = np.where(test_df["label"].to_numpy() == "normal")[0]
        anomaly_idx = np.where(test_df["label"].to_numpy() == "anomaly")[0]
        half = max(1, limits.max_test // 2)
        chosen = np.concatenate([
            rng.permutation(normal_idx)[:half],
            rng.permutation(anomaly_idx)[: max(1, limits.max_test - half)],
        ])
        test_df = test_df.iloc[np.sort(chosen)].reset_index(drop=True)

    X_train, _ = _extract_or_load(model, device, train_df, "train", machine_type, machine_id, batch_size, limits.cache_suffix)
    X_test, _ = _extract_or_load(model, device, test_df, "test", machine_type, machine_id, batch_size, limits.cache_suffix)
    y_test = _label_to_int(test_df["label"])

    rows: list[dict] = []
    threshold_rows: list[dict] = []
    selected_frames: list[pd.DataFrame] = []

    full_scores = _knn1_scores(X_train, X_test, device)
    full_row = _make_metric_row(
        machine_type,
        machine_id,
        "full_train_knn",
        None,
        0,
        len(X_train),
        len(X_train),
        0,
        0,
        0,
        len(X_train),
        y_test,
        full_scores,
    )
    rows.append(full_row)

    smoke_info: dict = {
        "machine_id": machine_id,
        "machine_type": machine_type,
        "train_normal_count": len(train_df),
        "test_normal_count": int(np.sum(y_test == 0)),
        "test_anomaly_count": int(np.sum(y_test == 1)),
    }

    for seed_count in limits.seed_counts:
        seed_idx, refinement_idx, calibration_idx = _deterministic_split(len(X_train), seed_count, seed)
        refinement_idx = _cap_indices(refinement_idx, limits.max_refinement)
        calibration_idx = _cap_indices(calibration_idx, limits.max_calibration)
        seed_memory = X_train[seed_idx]
        refinement_X = X_train[refinement_idx]
        calibration_X = X_train[calibration_idx]
        calibration_scores = (
            _knn1_scores(seed_memory, calibration_X, device) if len(calibration_X) else np.array([], dtype=float)
        )

        seed_scores = _knn1_scores(seed_memory, X_test, device)
        seed_row = _make_metric_row(
            machine_type,
            machine_id,
            f"seed{seed_count}_knn",
            seed_count,
            0,
            len(X_train),
            len(seed_memory),
            len(refinement_X),
            len(calibration_X),
            0,
            len(seed_memory),
            y_test,
            seed_scores,
        )
        rows.append(seed_row)
        threshold_rows.extend(_threshold_rows(seed_row, calibration_scores, y_test, seed_scores))

        hard_ks = (limits.hard_smoke_k,) if limits.hard_smoke_k is not None else limits.hard_ks
        if len(refinement_X):
            refinement_scores = _knn1_scores(seed_memory, refinement_X, device)
        else:
            refinement_scores = np.array([], dtype=float)

        for hard_k in hard_ks:
            selected_refinement_idx, selected_df, band = _select_hard_normals(
                seed_memory,
                refinement_X,
                train_df.iloc[refinement_idx].reset_index(drop=True),
                refinement_scores,
                int(hard_k),
            )
            hard_X = refinement_X[selected_refinement_idx] if len(selected_refinement_idx) else np.empty((0, EMBEDDING_DIM))
            memory = np.concatenate([seed_memory, hard_X], axis=0)
            hard_scores = _knn1_scores(memory, X_test, device)
            variant = f"seed{seed_count}_hard{hard_k}"
            hard_row = _make_metric_row(
                machine_type,
                machine_id,
                variant,
                seed_count,
                int(hard_k),
                len(X_train),
                len(seed_memory),
                len(refinement_X),
                len(calibration_X),
                len(hard_X),
                len(memory),
                y_test,
                hard_scores,
            )
            rows.append(hard_row)
            threshold_rows.extend(_threshold_rows(hard_row, calibration_scores, y_test, hard_scores))
            if len(selected_df):
                selected_df["variant"] = variant
                selected_df["seed_count"] = seed_count
                selected_df["hard_K"] = int(hard_k)
                selected_df["selection_warning"] = band == "all_available_warning"
                selected_frames.append(selected_df)

            if seed_count == 10:
                smoke_info.update(
                    {
                        "seed_memory_size": len(seed_memory),
                        "refinement_pool_size": len(refinement_X),
                        "calibration_pool_size": len(calibration_X),
                        "hard_normals_added": len(hard_X),
                        "AUC": hard_row["AUC"],
                        "pAUC": hard_row["pAUC"],
                        "Recall@5%FPR": hard_row["Recall@5%FPR"],
                    }
                )
                alpha05 = [r for r in threshold_rows if r["variant"] == variant and abs(r["alpha"] - 0.05) < 1e-12]
                if alpha05:
                    smoke_info["threshold_alpha_0.05"] = alpha05[-1]

    return rows, threshold_rows, selected_frames, smoke_info


def _write_summary(metrics: pd.DataFrame, output_prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric = [
        "AUC",
        "pAUC",
        "Recall@1%FPR",
        "Recall@5%FPR",
        "num_memory_vectors",
        "num_hard_normals_added",
    ]
    per_machine = metrics.groupby(["machine_type", "variant"], as_index=False)[numeric].mean(numeric_only=True)
    overall = metrics.groupby("variant", as_index=False)[numeric].mean(numeric_only=True)
    per_machine.to_csv(RESULTS_DIR / f"{output_prefix}_summary_by_machine.csv", index=False)
    overall.to_csv(RESULTS_DIR / f"{output_prefix}_summary.csv", index=False)
    return per_machine, overall


def _reference_summary(dcase2020_summary: pd.DataFrame, machine_scope: str, output_prefix: str) -> pd.DataFrame:
    rows = []
    for _, row in dcase2020_summary.iterrows():
        rows.append(
            {
                "dataset": "dcase2020",
                "machine_scope": machine_scope,
                "variant": row["variant"],
                "oracle_ablation": False,
                "AUC": row["AUC"],
                "pAUC": row["pAUC"],
                "Recall@1%FPR": row["Recall@1%FPR"],
                "Recall@5%FPR": row["Recall@5%FPR"],
                "memory_vectors": row["num_memory_vectors"],
                "notes": "Single-domain normal-training ASD; contextual, not leaderboard-equivalent to DCASE2023.",
            }
        )

    ref_candidates = [
        PROJECT_ROOT / "results" / "all_machines_layer_sweep_refined_layer3_6.csv",
        PROJECT_ROOT / "results_old" / "all_machines_layer_sweep_refined_layer3_6.csv",
    ]
    ref_path = next((p for p in ref_candidates if p.exists()), None)
    if ref_path is not None:
        ref = pd.read_csv(ref_path)
        picks = [
            ("DCASE2023 baseline full 990 source + 10 target", ref[(ref["layer"] == 4) & (ref["variant"] == "baseline_full")]),
            (
                "DCASE2023 refined layer4 source100 hard40 mix1",
                ref[(ref["layer"] == 4) & (ref["source_count_used"] == 100) & (ref["hard_K_used"] == 40) & (ref["mix_Ks"] == 1)],
            ),
        ]
        for variant, df in picks:
            if len(df):
                rows.append(
                    {
                        "dataset": "dcase2023",
                        "machine_scope": "all eval machines",
                        "variant": variant,
                        "oracle_ablation": bool(df["oracle_ablation"].iloc[0]),
                        "AUC": float(df["AUC"].mean()),
                        "pAUC": float(df["pAUC"].mean()),
                        "Recall@1%FPR": float(df["Recall@1%FPR"].mean()),
                        "Recall@5%FPR": float(df["Recall@5%FPR"].mean()),
                        "memory_vectors": float(df["num_memory_vectors"].mean()),
                        "notes": "DCASE2023 is first-shot source/target ASD; comparison is contextual, not leaderboard-equivalent.",
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / f"{output_prefix}_vs_dcase2023_reference_summary.csv", index=False)
    return out


def run_beats_hardnormals(
    dcase2020_root: str | Path,
    pretrained_model_dir: str | Path,
    seed: int = 0,
    batch_size: int = 32,
    smoke_test: bool = False,
    machine_types: list[str] | None = None,
    output_prefix: str = "dcase2020_toycar",
) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    index = build_file_index(dcase2020_root, machine_types=machine_types)
    warnings_list = sanity_check_index(index)
    for warning in warnings_list:
        warnings.warn(warning)
    if index.empty:
        raise RuntimeError("No DCASE2020 files found.")

    groups = []
    skipped_groups = []
    for machine_type, machine_id in machine_groups(index):
        has_train = len(
            index[
                (index["machine_type"] == machine_type)
                & (index["machine_id"] == machine_id)
                & (index["split"] == "train")
                & (index["label"] == "normal")
            ]
        )
        has_test = len(
            index[
                (index["machine_type"] == machine_type)
                & (index["machine_id"] == machine_id)
                & (index["split"] == "test")
                & (index["label"].isin(["normal", "anomaly"]))
            ]
        )
        if has_train and has_test:
            groups.append((machine_type, machine_id))
        else:
            skipped_groups.append((machine_type, machine_id, has_train, has_test))
    if skipped_groups:
        print("Skipping groups without both train normals and labelled test clips:")
        for machine_type, machine_id, has_train, has_test in skipped_groups:
            print(f"- {machine_type}/{machine_id}: train_normals={has_train}, labelled_test={has_test}")
    if not groups:
        raise RuntimeError("No DCASE2020 machine-ID groups have both train normals and labelled test clips.")
    if smoke_test:
        groups = [groups[0]]
        limits = RunLimits(
            groups=groups,
            seed_counts=(10,),
            hard_ks=(2,),
            max_refinement=20,
            max_calibration=20,
            max_test=40,
            hard_smoke_k=2,
            cache_suffix="_smoke",
        )
    else:
        limits = RunLimits(groups=groups)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scope = "all machines" if machine_types is None else ", ".join(machine_types)
    print(f"DCASE2020 {scope} BEATs device: {device}")
    model = _load_beats_model(pretrained_model_dir, device)

    metric_rows: list[dict] = []
    threshold_rows: list[dict] = []
    selected_frames: list[pd.DataFrame] = []
    smoke_info = None

    for machine_type, machine_id in groups:
        rows, th_rows, hard_frames, info = _evaluate_one_id(
            model,
            device,
            index,
            machine_type,
            machine_id,
            seed,
            batch_size,
            limits,
        )
        metric_rows.extend(rows)
        threshold_rows.extend(th_rows)
        selected_frames.extend(hard_frames)
        if smoke_info is None:
            smoke_info = info

    metrics = pd.DataFrame(metric_rows)
    thresholds = pd.DataFrame(threshold_rows)
    selected = pd.concat(selected_frames, ignore_index=True) if selected_frames else pd.DataFrame()

    if smoke_test:
        print(f"\nDCASE2020 {scope} smoke test")
        print(f"Machine used: {smoke_info['machine_type']}/{smoke_info['machine_id']}")
        print(f"train normal count: {smoke_info['train_normal_count']}")
        print(f"test normal count: {smoke_info['test_normal_count']}")
        print(f"test anomaly count: {smoke_info['test_anomaly_count']}")
        print(f"seed memory size: {smoke_info.get('seed_memory_size')}")
        print(f"refinement pool size: {smoke_info.get('refinement_pool_size')}")
        print(f"calibration pool size: {smoke_info.get('calibration_pool_size')}")
        print(f"hard normals added: {smoke_info.get('hard_normals_added')}")
        print(f"AUC / pAUC: {smoke_info.get('AUC')} / {smoke_info.get('pAUC')}")
        print(f"Recall@5%FPR: {smoke_info.get('Recall@5%FPR')}")
        print(f"threshold alpha=0.05 result: {smoke_info.get('threshold_alpha_0.05')}")
    else:
        metrics.to_csv(RESULTS_DIR / f"{output_prefix}_beats_baseline_hardnormals.csv", index=False)
        thresholds.to_csv(RESULTS_DIR / f"{output_prefix}_thresholds.csv", index=False)
        selected.to_csv(RESULTS_DIR / f"{output_prefix}_selected_hard_normals.csv", index=False)
        per_machine, overall = _write_summary(metrics, output_prefix)
        _reference_summary(overall, scope, output_prefix)
        print("\nPer-machine means:")
        print(per_machine[["machine_type", "variant", "AUC", "pAUC", "Recall@5%FPR"]].to_string(index=False))
        print("\nOverall means:")
        print(overall[["variant", "AUC", "pAUC", "Recall@5%FPR"]].to_string(index=False))

    return metrics
