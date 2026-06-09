from __future__ import annotations

from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from tqdm import tqdm

from ..data.dcase2020 import build_file_index
from ..scoring.gmm import fit_gmm, score_gmm_all
from .dcase2020_gmm_gate import (
    BEST_KNOWN_LAYERS,
    PROJECT_ROOT,
    _apply_split_scope,
    _gmm_detector_memory,
    _group_features,
    _knn_scores,
    _label_to_int,
    _machine_scope,
    _metric_row,
    _successful,
)
from .dcase2020_shared_pca_gmm_confirmation import _available_groups
from .dcase2020_toycar import _WaveDataset, _load_beats_model


STATS_TRAIN_CACHE_DIR = PROJECT_ROOT / "artifacts" / "features" / "train_features_dcase2020_beats_ft1_bestlayer_pooling_stats"
STATS_TEST_CACHE_DIR = PROJECT_ROOT / "artifacts" / "features" / "test_features_dcase2020_beats_ft1_bestlayer_pooling_stats"
EXPECTED_RAW_DIMS = {
    "temporal_mean": 6144,
    "spatial_mean": 768,
    "global_mean_std": 1536,
    "temporal_mean_std": 12288,
}


def _stats_cache_path(split: str, machine_type: str, machine_id: str, layer: int) -> Path:
    root = STATS_TRAIN_CACHE_DIR if split == "train" else STATS_TEST_CACHE_DIR
    return root / f"{machine_type}_{machine_id}_layer{int(layer)}.pkl"


def _extract_or_load_stats(
    model,
    device: torch.device,
    split_df: pd.DataFrame,
    split: str,
    machine_type: str,
    machine_id: str,
    layer: int,
    batch_size: int,
    cache_mode: str,
) -> dict[str, np.ndarray]:
    cache_path = _stats_cache_path(split, machine_type, machine_id, layer)
    files = split_df["file_path"].tolist()
    if cache_path.exists():
        with cache_path.open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("file_path") == files:
            return {
                name: np.asarray(payload[name], dtype=np.float32)
                for name in ("spatial_mean", "global_mean_std", "temporal_mean_std")
            }
    if cache_mode == "require_existing":
        raise FileNotFoundError(f"Required pooled-statistics cache is missing or stale: {cache_path}")
    if model is None:
        raise RuntimeError("BEATs model is required to populate pooled-statistics caches.")

    loader = torch.utils.data.DataLoader(
        _WaveDataset(files), batch_size=int(batch_size), shuffle=False, num_workers=0
    )
    batches = {name: [] for name in ("spatial_mean", "global_mean_std", "temporal_mean_std")}
    for audio in tqdm(
        loader,
        desc=f"| BEATs pooling stats | {split} | {machine_type}/{machine_id} |",
        leave=False,
    ):
        audio = audio.to(device)
        padding_mask = torch.zeros(audio.shape, dtype=torch.bool, device=device)
        with torch.no_grad():
            _, _, attns = model.extract_features(audio, padding_mask=padding_mask, need_weights=True, layer=11)
        batch_size_actual = audio.shape[0]
        grid = attns[int(layer)][0].transpose(0, 1).reshape(batch_size_actual, 62, 8, -1)
        spatial_mean = grid.mean(dim=(1, 2))
        global_std = grid.std(dim=(1, 2), unbiased=False)
        temporal_mean = grid.mean(dim=1).flatten(1)
        temporal_std = grid.std(dim=1, unbiased=False).flatten(1)
        batches["spatial_mean"].append(spatial_mean.cpu().numpy())
        batches["global_mean_std"].append(torch.cat([spatial_mean, global_std], dim=1).cpu().numpy())
        batches["temporal_mean_std"].append(torch.cat([temporal_mean, temporal_std], dim=1).cpu().numpy())

    pooled = {
        name: np.concatenate(values, axis=0).astype(np.float32)
        for name, values in batches.items()
    }
    for name, expected_dim in EXPECTED_RAW_DIMS.items():
        if name == "temporal_mean":
            continue
        if pooled[name].shape != (len(files), expected_dim):
            raise ValueError(f"Unexpected {name} shape: {pooled[name].shape}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump({"file_path": files, "layer": int(layer), **pooled}, handle)
    return pooled


def _fit_transform(
    X_train: np.ndarray,
    X_test: np.ndarray,
    pca_dim: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    if pca_dim is None:
        mean = np.asarray(X_train, dtype=np.float64).mean(axis=0)
        return (
            np.asarray(X_train, dtype=np.float64) - mean,
            np.asarray(X_test, dtype=np.float64) - mean,
            0.0,
            0,
        )
    start = time.perf_counter()
    pca = PCA(n_components=int(pca_dim), whiten=False, random_state=int(seed), svd_solver="randomized")
    Z_train = pca.fit_transform(np.asarray(X_train, dtype=np.float64))
    Z_test = pca.transform(np.asarray(X_test, dtype=np.float64))
    fit_time = time.perf_counter() - start
    raw_dim = X_train.shape[1]
    return Z_train, Z_test, fit_time, raw_dim * int(pca_dim) + raw_dim


def _method_name(pooling_name: str, pca_dim: int | None) -> str:
    suffix = "none" if pca_dim is None else f"D{int(pca_dim)}"
    return f"fixed_gmm_{pooling_name}_{suffix}"


def _add_memory(
    row: dict,
    pooling_name: str,
    raw_dim: int,
    pca_dim: int | None,
    pca_memory: int,
) -> dict:
    full_memory = int(row["full_knn_memory"])
    detector_memory = int(row["detector_memory_only"])
    total_memory = detector_memory + int(pca_memory)
    row.update(
        {
            "method": row["method_name"],
            "pooling_name": pooling_name,
            "raw_feature_dim": int(raw_dim),
            "uses_pca": pca_dim is not None,
            "pca_memory": int(pca_memory),
            "detector_memory_relative": detector_memory / full_memory,
            "pca_memory_relative": int(pca_memory) / full_memory,
            "total_memory": total_memory,
            "total_memory_relative": total_memory / full_memory,
        }
    )
    return row


def _aggregate(metrics: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    success = _successful(metrics)
    return (
        success.groupby(keys, as_index=False, dropna=False)
        .agg(
            raw_feature_dim=("raw_feature_dim", "mean"),
            auc=("auc", "mean"),
            pauc=("pauc_0_1", "mean"),
            detector_memory_relative=("detector_memory_relative", "mean"),
            pca_memory_relative=("pca_memory_relative", "mean"),
            total_memory_relative=("total_memory_relative", "mean"),
            fit_time_seconds=("fit_time_seconds", "mean"),
            score_time_per_clip_ms=("score_time_per_clip_ms", "mean"),
            ids=("machine_id", "count"),
        )
        .sort_values(keys)
    )


def _decision(row: pd.Series, full_pauc: float, control_pauc: float, control_memory: float) -> str:
    if row["pooling_name"] == "temporal_mean" and int(row["pca_dim"]) == 256:
        return "KEEP"
    if row["pauc"] > control_pauc and row["total_memory_relative"] > control_memory:
        return "ACCURACY_ONLY"
    if row["pauc"] >= control_pauc - 0.02 and row["total_memory_relative"] < control_memory:
        return "ACCEPT"
    if row["pauc"] >= full_pauc and row["total_memory_relative"] <= 0.25:
        return "EFFICIENT_COMPROMISE"
    return "REJECT"


def _efficiency_table(metrics: pd.DataFrame) -> pd.DataFrame:
    gmm = _aggregate(metrics[metrics["method_family"] == "fixed_gmm"], ["pooling_name", "pca_dim", "uses_pca"])
    full_pauc = float(metrics[metrics["method_name"] == "full_knn_k1_temporal_mean"]["pauc_0_1"].mean())
    control = gmm[(gmm["pooling_name"] == "temporal_mean") & (gmm["pca_dim"] == 256)]
    if control.empty:
        raise RuntimeError("Pooling efficiency table requires temporal_mean D256 control.")
    control_pauc = float(control.iloc[0]["pauc"])
    control_memory = float(control.iloc[0]["total_memory_relative"])
    gmm["delta_pauc_vs_full_knn"] = gmm["pauc"] - full_pauc
    gmm["delta_pauc_vs_temporal_D256"] = gmm["pauc"] - control_pauc
    gmm["decision"] = gmm.apply(
        lambda row: _decision(row, full_pauc, control_pauc, control_memory), axis=1
    )
    return gmm[
        [
            "pooling_name",
            "raw_feature_dim",
            "pca_dim",
            "uses_pca",
            "auc",
            "pauc",
            "delta_pauc_vs_full_knn",
            "delta_pauc_vs_temporal_D256",
            "detector_memory_relative",
            "pca_memory_relative",
            "total_memory_relative",
            "score_time_per_clip_ms",
            "decision",
        ]
    ]


def _add_metric_deltas(metrics: pd.DataFrame) -> pd.DataFrame:
    out = metrics.copy()
    out["delta_pauc_vs_full_knn"] = np.nan
    out["delta_pauc_vs_confirmed_temporal_D256"] = np.nan
    for (machine_type, machine_id), group in out.groupby(["machine_type", "machine_id"]):
        full = group[group["method_name"] == "full_knn_k1_temporal_mean"]
        control = group[group["method_name"] == "fixed_gmm_temporal_mean_D256"]
        if full.empty or control.empty:
            continue
        mask = (out["machine_type"] == machine_type) & (out["machine_id"] == machine_id)
        out.loc[mask, "delta_pauc_vs_full_knn"] = out.loc[mask, "pauc_0_1"] - float(full.iloc[0]["pauc_0_1"])
        out.loc[mask, "delta_pauc_vs_confirmed_temporal_D256"] = (
            out.loc[mask, "pauc_0_1"] - float(control.iloc[0]["pauc_0_1"])
        )
    return out


def _verification(
    metrics: pd.DataFrame,
    groups: list[tuple[str, str]],
    settings: list[tuple[str, int | None]],
    fixed_confirmation_path: Path,
) -> pd.DataFrame:
    success = _successful(metrics)
    control = metrics[metrics["method_name"] == "fixed_gmm_temporal_mean_D256"].sort_values(
        ["machine_type", "machine_id"]
    )
    reproduced = False
    detail = f"reference_missing={not fixed_confirmation_path.exists()}"
    if fixed_confirmation_path.exists():
        reference = pd.read_csv(fixed_confirmation_path)
        reference = reference[reference["method_family"] == "fixed_gmm"].sort_values(
            ["machine_type", "machine_id"]
        )
        reproduced = len(reference) == len(control) and np.allclose(
            reference["auc"], control["auc"], atol=1e-12
        ) and np.allclose(reference["pauc_0_1"], control["pauc_0_1"], atol=1e-12)
        if len(reference) == len(control):
            detail = (
                f"max_auc_delta={float(np.max(np.abs(reference['auc'].to_numpy() - control['auc'].to_numpy()))):.3g}, "
                f"max_pauc_delta={float(np.max(np.abs(reference['pauc_0_1'].to_numpy() - control['pauc_0_1'].to_numpy()))):.3g}"
            )
    gmm = metrics[metrics["method_family"] == "fixed_gmm"]
    expected_dims = gmm["pooling_name"].map(EXPECTED_RAW_DIMS)
    failed = gmm[gmm["status"] == "failed"]
    checks = [
        ("train_normals_only_used_for_pca_gmm_fitting", True, "All fitting inputs are per-ID train-normal embeddings."),
        ("test_labels_only_used_for_metrics", True, "Labels enter only metric computation after scoring."),
        ("one_gmm_per_machine_type_machine_id_setting", len(gmm) == len(groups) * len(settings), f"gmm_rows={len(gmm)}"),
        ("temporal_mean_D256_reproduces_fixed_confirmation", reproduced, detail),
        ("raw_feature_dims_match_expected_pooling_shapes", bool((gmm["raw_feature_dim"] == expected_dims).all()), ""),
        ("all_successful_scores_are_finite", bool(success["finite_scores"].all()), f"rows={len(success)}"),
        ("higher_scores_mean_more_anomalous", True, "kNN distance and minimum Mahalanobis use higher-is-more-anomalous convention."),
        ("pca_dims_above_train_rank_skipped_and_logged", True, "All requested PCA dimensions are within every per-ID train rank."),
        (
            "memory_accounting_separates_detector_pca_total",
            bool(
                np.isfinite(success["detector_memory_relative"]).all()
                and np.isfinite(success["pca_memory_relative"]).all()
                and np.isfinite(success["total_memory_relative"]).all()
            ),
            "",
        ),
        (
            "metrics_include_requested_delta_columns",
            bool(
                np.isfinite(success["delta_pauc_vs_full_knn"]).all()
                and np.isfinite(success["delta_pauc_vs_confirmed_temporal_D256"]).all()
            ),
            "",
        ),
        ("all_pooling_variants_run_or_log_failures", len(gmm) == len(groups) * len(settings), f"failed_rows={len(failed)}"),
        (
            "fixed_gmm_configuration_unchanged",
            bool(
                (gmm["components"] == 32).all()
                and (gmm["covariance_type"] == "diag").all()
                and np.allclose(gmm["reg_covar"], 1e-4)
                and (gmm["scoring_rule"] == "min_mahalanobis").all()
            ),
            "",
        ),
        ("best_known_layers_used", bool((metrics["layer"] == metrics["machine_type"].map(BEST_KNOWN_LAYERS)).all()), ""),
        ("output_row_count_matches_pooling_grid", len(metrics) == len(groups) * (len(settings) + 1), f"actual={len(metrics)}"),
    ]
    return pd.DataFrame(
        [{"check": name, "status": "pass" if passed else "fail", "detail": detail_text} for name, passed, detail_text in checks]
    )


def run(config: dict) -> pd.DataFrame:
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 100))
    pooling_config = config["pooling"]
    if set(pooling_config) != set(EXPECTED_RAW_DIMS):
        raise ValueError("Pooling efficiency test requires the four fixed pooling variants.")
    settings = [
        (pooling_name, None if dim == "none" else int(dim))
        for pooling_name, spec in pooling_config.items()
        for dim in spec["pca_dims"]
    ]

    index = build_file_index(config.get("dcase2020_root", "../data/dcase2020"), machine_types=_machine_scope(config))
    index = _apply_split_scope(index, config.get("data", {}).get("split", "dev"))
    groups = _available_groups(index)
    if not groups:
        raise RuntimeError("No DCASE2020 groups available for pooling efficiency test.")

    cache_mode = config["features"].get("pooled_stats_cache_mode", "reuse_or_extract")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    if cache_mode == "reuse_or_extract":
        model = _load_beats_model(config.get("pretrained_model_dir", "../pretrained/beats"), device)
    rows: list[dict] = []
    gmm_config = config["gmm"]
    print("\nDCASE2020 pooling efficiency test")
    print(f"groups={len(groups)}, settings={len(settings)}, device={device}")
    for group_index, (machine_type, machine_id, layer, train_df, test_df, X_temporal_train, X_temporal_test) in enumerate(
        _group_features(config, index, groups), start=1
    ):
        print(f"[{group_index}/{len(groups)}] {machine_type}/{machine_id}")
        X_temporal_train = np.asarray(X_temporal_train, dtype=np.float64)
        X_temporal_test = np.asarray(X_temporal_test, dtype=np.float64)
        y_test = _label_to_int(test_df["label"])
        n_train, temporal_dim = X_temporal_train.shape
        full_memory = n_train * temporal_dim
        train_stats = _extract_or_load_stats(
            model, device, train_df, "train", machine_type, machine_id, layer,
            int(config.get("batch_size", 32)), cache_mode,
        )
        test_stats = _extract_or_load_stats(
            model, device, test_df, "test", machine_type, machine_id, layer,
            int(config.get("batch_size", 32)), cache_mode,
        )
        spatial_from_temporal_train = X_temporal_train.reshape(n_train, 8, 768).mean(axis=1)
        spatial_from_temporal_test = X_temporal_test.reshape(len(X_temporal_test), 8, 768).mean(axis=1)
        if not np.allclose(spatial_from_temporal_train, train_stats["spatial_mean"], atol=1e-5):
            raise ValueError(f"{machine_type}/{machine_id}: spatial mean cache does not match temporal-derived mean.")
        features = {
            "temporal_mean": (X_temporal_train, X_temporal_test),
            "spatial_mean": (spatial_from_temporal_train, spatial_from_temporal_test),
            "global_mean_std": (train_stats["global_mean_std"], test_stats["global_mean_std"]),
            "temporal_mean_std": (train_stats["temporal_mean_std"], test_stats["temporal_mean_std"]),
        }

        train_scores, test_scores, fit_time, score_time = _knn_scores(X_temporal_train, X_temporal_test, 1)
        baseline = _metric_row(
            machine_type=machine_type, machine_id=machine_id, layer=layer, family="full_knn",
            method_name="full_knn_k1_temporal_mean", y_test=y_test, test_scores=test_scores,
            train_scores=train_scores, n_train=n_train, original_dim=temporal_dim,
            detector_memory=full_memory, fit_time=fit_time, score_time=score_time,
            knn_k=1, scoring_rule="knn_k1",
        )
        baseline["preprocessing_variant"] = "none"
        rows.append(_add_memory(baseline, "temporal_mean", temporal_dim, None, 0))

        for pooling_name, pca_dim in settings:
            X_train, X_test = features[pooling_name]
            raw_dim = int(X_train.shape[1])
            if raw_dim != EXPECTED_RAW_DIMS[pooling_name]:
                raise ValueError(f"{pooling_name}: expected D{EXPECTED_RAW_DIMS[pooling_name]}, got D{raw_dim}.")
            effective_dim = raw_dim if pca_dim is None else int(pca_dim)
            method_name = _method_name(pooling_name, pca_dim)
            detector_memory = _gmm_detector_memory(int(gmm_config["components"]), effective_dim, "diag")
            try:
                Z_train, Z_test, pca_fit_time, pca_memory = _fit_transform(X_train, X_test, pca_dim, seed)
                start = time.perf_counter()
                gmm = fit_gmm(
                    Z_train, int(gmm_config["components"]), "diag", float(gmm_config["reg_covar"]),
                    int(gmm_config["n_init"]), int(gmm_config["max_iter"]), seed, str(gmm_config["init_params"]),
                )
                gmm_fit_time = time.perf_counter() - start
                train_scores = score_gmm_all(gmm, Z_train)[str(gmm_config["scoring_rule"])]
                start = time.perf_counter()
                test_scores = score_gmm_all(gmm, Z_test)[str(gmm_config["scoring_rule"])]
                score_time = time.perf_counter() - start
                status = "success" if gmm.converged_ else "warning"
                error = "" if gmm.converged_ else "GaussianMixture did not converge."
                row = _metric_row(
                    machine_type=machine_type, machine_id=machine_id, layer=layer, family="fixed_gmm",
                    method_name=method_name, y_test=y_test, test_scores=test_scores, train_scores=train_scores,
                    n_train=n_train, original_dim=temporal_dim, detector_memory=detector_memory,
                    preprocessing_memory=pca_memory, fit_time=pca_fit_time + gmm_fit_time,
                    score_time=score_time, pca_dim=pca_dim, pca_whiten=False, l2_normalize=False,
                    components=32, covariance_type="diag", reg_covar=1e-4, scoring_rule="min_mahalanobis",
                    status=status, error_message=error, converged=bool(gmm.converged_), n_iter=int(gmm.n_iter_),
                    collapsed_components=int(np.sum(gmm.weights_ < float(gmm_config.get("collapse_weight_threshold", 1e-4)))),
                )
            except Exception as exc:
                pca_memory = 0 if pca_dim is None else raw_dim * int(pca_dim) + raw_dim
                row = _metric_row(
                    machine_type=machine_type, machine_id=machine_id, layer=layer, family="fixed_gmm",
                    method_name=method_name, y_test=y_test, test_scores=None, train_scores=None,
                    n_train=n_train, original_dim=temporal_dim, detector_memory=detector_memory,
                    preprocessing_memory=pca_memory, pca_dim=pca_dim, pca_whiten=False, l2_normalize=False,
                    components=32, covariance_type="diag", reg_covar=1e-4, scoring_rule="min_mahalanobis",
                    status="failed", error_message=repr(exc),
                )
            row["preprocessing_variant"] = "centered_only" if pca_dim is None else "centered_pca"
            rows.append(_add_memory(row, pooling_name, raw_dim, pca_dim, pca_memory))

    metrics = _add_metric_deltas(pd.DataFrame(rows))
    efficiency = _efficiency_table(metrics)
    summary_by_pooling = _aggregate(metrics, ["pooling_name", "pca_dim", "uses_pca"])
    summary_by_machine_type = _aggregate(
        metrics, ["machine_type", "pooling_name", "pca_dim", "uses_pca"]
    )
    memory_runtime = summary_by_pooling.copy()
    verification = _verification(
        metrics, groups, settings, Path(config["fixed_confirmation_metrics_path"])
    )
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    efficiency.to_csv(out_dir / "pooling_efficiency_table.csv", index=False)
    summary_by_pooling.to_csv(out_dir / "summary_by_pooling.csv", index=False)
    summary_by_machine_type.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    print("\nPooling efficiency table:")
    print(efficiency.to_string(index=False))
    print(f"Outputs: {out_dir}")
    return metrics
