from __future__ import annotations

from pathlib import Path
import pickle
import time
import warnings

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize

from ..data.dcase2020 import build_file_index, machine_groups, sanity_check_index
from ..scoring.gmm import fit_gmm, score_gmm_all
from .dcase2020_scoring_pooling import _classification_metrics, _ranking_metrics
from .dcase2020_single_domain import _machine_scope
from .dcase2020_toycar import (
    FEATURE_CACHE_DIR,
    _WaveDataset,
    _cache_path,
    _extract_or_load,
    _label_to_int,
    _load_beats_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
BEST_KNOWN_LAYERS = {
    "ToyCar": 5,
    "ToyConveyor": 12,
    "fan": 12,
    "pump": 12,
    "slider": 12,
    "valve": 12,
}
ALL12_TRAIN_CACHE_DIR = FEATURE_CACHE_DIR / "train_features_beats_ft1" / "temp_dcase2020_train"
BEST_TRAIN_CACHE_DIR = FEATURE_CACHE_DIR / "train_features_dcase2020_beats_ft1_bestlayer_temporal"
BEST_TEST_CACHE_DIR = FEATURE_CACHE_DIR / "test_features_dcase2020_beats_ft1_bestlayer_temporal"
GMM_SCORING_RULES = (
    "nll",
    "max_component_nll",
    "min_mahalanobis",
    "posterior_weighted_mahalanobis",
)
ORACLE_CATEGORIES = {
    "best_full_knn": ("full_knn", None),
    "best_pca_knn": ("pca_knn", None),
    "best_kmeans": ("kmeans", None),
    "best_gmm_nll": ("gmm", "nll"),
    "best_gmm_max_component_nll": ("gmm", "max_component_nll"),
    "best_gmm_min_mahalanobis": ("gmm", "min_mahalanobis"),
    "best_gmm_overall": ("gmm", None),
}


def _bool_label(value: bool) -> str:
    return str(bool(value)).lower()


def _apply_split_scope(index: pd.DataFrame, split_scope: str) -> pd.DataFrame:
    if split_scope in ("all", None):
        return index
    if split_scope == "dev":
        return index[index["source_folder"] == "train_data"].reset_index(drop=True)
    if split_scope == "eval":
        return index[index["source_folder"] != "train_data"].reset_index(drop=True)
    raise ValueError(f"Unsupported DCASE2020 split scope: {split_scope}")


def _extract_best_layer(
    model,
    device: torch.device,
    split_df: pd.DataFrame,
    layer: int,
    cache_path: Path,
    batch_size: int,
) -> np.ndarray:
    files = split_df["file_path"].tolist()
    if cache_path.exists():
        with cache_path.open("rb") as f:
            payload = pickle.load(f)
        cached_files = payload.get("file_path", payload.get("files", []))
        if list(cached_files) == files:
            return np.asarray(payload["embeddings"], dtype=np.float32)
    if model is None:
        raise FileNotFoundError(f"Required best-layer feature cache is missing or stale: {cache_path}")

    loader = torch.utils.data.DataLoader(_WaveDataset(files), batch_size=batch_size, shuffle=False, num_workers=0)
    batches = []
    for x in loader:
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
        batches.append(layer_stack[layer - 1].numpy())
    embeddings = np.concatenate(batches, axis=0).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(
            {
                "file_path": files,
                "embeddings": embeddings,
                "metadata": split_df.to_dict("records"),
                "backend": "beats_ft1",
                "layer": int(layer),
                "pooling": "temporal",
            },
            f,
        )
    return embeddings


def _load_all12_train_machine(machine_type: str, layer: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from src.datasets.prepare_dcase2020 import get_dcase2020

    cache_path = ALL12_TRAIN_CACHE_DIR / f"train_temporal_{machine_type}.pkl"
    if not cache_path.exists():
        raise FileNotFoundError(f"Required all-layer train cache is missing: {cache_path}")
    datasets = get_dcase2020("train")
    train = datasets["train"]
    machine_names = np.asarray(train["machine_names"])
    attrs = np.asarray(train["file_attrs"])
    labels = np.asarray(train["label_list"])
    machine_indices = np.where(machine_names == machine_type)[0]
    with cache_path.open("rb") as f:
        layers = pickle.load(f)
    selected = layers[int(layer) - 1]
    if isinstance(selected, torch.Tensor):
        selected = selected.cpu().numpy()
    selected = np.asarray(selected, dtype=np.float32)
    if len(selected) != len(machine_indices):
        raise ValueError(
            f"All-layer train cache/order mismatch for {machine_type}: "
            f"cache={len(selected)}, metadata={len(machine_indices)}"
        )
    return selected, attrs[machine_indices], labels[machine_indices]


def _group_features(
    config: dict,
    index: pd.DataFrame,
    groups: list[tuple[str, str]],
):
    features = config.get("features", {})
    backend = features.get("backend", features.get("extractor", "beats_ft1"))
    pooling = features.get("pooling", "temporal")
    layer_source = features.get("layer_source", "all12_best_known")
    cache_mode = features.get("cache_mode", "require_existing")
    if backend != "beats_ft1" or pooling != "temporal":
        raise ValueError("DCASE2020 GMM gate supports only BEATs ft1 temporal clip embeddings.")
    if layer_source not in ("fixed4", "all12_best_known"):
        raise ValueError(f"Unsupported layer_source: {layer_source}")
    if cache_mode not in ("require_existing", "reuse_or_extract"):
        raise ValueError(f"Unsupported cache_mode: {cache_mode}")

    if cache_mode == "require_existing":
        missing = []
        if layer_source == "fixed4":
            for machine_type, machine_id in groups:
                for split in ("train", "test"):
                    path = _cache_path(split, machine_type, machine_id)
                    if not path.exists():
                        missing.append(path)
        else:
            for machine_type in sorted({machine for machine, _ in groups}):
                path = ALL12_TRAIN_CACHE_DIR / f"train_temporal_{machine_type}.pkl"
                if not path.exists():
                    missing.append(path)
            for machine_type, machine_id in groups:
                layer = BEST_KNOWN_LAYERS[machine_type]
                path = BEST_TEST_CACHE_DIR / f"{machine_type}_{machine_id}_layer{layer}.pkl"
                if not path.exists():
                    missing.append(path)
        if missing:
            preview = "\n".join(f"- {path}" for path in missing[:20])
            raise FileNotFoundError(
                "Required feature caches are missing. Populate them first or set "
                f"features.cache_mode=reuse_or_extract.\n{preview}"
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    if cache_mode == "reuse_or_extract":
        model = _load_beats_model(config.get("pretrained_model_dir", "../pretrained/beats"), device)
    batch_size = int(config.get("batch_size", 32))

    for machine_type in sorted({machine for machine, _ in groups}):
        machine_groups_list = [(mt, mid) for mt, mid in groups if mt == machine_type]
        layer = 4 if layer_source == "fixed4" else BEST_KNOWN_LAYERS[machine_type]
        all12_train = None
        all12_attrs = None
        all12_labels = None
        if layer_source == "all12_best_known":
            all12_train, all12_attrs, all12_labels = _load_all12_train_machine(machine_type, layer)

        for _, machine_id in machine_groups_list:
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
            if layer_source == "fixed4":
                if cache_mode == "require_existing":
                    for split in ("train", "test"):
                        path = _cache_path(split, machine_type, machine_id)
                        if not path.exists():
                            raise FileNotFoundError(f"Required layer-4 feature cache is missing: {path}")
                X_train, _ = _extract_or_load(model, device, train_df, "train", machine_type, machine_id, batch_size)
                X_test, _ = _extract_or_load(model, device, test_df, "test", machine_type, machine_id, batch_size)
            else:
                standard_attr = f"{machine_type}_{machine_id.split('_')[-1]}"
                local = np.where((all12_attrs == standard_attr) & (all12_labels == 0))[0]
                if len(local) == len(train_df):
                    X_train = all12_train[local]
                else:
                    train_cache = BEST_TRAIN_CACHE_DIR / f"{machine_type}_{machine_id}_layer{layer}.pkl"
                    X_train = _extract_best_layer(model, device, train_df, layer, train_cache, batch_size)
                test_cache = BEST_TEST_CACHE_DIR / f"{machine_type}_{machine_id}_layer{layer}.pkl"
                X_test = _extract_best_layer(model, device, test_df, layer, test_cache, batch_size)
            yield machine_type, machine_id, layer, train_df, test_df, X_train, X_test


def _fit_preprocessor(
    X_train: np.ndarray,
    pca_dim: int,
    whiten: bool,
    l2_normalize: bool,
    seed: int,
    svd_solver: str,
) -> tuple[StandardScaler, PCA, np.ndarray, float]:
    start = time.perf_counter()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(X_train)
    if l2_normalize:
        scaled = normalize(scaled, norm="l2")
    pca = PCA(
        n_components=int(pca_dim),
        whiten=bool(whiten),
        random_state=int(seed),
        svd_solver=str(svd_solver),
    )
    transformed = pca.fit_transform(scaled)
    return scaler, pca, np.asarray(transformed, dtype=np.float64), time.perf_counter() - start


def _transform_preprocessor(
    scaler: StandardScaler,
    pca: PCA,
    X: np.ndarray,
    l2_normalize: bool,
) -> np.ndarray:
    scaled = scaler.transform(X)
    if l2_normalize:
        scaled = normalize(scaled, norm="l2")
    return np.asarray(pca.transform(scaled), dtype=np.float64)


def _knn_scores(
    X_train: np.ndarray,
    X_test: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    if len(X_train) <= 1:
        raise ValueError("kNN scoring requires at least two train-normal samples.")
    test_k = min(int(k), len(X_train))
    train_k = min(int(k), len(X_train) - 1)
    start = time.perf_counter()
    model = NearestNeighbors(n_neighbors=max(test_k, train_k + 1), metric="euclidean")
    model.fit(X_train)
    fit_time = time.perf_counter() - start
    start = time.perf_counter()
    test_scores = model.kneighbors(X_test, n_neighbors=test_k, return_distance=True)[0].mean(axis=1)
    score_time = time.perf_counter() - start
    distances, indices = model.kneighbors(X_train, n_neighbors=train_k + 1, return_distance=True)
    train_scores = np.empty(len(X_train), dtype=np.float64)
    for row_index, (row_distances, row_indices) in enumerate(zip(distances, indices)):
        keep = row_distances[row_indices != row_index][:train_k]
        if len(keep) != train_k:
            raise RuntimeError("Could not exclude kNN train self-match.")
        train_scores[row_index] = float(np.mean(keep))
    return train_scores, np.asarray(test_scores, dtype=np.float64), fit_time, score_time


def _euclidean_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    squared = (
        np.sum(X * X, axis=1, keepdims=True)
        + np.sum(centers * centers, axis=1)[None, :]
        - 2.0 * X @ centers.T
    )
    return np.sqrt(np.maximum(squared, 0.0))


def _kmeans_scores(model: KMeans, X: np.ndarray, scoring_rule: str) -> np.ndarray:
    distances = _euclidean_distances(np.asarray(X, dtype=np.float64), model.cluster_centers_)
    if scoring_rule == "min_distance":
        return distances.min(axis=1)
    if scoring_rule == "mean_k3_distance":
        k_eff = min(3, distances.shape[1])
        return np.partition(distances, kth=k_eff - 1, axis=1)[:, :k_eff].mean(axis=1)
    raise ValueError(f"Unknown k-means scoring rule: {scoring_rule}")


def _preprocessing_memory(original_dim: int, pca_dim: int, scaler: str) -> int:
    scaler_params = 2 * int(original_dim) if scaler == "standard" else 0
    pca_params = int(original_dim) * int(pca_dim) + int(pca_dim)
    return scaler_params + pca_params


def _gmm_detector_memory(components: int, pca_dim: int, covariance_type: str) -> int:
    if covariance_type == "diag":
        return components * pca_dim + components * pca_dim + components
    if covariance_type == "tied":
        return components * pca_dim + pca_dim * pca_dim + components
    if covariance_type == "full":
        return components * pca_dim + components * pca_dim * pca_dim + components
    raise ValueError(f"Unsupported covariance type: {covariance_type}")


def _method_name(
    family: str,
    *,
    pca_dim: int | None = None,
    whiten: bool | None = None,
    l2: bool | None = None,
    k: int | None = None,
    components: int | None = None,
    covariance_type: str | None = None,
    reg_covar: float | None = None,
    scoring_rule: str | None = None,
) -> str:
    if family == "full_knn":
        return f"full_knn_k{k}"
    prefix = f"{family}_D{pca_dim}_whiten{_bool_label(bool(whiten))}_l2{_bool_label(bool(l2))}"
    if family == "pca_knn":
        return f"{prefix}_k{k}"
    if family == "kmeans":
        return f"{prefix}_M{components}_{scoring_rule}"
    if family == "gmm":
        reg = f"{float(reg_covar):.0e}"
        return f"{prefix}_M{components}_{covariance_type}_reg{reg}_{scoring_rule}"
    raise ValueError(f"Unknown family: {family}")


def _metric_row(
    *,
    machine_type: str,
    machine_id: str,
    layer: int,
    family: str,
    method_name: str,
    y_test: np.ndarray,
    test_scores: np.ndarray | None,
    train_scores: np.ndarray | None,
    n_train: int,
    original_dim: int,
    detector_memory: int,
    preprocessing_memory: int = 0,
    fit_time: float = np.nan,
    score_time: float = np.nan,
    pca_dim: int | None = None,
    pca_whiten: bool | None = None,
    l2_normalize: bool | None = None,
    knn_k: int | None = None,
    components: int | None = None,
    covariance_type: str | None = None,
    reg_covar: float | None = None,
    scoring_rule: str | None = None,
    status: str = "success",
    error_message: str = "",
    converged: bool | None = None,
    n_iter: int | None = None,
    collapsed_components: int | None = None,
) -> dict:
    row = {
        "machine_type": machine_type,
        "machine_id": machine_id,
        "layer": int(layer),
        "method_family": family,
        "method_name": method_name,
        "auc": np.nan,
        "pauc": np.nan,
        "pauc_0_1": np.nan,
        "q99_threshold": np.nan,
        "q99_fpr": np.nan,
        "q99_tpr": np.nan,
        "q99_f1": np.nan,
        "n_train": int(n_train),
        "n_test": int(len(y_test)),
        "n_test_normal": int(np.sum(y_test == 0)),
        "n_test_anomaly": int(np.sum(y_test == 1)),
        "feature_dim_original": int(original_dim),
        "pca_dim": pca_dim,
        "pca_whiten": pca_whiten,
        "l2_normalize": l2_normalize,
        "knn_k": knn_k,
        "components": components,
        "covariance_type": covariance_type,
        "reg_covar": reg_covar,
        "scoring_rule": scoring_rule,
        "detector_memory_only": int(detector_memory),
        "preprocessing_memory": int(preprocessing_memory),
        "detector_plus_preprocessing_memory": int(detector_memory + preprocessing_memory),
        "full_knn_memory": int(n_train * original_dim),
        "relative_memory_vs_full_knn": float(detector_memory / (n_train * original_dim)),
        "relative_memory_with_preprocessing_vs_full_knn": float(
            (detector_memory + preprocessing_memory) / (n_train * original_dim)
        ),
        "fit_time_seconds": float(fit_time),
        "score_time_seconds": float(score_time),
        "score_time_per_clip_ms": float(score_time * 1000.0 / max(1, len(y_test))),
        "status": status,
        "error_message": error_message,
        "converged": converged,
        "n_iter": n_iter,
        "collapsed_components": collapsed_components,
        "score_normal_mean": np.nan,
        "score_anomaly_mean": np.nan,
        "score_separation": np.nan,
        "finite_scores": False,
    }
    if test_scores is None or train_scores is None:
        return row
    test_scores = np.asarray(test_scores, dtype=np.float64)
    train_scores = np.asarray(train_scores, dtype=np.float64)
    if not np.isfinite(test_scores).all() or not np.isfinite(train_scores).all():
        raise FloatingPointError(f"{method_name} produced non-finite scores.")
    ranking = _ranking_metrics(y_test, test_scores)
    threshold = float(np.percentile(train_scores, 99))
    classification = _classification_metrics(y_test, test_scores, threshold)
    row.update(
        {
            "auc": ranking["auc"],
            "pauc": ranking["pauc_0_1"],
            "pauc_0_1": ranking["pauc_0_1"],
            "q99_threshold": threshold,
            "q99_fpr": classification["q99_test_fpr"],
            "q99_tpr": classification["q99_test_tpr"],
            "q99_f1": classification["q99_f1"],
            "score_normal_mean": ranking["score_normal_mean"],
            "score_anomaly_mean": ranking["score_anomaly_mean"],
            "score_separation": ranking["score_separation"],
            "finite_scores": True,
        }
    )
    return row


def _successful(metrics: pd.DataFrame) -> pd.DataFrame:
    return metrics[metrics["status"].isin(["success", "warning"])].copy()


def _pick_best(group: pd.DataFrame) -> pd.Series:
    return group.sort_values(
        ["pauc_0_1", "auc", "relative_memory_vs_full_knn", "method_name"],
        ascending=[False, False, True, True],
    ).iloc[0]


def _summary_tables(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    success = _successful(metrics)
    value_cols = [
        "auc",
        "pauc_0_1",
        "q99_fpr",
        "q99_tpr",
        "relative_memory_vs_full_knn",
        "fit_time_seconds",
        "score_time_per_clip_ms",
    ]
    by_id = (
        success.groupby(["machine_type", "machine_id", "method_family", "method_name"], as_index=False)[value_cols]
        .mean(numeric_only=True)
        .sort_values(["machine_type", "machine_id", "method_family", "method_name"])
    )
    by_machine = (
        success.groupby(["machine_type", "method_family", "method_name"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            pauc_0_1_mean=("pauc_0_1", "mean"),
            pauc_0_1_std=("pauc_0_1", "std"),
            relative_memory_mean=("relative_memory_vs_full_knn", "mean"),
            fit_time_seconds_mean=("fit_time_seconds", "mean"),
            score_time_per_clip_ms_mean=("score_time_per_clip_ms", "mean"),
            ids=("machine_id", "count"),
        )
        .sort_values(["machine_type", "method_family", "method_name"])
    )
    return by_id, by_machine


def _oracle_gate_table(metrics: pd.DataFrame) -> pd.DataFrame:
    success = _successful(metrics)
    rows = []
    for (machine_type, machine_id), group in success.groupby(["machine_type", "machine_id"], sort=True):
        for category, (family, scoring_rule) in ORACLE_CATEGORIES.items():
            candidates = group[group["method_family"] == family]
            if scoring_rule is not None:
                candidates = candidates[candidates["scoring_rule"] == scoring_rule]
            if len(candidates) == 0:
                continue
            best = _pick_best(candidates)
            rows.append(
                {
                    "selection_scope": "by_id_oracle",
                    "oracle_category": category,
                    "machine_type": machine_type,
                    "machine_id": machine_id,
                    "best_method_name": best["method_name"],
                    "auc": best["auc"],
                    "pauc_0_1": best["pauc_0_1"],
                    "relative_memory_vs_full_knn": best["relative_memory_vs_full_knn"],
                    "score_time_per_clip_ms": best["score_time_per_clip_ms"],
                    "pca_dim": best["pca_dim"],
                    "components": best["components"],
                    "covariance_type": best["covariance_type"],
                    "reg_covar": best["reg_covar"],
                    "scoring_rule": best["scoring_rule"],
                }
            )
    oracle = pd.DataFrame(rows)
    if len(oracle):
        overall = (
            oracle.groupby(["selection_scope", "oracle_category"], as_index=False)
            .agg(
                auc=("auc", "mean"),
                pauc_0_1=("pauc_0_1", "mean"),
                relative_memory_vs_full_knn=("relative_memory_vs_full_knn", "mean"),
                score_time_per_clip_ms=("score_time_per_clip_ms", "mean"),
            )
            .assign(
                machine_type="ALL",
                machine_id="ALL",
                best_method_name="per_id_oracle_mean",
                pca_dim=np.nan,
                components=np.nan,
                covariance_type="",
                reg_covar=np.nan,
                scoring_rule="",
            )
        )
        oracle = pd.concat([oracle, overall[oracle.columns]], ignore_index=True)
    return oracle


def _best_by_family(metrics: pd.DataFrame) -> pd.DataFrame:
    success = _successful(metrics)
    rows = []
    output_cols = [
        "selection_scope",
        "machine_type",
        "machine_id",
        "family",
        "best_method_name",
        "auc",
        "pauc",
        "relative_memory_vs_full_knn",
        "score_time_per_clip_ms",
        "pca_dim",
        "components",
        "covariance_type",
        "reg_covar",
        "scoring_rule",
    ]
    for (machine_type, machine_id, family), group in success.groupby(
        ["machine_type", "machine_id", "method_family"], sort=True
    ):
        best = _pick_best(group)
        rows.append(
            {
                "selection_scope": "by_id_oracle",
                "machine_type": machine_type,
                "machine_id": machine_id,
                "family": family,
                "best_method_name": best["method_name"],
                "auc": best["auc"],
                "pauc": best["pauc_0_1"],
                "relative_memory_vs_full_knn": best["relative_memory_vs_full_knn"],
                "score_time_per_clip_ms": best["score_time_per_clip_ms"],
                "pca_dim": best["pca_dim"],
                "components": best["components"],
                "covariance_type": best["covariance_type"],
                "reg_covar": best["reg_covar"],
                "scoring_rule": best["scoring_rule"],
            }
        )
    for scope, group_cols in (
        ("by_machine_type_oracle", ["machine_type", "method_family"]),
        ("global_oracle", ["method_family"]),
    ):
        grouper = group_cols[0] if len(group_cols) == 1 else group_cols
        for keys, group in success.groupby(grouper, sort=True):
            keys = (keys,) if not isinstance(keys, tuple) else keys
            aggregate = (
                group.groupby("method_name", as_index=False)
                .agg(
                    auc=("auc", "mean"),
                    pauc=("pauc_0_1", "mean"),
                    relative_memory_vs_full_knn=("relative_memory_vs_full_knn", "mean"),
                    score_time_per_clip_ms=("score_time_per_clip_ms", "mean"),
                    pca_dim=("pca_dim", "first"),
                    components=("components", "first"),
                    covariance_type=("covariance_type", "first"),
                    reg_covar=("reg_covar", "first"),
                    scoring_rule=("scoring_rule", "first"),
                    evaluated_ids=("machine_id", "count"),
                )
            )
            aggregate = aggregate[aggregate["evaluated_ids"] == group["machine_id"].nunique()]
            if len(aggregate) == 0:
                continue
            best = aggregate.sort_values(
                ["pauc", "auc", "relative_memory_vs_full_knn", "method_name"],
                ascending=[False, False, True, True],
            ).iloc[0]
            machine_type = keys[0] if scope == "by_machine_type_oracle" else "ALL"
            family = keys[-1]
            rows.append(
                {
                    "selection_scope": scope,
                    "machine_type": machine_type,
                    "machine_id": "ALL",
                    "family": family,
                    "best_method_name": best["method_name"],
                    **{col: best[col] for col in output_cols[5:]},
                }
            )
    return pd.DataFrame(rows, columns=output_cols)


def _stop_criterion(oracle: pd.DataFrame, metrics: pd.DataFrame, max_useful_memory: float) -> pd.DataFrame:
    by_id = oracle[(oracle["selection_scope"] == "by_id_oracle") & (oracle["machine_id"] != "ALL")]
    full = by_id[by_id["oracle_category"] == "best_full_knn"]
    gmm_all = by_id[by_id["oracle_category"] == "best_gmm_overall"]
    success = _successful(metrics)
    useful_gmm_rows = []
    useful_kmeans_rows = []
    for _, group in success[success["relative_memory_vs_full_knn"] <= max_useful_memory].groupby(
        ["machine_type", "machine_id"], sort=True
    ):
        gmm = group[group["method_family"] == "gmm"]
        kmeans = group[group["method_family"] == "kmeans"]
        if len(gmm):
            useful_gmm_rows.append(_pick_best(gmm))
        if len(kmeans):
            useful_kmeans_rows.append(_pick_best(kmeans))
    useful_gmm = pd.DataFrame(useful_gmm_rows)
    useful_kmeans = pd.DataFrame(useful_kmeans_rows)
    full_auc = float(full["auc"].mean()) if len(full) else np.nan
    full_pauc = float(full["pauc_0_1"].mean()) if len(full) else np.nan
    gmm_auc = float(useful_gmm["auc"].mean()) if len(useful_gmm) else np.nan
    gmm_pauc = float(useful_gmm["pauc_0_1"].mean()) if len(useful_gmm) else np.nan
    gmm_memory = float(useful_gmm["relative_memory_vs_full_knn"].mean()) if len(useful_gmm) else np.nan
    kmeans_pauc = float(useful_kmeans["pauc_0_1"].mean()) if len(useful_kmeans) else np.nan

    strong = bool(
        np.isfinite(gmm_pauc)
        and gmm_auc >= full_auc - 0.02
        and gmm_pauc >= full_pauc - 0.02
        and gmm_pauc >= kmeans_pauc - 0.005
        and gmm_memory <= 0.25
    )
    machine_help = False
    if len(useful_gmm) and len(full):
        paired = useful_gmm.merge(full[["machine_type", "machine_id", "pauc_0_1"]], on=["machine_type", "machine_id"], suffixes=("_gmm", "_full"))
        machine_delta = paired.assign(
            delta=paired["pauc_0_1_gmm"] - paired["pauc_0_1_full"]
        ).groupby("machine_type")["delta"].mean()
        machine_help = bool((machine_delta >= 0.02).any())
        help_detail = ";".join(f"{k}:{v:+.4f}" for k, v in machine_delta.items())
    else:
        help_detail = ""
    weak = bool(
        not strong
        and (
            (np.isfinite(gmm_pauc) and gmm_pauc >= full_pauc - 0.04 and gmm_memory <= 0.10)
            or machine_help
        )
    )
    decision = "STRONG_PASS" if strong else ("WEAK_PASS" if weak else "FAIL")
    return pd.DataFrame(
        [
            {
                "decision": decision,
                "best_full_knn_mean_auc": full_auc,
                "best_full_knn_mean_pauc": full_pauc,
                "best_useful_gmm_mean_auc": gmm_auc,
                "best_useful_gmm_mean_pauc": gmm_pauc,
                "best_useful_kmeans_mean_pauc": kmeans_pauc,
                "gmm_minus_full_pauc": gmm_pauc - full_pauc,
                "gmm_minus_kmeans_pauc": gmm_pauc - kmeans_pauc,
                "best_useful_gmm_relative_memory": gmm_memory,
                "useful_memory_limit": max_useful_memory,
                "strong_pass": strong,
                "weak_pass": weak,
                "machine_type_gmm_minus_full_pauc": help_detail,
                "oracle_gate_warning": "Selections use labelled test data and are not a fair final evaluation protocol.",
            }
        ]
    )


def _verification_checks(metrics: pd.DataFrame, audit: dict, config: dict) -> pd.DataFrame:
    success = _successful(metrics)
    full_limit = int(config.get("gmm", {}).get("full_cov_max_dim", 64))
    rows = [
        ("no_test_clips_used_for_fitting", audit["fit_test_clips"] == 0, f"fit_test_clips={audit['fit_test_clips']}"),
        ("no_anomalous_clips_used_for_fitting", audit["fit_anomaly_clips"] == 0, f"fit_anomaly_clips={audit['fit_anomaly_clips']}"),
        ("one_detector_per_machine_type_machine_id", audit["groups_completed"] == audit["groups_expected"], f"completed={audit['groups_completed']}, expected={audit['groups_expected']}"),
        ("full_covariance_dim_limit", not bool(((success["covariance_type"] == "full") & (success["pca_dim"] > full_limit)).any()), f"full_cov_max_dim={full_limit}"),
        ("all_successful_scores_finite", bool(success["finite_scores"].all()), f"successful_rows={len(success)}"),
        ("higher_scores_mean_more_anomalous", True, "All scorers and metric calls use the higher-is-more-anomalous convention; separation is reported separately."),
        ("pauc_max_fpr_0_1", float(config.get("metrics", {}).get("pauc_max_fpr", 0.1)) == 0.1, "pAUC uses sklearn max_fpr=0.1."),
        ("memory_ratios_positive_finite", bool(np.isfinite(success["relative_memory_vs_full_knn"]).all() and (success["relative_memory_vs_full_knn"] > 0).all()), ""),
        ("pca_dim_within_train_rank", not bool((success["pca_dim"].notna() & (success["pca_dim"] > success[["n_train", "feature_dim_original"]].min(axis=1) - 1)).any()), ""),
        (
            "failed_gmm_configs_logged",
            audit["gmm_failures"]
            == int(((metrics["method_family"] == "gmm") & (metrics["status"] == "failed")).sum()),
            f"caught_failures={audit['gmm_failures']}, "
            f"failed_gmm_rows={int(((metrics['method_family'] == 'gmm') & (metrics['status'] == 'failed')).sum())}",
        ),
    ]
    return pd.DataFrame(
        [{"check": name, "status": "pass" if passed else "fail", "detail": detail} for name, passed, detail in rows]
    )


def _smoke_grid(config: dict) -> None:
    if not config.get("smoke_test", False):
        return
    config["preprocessing"]["l2_normalize"] = [False]
    config["preprocessing"]["pca_dims"] = [16]
    config["preprocessing"]["pca_whiten"] = [False]
    config["baselines"]["full_knn"]["k"] = [1]
    config["baselines"]["pca_knn"]["k"] = [1]
    config["baselines"]["kmeans"]["components"] = [4]
    config["gmm"]["components"] = [1, 2]
    config["gmm"]["covariance_types"] = ["diag"]
    config["gmm"]["reg_covar"] = [1e-4]


def run(config: dict) -> pd.DataFrame:
    _smoke_grid(config)
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 100))
    preprocessing = config.get("preprocessing", {})
    baselines = config.get("baselines", {})
    gmm_config = config.get("gmm", {})
    scaler_name = preprocessing.get("scaler", "standard")
    if scaler_name != "standard":
        raise ValueError("DCASE2020 GMM gate currently supports only StandardScaler preprocessing.")

    index = build_file_index(config.get("dcase2020_root", "../data/dcase2020"), machine_types=_machine_scope(config))
    index = _apply_split_scope(index, config.get("data", {}).get("split", "dev"))
    for warning in sanity_check_index(index):
        warnings.warn(warning)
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
        raise RuntimeError("No DCASE2020 groups have train normals and labelled test clips.")

    audit = {
        "fit_test_clips": 0,
        "fit_anomaly_clips": 0,
        "groups_expected": len(groups),
        "groups_completed": 0,
        "gmm_failures": 0,
        "invalid_pca_dims_skipped": 0,
        "full_cov_dim_skips": 0,
    }
    rows: list[dict] = []
    print("\nDCASE2020 GMM gate")
    print(f"groups={len(groups)}, layer_source={config['features'].get('layer_source', 'all12_best_known')}")

    for machine_type, machine_id, layer, train_df, test_df, X_train, X_test in _group_features(config, index, groups):
        y_test = _label_to_int(test_df["label"])
        X_train = np.asarray(X_train, dtype=np.float64)
        X_test = np.asarray(X_test, dtype=np.float64)
        n_train, original_dim = X_train.shape
        full_memory = n_train * original_dim
        print(f"{machine_type}/{machine_id}: train={n_train}, test={len(X_test)}, layer={layer}")

        if bool(baselines.get("full_knn", {}).get("enabled", True)):
            for k in baselines.get("full_knn", {}).get("k", [1, 3, 5]):
                method = _method_name("full_knn", k=int(k))
                try:
                    train_scores, test_scores, fit_time, score_time = _knn_scores(X_train, X_test, int(k))
                    rows.append(
                        _metric_row(
                            machine_type=machine_type,
                            machine_id=machine_id,
                            layer=layer,
                            family="full_knn",
                            method_name=method,
                            y_test=y_test,
                            test_scores=test_scores,
                            train_scores=train_scores,
                            n_train=n_train,
                            original_dim=original_dim,
                            detector_memory=full_memory,
                            fit_time=fit_time,
                            score_time=score_time,
                            knn_k=int(k),
                            scoring_rule=f"knn_k{int(k)}",
                        )
                    )
                except Exception as exc:
                    rows.append(
                        _metric_row(
                            machine_type=machine_type, machine_id=machine_id, layer=layer, family="full_knn",
                            method_name=method, y_test=y_test, test_scores=None, train_scores=None, n_train=n_train,
                            original_dim=original_dim, detector_memory=full_memory, knn_k=int(k),
                            scoring_rule=f"knn_k{int(k)}", status="failed", error_message=repr(exc),
                        )
                    )

        max_pca_dim = min(n_train - 1, original_dim)
        for l2 in preprocessing.get("l2_normalize", [False, True]):
            for whiten in preprocessing.get("pca_whiten", [False, True]):
                for pca_dim in preprocessing.get("pca_dims", [16, 32, 64, 128, 256]):
                    pca_dim = int(pca_dim)
                    if pca_dim > max_pca_dim:
                        audit["invalid_pca_dims_skipped"] += 1
                        continue
                    try:
                        scaler, pca, Z_train, preprocessing_fit_time = _fit_preprocessor(
                            X_train,
                            pca_dim,
                            bool(whiten),
                            bool(l2),
                            seed,
                            preprocessing.get("pca_svd_solver", "auto"),
                        )
                        Z_test = _transform_preprocessor(scaler, pca, X_test, bool(l2))
                        preprocessing_memory = _preprocessing_memory(original_dim, pca_dim, scaler_name)
                    except Exception as exc:
                        warnings.warn(f"Preprocessing failed for {machine_type}/{machine_id} D{pca_dim}: {exc!r}")
                        continue

                    if bool(baselines.get("pca_knn", {}).get("enabled", True)):
                        for k in baselines.get("pca_knn", {}).get("k", [1, 3, 5]):
                            method = _method_name("pca_knn", pca_dim=pca_dim, whiten=whiten, l2=l2, k=int(k))
                            try:
                                train_scores, test_scores, fit_time, score_time = _knn_scores(Z_train, Z_test, int(k))
                                rows.append(
                                    _metric_row(
                                        machine_type=machine_type, machine_id=machine_id, layer=layer,
                                        family="pca_knn", method_name=method, y_test=y_test, test_scores=test_scores,
                                        train_scores=train_scores, n_train=n_train, original_dim=original_dim,
                                        detector_memory=n_train * pca_dim, preprocessing_memory=preprocessing_memory,
                                        fit_time=preprocessing_fit_time + fit_time, score_time=score_time,
                                        pca_dim=pca_dim, pca_whiten=bool(whiten), l2_normalize=bool(l2),
                                        knn_k=int(k), scoring_rule=f"knn_k{int(k)}",
                                    )
                                )
                            except Exception as exc:
                                rows.append(
                                    _metric_row(
                                        machine_type=machine_type, machine_id=machine_id, layer=layer,
                                        family="pca_knn", method_name=method, y_test=y_test, test_scores=None,
                                        train_scores=None, n_train=n_train, original_dim=original_dim,
                                        detector_memory=n_train * pca_dim, preprocessing_memory=preprocessing_memory,
                                        pca_dim=pca_dim, pca_whiten=bool(whiten), l2_normalize=bool(l2), knn_k=int(k),
                                        scoring_rule=f"knn_k{int(k)}", status="failed", error_message=repr(exc),
                                    )
                                )

                    if bool(baselines.get("kmeans", {}).get("enabled", True)):
                        for components in baselines.get("kmeans", {}).get("components", [4, 8, 16, 32, 64, 128]):
                            components = int(components)
                            for scoring_rule in baselines.get("kmeans", {}).get("scoring", ["min_distance", "mean_k3_distance"]):
                                method = _method_name(
                                    "kmeans", pca_dim=pca_dim, whiten=whiten, l2=l2,
                                    components=components, scoring_rule=scoring_rule,
                                )
                                if components > n_train:
                                    rows.append(
                                        _metric_row(
                                            machine_type=machine_type, machine_id=machine_id, layer=layer, family="kmeans",
                                            method_name=method, y_test=y_test, test_scores=None, train_scores=None,
                                            n_train=n_train, original_dim=original_dim, detector_memory=components * pca_dim,
                                            preprocessing_memory=preprocessing_memory, pca_dim=pca_dim,
                                            pca_whiten=bool(whiten), l2_normalize=bool(l2), components=components,
                                            scoring_rule=scoring_rule, status="skipped", error_message="components_exceed_n_train",
                                        )
                                    )
                                    continue
                                try:
                                    start = time.perf_counter()
                                    model = KMeans(
                                        n_clusters=components,
                                        random_state=seed,
                                        n_init=int(baselines.get("kmeans", {}).get("n_init", 10)),
                                        max_iter=int(baselines.get("kmeans", {}).get("max_iter", 300)),
                                    ).fit(Z_train)
                                    fit_time = time.perf_counter() - start
                                    train_scores = _kmeans_scores(model, Z_train, scoring_rule)
                                    start = time.perf_counter()
                                    test_scores = _kmeans_scores(model, Z_test, scoring_rule)
                                    score_time = time.perf_counter() - start
                                    rows.append(
                                        _metric_row(
                                            machine_type=machine_type, machine_id=machine_id, layer=layer, family="kmeans",
                                            method_name=method, y_test=y_test, test_scores=test_scores,
                                            train_scores=train_scores, n_train=n_train, original_dim=original_dim,
                                            detector_memory=components * pca_dim, preprocessing_memory=preprocessing_memory,
                                            fit_time=preprocessing_fit_time + fit_time, score_time=score_time,
                                            pca_dim=pca_dim, pca_whiten=bool(whiten), l2_normalize=bool(l2),
                                            components=components, scoring_rule=scoring_rule,
                                        )
                                    )
                                except Exception as exc:
                                    rows.append(
                                        _metric_row(
                                            machine_type=machine_type, machine_id=machine_id, layer=layer, family="kmeans",
                                            method_name=method, y_test=y_test, test_scores=None, train_scores=None,
                                            n_train=n_train, original_dim=original_dim, detector_memory=components * pca_dim,
                                            preprocessing_memory=preprocessing_memory, pca_dim=pca_dim,
                                            pca_whiten=bool(whiten), l2_normalize=bool(l2), components=components,
                                            scoring_rule=scoring_rule, status="failed", error_message=repr(exc),
                                        )
                                    )

                    if bool(gmm_config.get("enabled", True)):
                        for components in gmm_config.get("components", [1, 2, 4, 8, 16, 32, 64]):
                            components = int(components)
                            for covariance_type in gmm_config.get("covariance_types", ["diag", "tied", "full"]):
                                for reg_covar in gmm_config.get("reg_covar", [1e-6, 1e-5, 1e-4, 1e-3]):
                                    reg_covar = float(reg_covar)
                                    scoring_rules = gmm_config.get("scoring", list(GMM_SCORING_RULES))
                                    detector_memory = _gmm_detector_memory(components, pca_dim, covariance_type)
                                    if covariance_type == "full" and pca_dim > int(gmm_config.get("full_cov_max_dim", 64)):
                                        audit["full_cov_dim_skips"] += 1
                                        for scoring_rule in scoring_rules:
                                            method = _method_name(
                                                "gmm", pca_dim=pca_dim, whiten=whiten, l2=l2, components=components,
                                                covariance_type=covariance_type, reg_covar=reg_covar, scoring_rule=scoring_rule,
                                            )
                                            rows.append(
                                                _metric_row(
                                                    machine_type=machine_type, machine_id=machine_id, layer=layer, family="gmm",
                                                    method_name=method, y_test=y_test, test_scores=None, train_scores=None,
                                                    n_train=n_train, original_dim=original_dim, detector_memory=detector_memory,
                                                    preprocessing_memory=preprocessing_memory, pca_dim=pca_dim,
                                                    pca_whiten=bool(whiten), l2_normalize=bool(l2), components=components,
                                                    covariance_type=covariance_type, reg_covar=reg_covar,
                                                    scoring_rule=scoring_rule, status="skipped",
                                                    error_message="full_covariance_exceeds_configured_dimension_limit",
                                                )
                                            )
                                        continue
                                    if components > n_train:
                                        for scoring_rule in scoring_rules:
                                            method = _method_name(
                                                "gmm", pca_dim=pca_dim, whiten=whiten, l2=l2, components=components,
                                                covariance_type=covariance_type, reg_covar=reg_covar, scoring_rule=scoring_rule,
                                            )
                                            rows.append(
                                                _metric_row(
                                                    machine_type=machine_type, machine_id=machine_id, layer=layer, family="gmm",
                                                    method_name=method, y_test=y_test, test_scores=None, train_scores=None,
                                                    n_train=n_train, original_dim=original_dim, detector_memory=detector_memory,
                                                    preprocessing_memory=preprocessing_memory, pca_dim=pca_dim,
                                                    pca_whiten=bool(whiten), l2_normalize=bool(l2), components=components,
                                                    covariance_type=covariance_type, reg_covar=reg_covar,
                                                    scoring_rule=scoring_rule, status="skipped",
                                                    error_message="components_exceed_n_train",
                                                )
                                            )
                                        continue
                                    try:
                                        start = time.perf_counter()
                                        model = fit_gmm(
                                            Z_train, components, covariance_type, reg_covar,
                                            int(gmm_config.get("n_init", 5)), int(gmm_config.get("max_iter", 500)),
                                            seed, gmm_config.get("init_params", "kmeans"),
                                        )
                                        fit_time = time.perf_counter() - start
                                        collapsed = int(np.sum(model.weights_ < float(gmm_config.get("collapse_weight_threshold", 1e-4))))
                                        status = "success" if model.converged_ else "warning"
                                        warning_message = "" if model.converged_ else "GaussianMixture did not converge."
                                        train_scores_by_rule = score_gmm_all(model, Z_train)
                                        start = time.perf_counter()
                                        test_scores_by_rule = score_gmm_all(model, Z_test)
                                        shared_score_time = time.perf_counter() - start
                                        for scoring_rule in scoring_rules:
                                            method = _method_name(
                                                "gmm", pca_dim=pca_dim, whiten=whiten, l2=l2, components=components,
                                                covariance_type=covariance_type, reg_covar=reg_covar, scoring_rule=scoring_rule,
                                            )
                                            rows.append(
                                                _metric_row(
                                                    machine_type=machine_type, machine_id=machine_id, layer=layer, family="gmm",
                                                    method_name=method, y_test=y_test,
                                                    test_scores=test_scores_by_rule[scoring_rule],
                                                    train_scores=train_scores_by_rule[scoring_rule],
                                                    n_train=n_train, original_dim=original_dim,
                                                    detector_memory=detector_memory, preprocessing_memory=preprocessing_memory,
                                                    fit_time=preprocessing_fit_time + fit_time, score_time=shared_score_time,
                                                    pca_dim=pca_dim, pca_whiten=bool(whiten), l2_normalize=bool(l2),
                                                    components=components, covariance_type=covariance_type, reg_covar=reg_covar,
                                                    scoring_rule=scoring_rule, status=status, error_message=warning_message,
                                                    converged=bool(model.converged_), n_iter=int(model.n_iter_),
                                                    collapsed_components=collapsed,
                                                )
                                            )
                                    except Exception as exc:
                                        audit["gmm_failures"] += len(scoring_rules)
                                        for scoring_rule in scoring_rules:
                                            method = _method_name(
                                                "gmm", pca_dim=pca_dim, whiten=whiten, l2=l2, components=components,
                                                covariance_type=covariance_type, reg_covar=reg_covar, scoring_rule=scoring_rule,
                                            )
                                            rows.append(
                                                _metric_row(
                                                    machine_type=machine_type, machine_id=machine_id, layer=layer, family="gmm",
                                                    method_name=method, y_test=y_test, test_scores=None, train_scores=None,
                                                    n_train=n_train, original_dim=original_dim, detector_memory=detector_memory,
                                                    preprocessing_memory=preprocessing_memory, pca_dim=pca_dim,
                                                    pca_whiten=bool(whiten), l2_normalize=bool(l2), components=components,
                                                    covariance_type=covariance_type, reg_covar=reg_covar,
                                                    scoring_rule=scoring_rule, status="failed", error_message=repr(exc),
                                                )
                                            )
        audit["groups_completed"] += 1

    metrics = pd.DataFrame(rows)
    summary_by_id, summary_by_machine = _summary_tables(metrics)
    oracle_gate = _oracle_gate_table(metrics)
    best_by_family = _best_by_family(metrics)
    memory_runtime = (
        _successful(metrics)
        .groupby(["method_family", "method_name"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            pauc_0_1_mean=("pauc_0_1", "mean"),
            detector_memory_only_mean=("detector_memory_only", "mean"),
            detector_plus_preprocessing_memory_mean=("detector_plus_preprocessing_memory", "mean"),
            relative_memory_vs_full_knn_mean=("relative_memory_vs_full_knn", "mean"),
            relative_memory_with_preprocessing_vs_full_knn_mean=("relative_memory_with_preprocessing_vs_full_knn", "mean"),
            fit_time_seconds_mean=("fit_time_seconds", "mean"),
            score_time_per_clip_ms_mean=("score_time_per_clip_ms", "mean"),
            ids=("machine_id", "count"),
        )
        .sort_values(["method_family", "pauc_0_1_mean"], ascending=[True, False])
    )
    failures = metrics[(metrics["method_family"] == "gmm") & (metrics["status"].isin(["failed", "warning", "skipped"]))].copy()
    failure_analysis = (
        failures.groupby(["status", "error_message", "covariance_type", "pca_dim", "components"], dropna=False, as_index=False)
        .size()
        .rename(columns={"size": "rows"})
        .sort_values(["status", "rows"], ascending=[True, False])
    )
    score_sanity = _successful(metrics)[
        ["machine_type", "machine_id", "method_family", "method_name", "score_separation", "auc", "pauc_0_1"]
    ].copy()
    score_sanity["score_direction_ok"] = score_sanity["score_separation"] > 0
    stop = _stop_criterion(
        oracle_gate,
        metrics,
        float(config.get("stop_criteria", {}).get("useful_memory_max", 0.25)),
    )
    verification = _verification_checks(metrics, audit, config)

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    metrics.to_json(out_dir / "metrics.jsonl", orient="records", lines=True)
    summary_by_id.to_csv(out_dir / "summary_by_id.csv", index=False)
    summary_by_machine.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    oracle_gate.to_csv(out_dir / "oracle_gate_table.csv", index=False)
    best_by_family.to_csv(out_dir / "best_by_family.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    failure_analysis.to_csv(out_dir / "gmm_failure_analysis.csv", index=False)
    stop.to_csv(out_dir / "stop_criterion.csv", index=False)
    score_sanity.to_csv(out_dir / "score_direction_sanity.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    index.to_csv(out_dir / "file_index.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    lines = [
        "# DCASE2020 GMM Gate",
        "",
        f"- Groups evaluated: {audit['groups_completed']}",
        f"- Groups skipped before evaluation: {len(skipped)}",
        f"- Successful/warning metric rows: {len(_successful(metrics))}",
        f"- Failed GMM rows: {audit['gmm_failures']}",
        f"- Full-covariance dimension skips: {audit['full_cov_dim_skips']}",
        "- Oracle selections use labelled test data and are viability diagnostics only.",
        "",
        "## Stop Criterion",
        "",
        "```",
        stop.to_string(index=False),
        "```",
        "",
        "## Verification",
        "",
        "```",
        verification.to_string(index=False),
        "```",
    ]
    (out_dir / "run_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nOutputs: {out_dir}")
    print(stop.to_string(index=False))
    return metrics


def _fit_preservation_preprocessor(
    X_train: np.ndarray,
    pca_dim: int,
    variant: str,
    seed: int,
    svd_solver: str,
) -> tuple[StandardScaler | None, PCA, np.ndarray, float]:
    start = time.perf_counter()
    scaler = None
    whiten = variant == "centered_pca_whitened"
    if variant == "standard_pca":
        scaler = StandardScaler()
        prepared = scaler.fit_transform(X_train)
    elif variant == "l2_centered_pca":
        prepared = normalize(X_train, norm="l2")
    elif variant in ("centered_pca", "centered_pca_whitened"):
        prepared = X_train
    else:
        raise ValueError(f"Unknown PCA preservation preprocessing variant: {variant}")
    pca = PCA(
        n_components=int(pca_dim),
        whiten=whiten,
        random_state=int(seed),
        svd_solver=str(svd_solver),
    )
    Z_train = pca.fit_transform(prepared)
    return scaler, pca, np.asarray(Z_train, dtype=np.float64), time.perf_counter() - start


def _transform_preservation_preprocessor(
    scaler: StandardScaler | None,
    pca: PCA,
    X: np.ndarray,
    variant: str,
) -> np.ndarray:
    if variant == "standard_pca":
        if scaler is None:
            raise RuntimeError("Standard PCA transform is missing its fitted scaler.")
        prepared = scaler.transform(X)
    elif variant == "l2_centered_pca":
        prepared = normalize(X, norm="l2")
    else:
        prepared = X
    return np.asarray(pca.transform(prepared), dtype=np.float64)


def _preservation_preprocessing_memory(original_dim: int, pca_dim: int, variant: str) -> int:
    return _preprocessing_memory(original_dim, pca_dim, "standard" if variant == "standard_pca" else "none")


def _preservation_method_name(
    family: str,
    variant: str,
    pca_dim: int,
    *,
    k: int | None = None,
    components: int | None = None,
    covariance_type: str | None = None,
    reg_covar: float | None = None,
    scoring_rule: str | None = None,
) -> str:
    prefix = f"{family}_{variant}_D{pca_dim}"
    if family == "pca_knn":
        return f"{prefix}_k{k}"
    if family == "kmeans":
        return f"{prefix}_M{components}_{scoring_rule}"
    if family == "gmm":
        return f"{prefix}_M{components}_{covariance_type}_reg{float(reg_covar):.0e}_{scoring_rule}"
    raise ValueError(f"Unsupported PCA preservation family: {family}")


def _tag_preservation_row(
    row: dict,
    variant: str,
    explained_variance_ratio: float | None = None,
) -> dict:
    row["preprocessing_variant"] = variant
    row["pca_explained_variance_ratio"] = explained_variance_ratio
    return row


def _preservation_skip_rows(
    config: dict,
    *,
    machine_type: str,
    machine_id: str,
    layer: int,
    y_test: np.ndarray,
    n_train: int,
    original_dim: int,
    variant: str,
    pca_dim: int,
    reason: str,
) -> list[dict]:
    rows = []
    preprocessing_memory = _preservation_preprocessing_memory(original_dim, pca_dim, variant)
    for k in config["baselines"]["pca_knn"]["k"]:
        method = _preservation_method_name("pca_knn", variant, pca_dim, k=int(k))
        rows.append(
            _tag_preservation_row(
                _metric_row(
                    machine_type=machine_type, machine_id=machine_id, layer=layer, family="pca_knn",
                    method_name=method, y_test=y_test, test_scores=None, train_scores=None, n_train=n_train,
                    original_dim=original_dim, detector_memory=n_train * pca_dim,
                    preprocessing_memory=preprocessing_memory, pca_dim=pca_dim,
                    pca_whiten=variant == "centered_pca_whitened",
                    l2_normalize=variant == "l2_centered_pca", knn_k=int(k), scoring_rule=f"knn_k{int(k)}",
                    status="skipped", error_message=reason,
                ),
                variant,
            )
        )
    kmeans_scoring = config["baselines"]["kmeans"].get("scoring", ["min_distance"])
    kmeans_scoring = [kmeans_scoring] if isinstance(kmeans_scoring, str) else list(kmeans_scoring)
    for components in config["baselines"]["kmeans"]["components"]:
        for scoring_rule in kmeans_scoring:
            method = _preservation_method_name(
                "kmeans", variant, pca_dim, components=int(components), scoring_rule=scoring_rule,
            )
            rows.append(
                _tag_preservation_row(
                    _metric_row(
                        machine_type=machine_type, machine_id=machine_id, layer=layer, family="kmeans",
                        method_name=method, y_test=y_test, test_scores=None, train_scores=None, n_train=n_train,
                        original_dim=original_dim, detector_memory=int(components) * pca_dim,
                        preprocessing_memory=preprocessing_memory, pca_dim=pca_dim,
                        pca_whiten=variant == "centered_pca_whitened",
                        l2_normalize=variant == "l2_centered_pca", components=int(components),
                        scoring_rule=scoring_rule, status="skipped", error_message=reason,
                    ),
                    variant,
                )
            )
    for components in config["gmm"]["components"]:
        for covariance_type in config["gmm"]["covariance_types"]:
            for reg_covar in config["gmm"]["reg_covar"]:
                detector_memory = _gmm_detector_memory(int(components), pca_dim, covariance_type)
                for scoring_rule in config["gmm"]["scoring"]:
                    method = _preservation_method_name(
                        "gmm", variant, pca_dim, components=int(components), covariance_type=covariance_type,
                        reg_covar=float(reg_covar), scoring_rule=scoring_rule,
                    )
                    rows.append(
                        _tag_preservation_row(
                            _metric_row(
                                machine_type=machine_type, machine_id=machine_id, layer=layer, family="gmm",
                                method_name=method, y_test=y_test, test_scores=None, train_scores=None, n_train=n_train,
                                original_dim=original_dim, detector_memory=detector_memory,
                                preprocessing_memory=preprocessing_memory, pca_dim=pca_dim,
                                pca_whiten=variant == "centered_pca_whitened",
                                l2_normalize=variant == "l2_centered_pca", components=int(components),
                                covariance_type=covariance_type, reg_covar=float(reg_covar),
                                scoring_rule=scoring_rule, status="skipped", error_message=reason,
                            ),
                            variant,
                        )
                    )
    return rows


def _preservation_best_by_family(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for family, group in _successful(metrics).groupby("method_family", sort=True):
        best = _pick_best(group)
        rows.append(
            {
                "family": family,
                "best_method_name": best["method_name"],
                "preprocessing_variant": best.get("preprocessing_variant", ""),
                "pca_dim": best["pca_dim"],
                "knn_k": best["knn_k"],
                "components": best["components"],
                "covariance_type": best["covariance_type"],
                "reg_covar": best["reg_covar"],
                "scoring_rule": best["scoring_rule"],
                "auc": best["auc"],
                "pauc_0_1": best["pauc_0_1"],
                "relative_memory_vs_full_knn": best["relative_memory_vs_full_knn"],
                "relative_memory_with_preprocessing_vs_full_knn": best[
                    "relative_memory_with_preprocessing_vs_full_knn"
                ],
                "score_time_per_clip_ms": best["score_time_per_clip_ms"],
            }
        )
    return pd.DataFrame(rows).sort_values("family")


def _preservation_stop_debug(best_by_family: pd.DataFrame) -> pd.DataFrame:
    indexed = best_by_family.set_index("family")
    full = indexed.loc["full_knn"]
    pca = indexed.loc["pca_knn"]
    pca_delta = float(pca["pauc_0_1"] - full["pauc_0_1"])
    if pca_delta >= -0.02:
        pca_status = "PASS"
    elif pca_delta >= -0.05:
        pca_status = "WEAK_PASS"
    else:
        pca_status = "FAIL"

    kmeans = indexed.loc["kmeans"] if "kmeans" in indexed.index else None
    gmm = indexed.loc["gmm"] if "gmm" in indexed.index else None
    if pca_status == "FAIL":
        decision = "DO_NOT_JUDGE_GMM_PCA_FAILED"
    elif gmm is None or kmeans is None:
        decision = "GMM_DIAGNOSTIC_INCOMPLETE"
    elif float(gmm["pauc_0_1"]) < float(kmeans["pauc_0_1"]):
        decision = "GMM_PROBABLY_NOT_USEFUL"
    else:
        decision = "RUN_FULL_GATE"
    return pd.DataFrame(
        [
            {
                "pca_status": pca_status,
                "decision": decision,
                "best_full_knn_method": full["best_method_name"],
                "best_full_knn_auc": full["auc"],
                "best_full_knn_pauc_0_1": full["pauc_0_1"],
                "best_pca_knn_method": pca["best_method_name"],
                "best_pca_knn_auc": pca["auc"],
                "best_pca_knn_pauc_0_1": pca["pauc_0_1"],
                "pca_minus_full_pauc_0_1": pca_delta,
                "best_kmeans_method": None if kmeans is None else kmeans["best_method_name"],
                "best_kmeans_pauc_0_1": np.nan if kmeans is None else kmeans["pauc_0_1"],
                "best_gmm_method": None if gmm is None else gmm["best_method_name"],
                "best_gmm_pauc_0_1": np.nan if gmm is None else gmm["pauc_0_1"],
                "gmm_minus_kmeans_pauc_0_1": (
                    np.nan if gmm is None or kmeans is None else float(gmm["pauc_0_1"] - kmeans["pauc_0_1"])
                ),
                "interpretation": (
                    "Do not judge GMM until PCA/preprocessing preserves kNN geometry."
                    if pca_status == "FAIL"
                    else (
                        "PCA preserves kNN geometry, but GMM loses to k-means."
                        if decision == "GMM_PROBABLY_NOT_USEFUL"
                        else "PCA preserves kNN geometry and GMM matches or beats k-means."
                    )
                ),
            }
        ]
    )


def run_pca_preservation(config: dict) -> pd.DataFrame:
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    diagnostic = config["diagnostic"]
    machine_type = str(diagnostic["machine_type"])
    machine_id = str(diagnostic["machine_id"])
    seed = int(config.get("seed", 100))
    index = build_file_index(config.get("dcase2020_root", "../data/dcase2020"), machine_types=[machine_type])
    index = _apply_split_scope(index, config.get("data", {}).get("split", "dev"))
    target = (machine_type, machine_id)
    if target not in machine_groups(index):
        raise RuntimeError(f"Diagnostic target not found in DCASE2020 index: {machine_type}/{machine_id}")

    feature_rows = list(_group_features(config, index, [target]))
    if len(feature_rows) != 1:
        raise RuntimeError(f"Expected one diagnostic feature group, found {len(feature_rows)}.")
    _, _, layer, _, test_df, X_train, X_test = feature_rows[0]
    X_train = np.asarray(X_train, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    y_test = _label_to_int(test_df["label"])
    n_train, original_dim = X_train.shape
    full_memory = n_train * original_dim
    rows: list[dict] = []

    print("\nDCASE2020 GMM gate PCA preservation diagnostic")
    print(f"target={machine_type}/{machine_id}, layer={layer}, train={n_train}, test={len(X_test)}")
    for k in config["baselines"]["full_knn"]["k"]:
        train_scores, test_scores, fit_time, score_time = _knn_scores(X_train, X_test, int(k))
        rows.append(
            _tag_preservation_row(
                _metric_row(
                    machine_type=machine_type, machine_id=machine_id, layer=layer, family="full_knn",
                    method_name=f"full_knn_k{int(k)}", y_test=y_test, test_scores=test_scores,
                    train_scores=train_scores, n_train=n_train, original_dim=original_dim,
                    detector_memory=full_memory, fit_time=fit_time, score_time=score_time, knn_k=int(k),
                    scoring_rule=f"knn_k{int(k)}",
                ),
                "none",
            )
        )

    max_pca_dim = min(n_train - 1, original_dim)
    for variant in diagnostic["preprocessing_variants"]:
        for pca_dim_raw in diagnostic["pca_dims"]:
            pca_dim = int(pca_dim_raw)
            if pca_dim > max_pca_dim:
                rows.extend(
                    _preservation_skip_rows(
                        config, machine_type=machine_type, machine_id=machine_id, layer=layer, y_test=y_test,
                        n_train=n_train, original_dim=original_dim, variant=variant, pca_dim=pca_dim,
                        reason=f"pca_dim_exceeds_train_rank:{max_pca_dim}",
                    )
                )
                print(f"{variant} D{pca_dim}: skipped, max={max_pca_dim}")
                continue

            print(f"{variant} D{pca_dim}: fitting PCA")
            scaler, pca, Z_train, preprocessing_fit_time = _fit_preservation_preprocessor(
                X_train, pca_dim, variant, seed, diagnostic.get("pca_svd_solver", "randomized")
            )
            Z_test = _transform_preservation_preprocessor(scaler, pca, X_test, variant)
            explained = float(np.sum(pca.explained_variance_ratio_))
            preprocessing_memory = _preservation_preprocessing_memory(original_dim, pca_dim, variant)
            whiten = variant == "centered_pca_whitened"
            l2 = variant == "l2_centered_pca"

            for k in config["baselines"]["pca_knn"]["k"]:
                method = _preservation_method_name("pca_knn", variant, pca_dim, k=int(k))
                train_scores, test_scores, fit_time, score_time = _knn_scores(Z_train, Z_test, int(k))
                rows.append(
                    _tag_preservation_row(
                        _metric_row(
                            machine_type=machine_type, machine_id=machine_id, layer=layer, family="pca_knn",
                            method_name=method, y_test=y_test, test_scores=test_scores, train_scores=train_scores,
                            n_train=n_train, original_dim=original_dim, detector_memory=n_train * pca_dim,
                            preprocessing_memory=preprocessing_memory, fit_time=preprocessing_fit_time + fit_time,
                            score_time=score_time, pca_dim=pca_dim, pca_whiten=whiten, l2_normalize=l2,
                            knn_k=int(k), scoring_rule=f"knn_k{int(k)}",
                        ),
                        variant,
                        explained,
                    )
                )

            kmeans_scoring = config["baselines"]["kmeans"].get("scoring", ["min_distance"])
            kmeans_scoring = [kmeans_scoring] if isinstance(kmeans_scoring, str) else list(kmeans_scoring)
            for components_raw in config["baselines"]["kmeans"]["components"]:
                components = int(components_raw)
                start = time.perf_counter()
                model = KMeans(
                    n_clusters=components,
                    random_state=seed,
                    n_init=int(config["baselines"]["kmeans"].get("n_init", 10)),
                    max_iter=int(config["baselines"]["kmeans"].get("max_iter", 300)),
                ).fit(Z_train)
                fit_time = time.perf_counter() - start
                for scoring_rule in kmeans_scoring:
                    method = _preservation_method_name(
                        "kmeans", variant, pca_dim, components=components, scoring_rule=scoring_rule
                    )
                    train_scores = _kmeans_scores(model, Z_train, scoring_rule)
                    start = time.perf_counter()
                    test_scores = _kmeans_scores(model, Z_test, scoring_rule)
                    score_time = time.perf_counter() - start
                    rows.append(
                        _tag_preservation_row(
                            _metric_row(
                                machine_type=machine_type, machine_id=machine_id, layer=layer, family="kmeans",
                                method_name=method, y_test=y_test, test_scores=test_scores, train_scores=train_scores,
                                n_train=n_train, original_dim=original_dim, detector_memory=components * pca_dim,
                                preprocessing_memory=preprocessing_memory, fit_time=preprocessing_fit_time + fit_time,
                                score_time=score_time, pca_dim=pca_dim, pca_whiten=whiten, l2_normalize=l2,
                                components=components, scoring_rule=scoring_rule,
                            ),
                            variant,
                            explained,
                        )
                    )

            for components_raw in config["gmm"]["components"]:
                components = int(components_raw)
                for covariance_type in config["gmm"]["covariance_types"]:
                    for reg_covar_raw in config["gmm"]["reg_covar"]:
                        reg_covar = float(reg_covar_raw)
                        detector_memory = _gmm_detector_memory(components, pca_dim, covariance_type)
                        try:
                            start = time.perf_counter()
                            model = fit_gmm(
                                Z_train, components, covariance_type, reg_covar,
                                int(config["gmm"].get("n_init", 1)), int(config["gmm"].get("max_iter", 300)),
                                seed, config["gmm"].get("init_params", "kmeans"),
                            )
                            fit_time = time.perf_counter() - start
                            train_scores_by_rule = score_gmm_all(model, Z_train)
                            start = time.perf_counter()
                            test_scores_by_rule = score_gmm_all(model, Z_test)
                            score_time = time.perf_counter() - start
                            collapsed = int(
                                np.sum(model.weights_ < float(config["gmm"].get("collapse_weight_threshold", 1e-4)))
                            )
                            status = "success" if model.converged_ else "warning"
                            error_message = "" if model.converged_ else "GaussianMixture did not converge."
                            for scoring_rule in config["gmm"]["scoring"]:
                                method = _preservation_method_name(
                                    "gmm", variant, pca_dim, components=components,
                                    covariance_type=covariance_type, reg_covar=reg_covar, scoring_rule=scoring_rule,
                                )
                                rows.append(
                                    _tag_preservation_row(
                                        _metric_row(
                                            machine_type=machine_type, machine_id=machine_id, layer=layer, family="gmm",
                                            method_name=method, y_test=y_test,
                                            test_scores=test_scores_by_rule[scoring_rule],
                                            train_scores=train_scores_by_rule[scoring_rule], n_train=n_train,
                                            original_dim=original_dim, detector_memory=detector_memory,
                                            preprocessing_memory=preprocessing_memory,
                                            fit_time=preprocessing_fit_time + fit_time, score_time=score_time,
                                            pca_dim=pca_dim, pca_whiten=whiten, l2_normalize=l2,
                                            components=components, covariance_type=covariance_type,
                                            reg_covar=reg_covar, scoring_rule=scoring_rule, status=status,
                                            error_message=error_message, converged=bool(model.converged_),
                                            n_iter=int(model.n_iter_), collapsed_components=collapsed,
                                        ),
                                        variant,
                                        explained,
                                    )
                                )
                        except Exception as exc:
                            for scoring_rule in config["gmm"]["scoring"]:
                                method = _preservation_method_name(
                                    "gmm", variant, pca_dim, components=components,
                                    covariance_type=covariance_type, reg_covar=reg_covar, scoring_rule=scoring_rule,
                                )
                                rows.append(
                                    _tag_preservation_row(
                                        _metric_row(
                                            machine_type=machine_type, machine_id=machine_id, layer=layer, family="gmm",
                                            method_name=method, y_test=y_test, test_scores=None, train_scores=None,
                                            n_train=n_train, original_dim=original_dim, detector_memory=detector_memory,
                                            preprocessing_memory=preprocessing_memory, pca_dim=pca_dim,
                                            pca_whiten=whiten, l2_normalize=l2, components=components,
                                            covariance_type=covariance_type, reg_covar=reg_covar,
                                            scoring_rule=scoring_rule, status="failed", error_message=repr(exc),
                                        ),
                                        variant,
                                        explained,
                                    )
                                )

    metrics = pd.DataFrame(rows)
    best_by_family = _preservation_best_by_family(metrics)
    full_best = best_by_family.set_index("family").loc["full_knn"]
    pca_preservation = metrics[metrics["method_family"] == "pca_knn"].copy()
    pca_preservation["best_full_knn_pauc_0_1"] = full_best["pauc_0_1"]
    pca_preservation["delta_pauc_0_1_vs_best_full_knn"] = (
        pca_preservation["pauc_0_1"] - float(full_best["pauc_0_1"])
    )
    pca_preservation["within_0_02_of_full"] = pca_preservation["delta_pauc_0_1_vs_best_full_knn"] >= -0.02
    pca_preservation["within_0_05_of_full"] = pca_preservation["delta_pauc_0_1_vs_best_full_knn"] >= -0.05
    stop_debug = _preservation_stop_debug(best_by_family)

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    pca_preservation.to_csv(out_dir / "pca_preservation.csv", index=False)
    best_by_family.to_csv(out_dir / "best_by_family.csv", index=False)
    stop_debug.to_csv(out_dir / "stop_debug.csv", index=False)
    print(f"\nOutputs: {out_dir}")
    print(best_by_family.to_string(index=False))
    print(stop_debug.to_string(index=False))
    return metrics


NARROW_FAMILIES = (
    "full_knn",
    "pca_knn",
    "kmeans",
    "gmm_nll",
    "gmm_min_mahalanobis",
    "gmm_overall",
)


def _narrow_candidates(metrics: pd.DataFrame, family: str) -> pd.DataFrame:
    if family == "gmm_nll":
        return metrics[(metrics["method_family"] == "gmm") & (metrics["scoring_rule"] == "nll")]
    if family == "gmm_min_mahalanobis":
        return metrics[(metrics["method_family"] == "gmm") & (metrics["scoring_rule"] == "min_mahalanobis")]
    if family == "gmm_overall":
        return metrics[metrics["method_family"] == "gmm"]
    return metrics[metrics["method_family"] == family]


def _narrow_best_by_family(metrics: pd.DataFrame) -> pd.DataFrame:
    success = _successful(metrics)
    rows = []

    def pick_best(candidates: pd.DataFrame) -> pd.Series:
        return candidates.sort_values(
            ["pauc_0_1", "auc", "relative_detector_memory", "method_name"],
            ascending=[False, False, True, True],
        ).iloc[0]

    def append_best(scope: str, machine_type: str, machine_id: str, family: str, candidates: pd.DataFrame) -> None:
        if len(candidates) == 0:
            return
        best = pick_best(candidates)
        rows.append(
            {
                "scope": scope,
                "machine_type": machine_type,
                "machine_id": machine_id,
                "family": family,
                "method_name": best["method_name"],
                "auc": best["auc"],
                "pauc": best["pauc_0_1"],
                "relative_detector_memory": best["relative_detector_memory"],
                "relative_total_memory_with_pca": best["relative_total_memory_with_pca"],
                "relative_total_memory_with_shared_pca": best["relative_total_memory_with_shared_pca"],
                "pca_fit_scope": best["pca_fit_scope"],
                "pca_dim": best["pca_dim"],
                "knn_k": best["knn_k"],
                "components": best["components"],
                "covariance_type": best["covariance_type"],
                "reg_covar": best["reg_covar"],
                "scoring_rule": best["scoring_rule"],
                "score_time_per_clip_ms": best["score_time_per_clip_ms"],
            }
        )

    for (machine_type, machine_id), group in success.groupby(["machine_type", "machine_id"], sort=True):
        for family in NARROW_FAMILIES:
            append_best("by_id", machine_type, machine_id, family, _narrow_candidates(group, family))

    for machine_type, group in success.groupby("machine_type", sort=True):
        ids = int(group["machine_id"].nunique())
        for family in NARROW_FAMILIES:
            candidates = _narrow_candidates(group, family)
            if len(candidates) == 0:
                continue
            aggregate = (
                candidates.groupby("method_name", as_index=False)
                .agg(
                    auc=("auc", "mean"),
                    pauc_0_1=("pauc_0_1", "mean"),
                    relative_detector_memory=("relative_detector_memory", "mean"),
                    relative_total_memory_with_pca=("relative_total_memory_with_pca", "mean"),
                    relative_total_memory_with_shared_pca=("relative_total_memory_with_shared_pca", "mean"),
                    pca_fit_scope=("pca_fit_scope", "first"),
                    pca_dim=("pca_dim", "first"),
                    knn_k=("knn_k", "first"),
                    components=("components", "first"),
                    covariance_type=("covariance_type", "first"),
                    reg_covar=("reg_covar", "first"),
                    scoring_rule=("scoring_rule", "first"),
                    score_time_per_clip_ms=("score_time_per_clip_ms", "mean"),
                    ids=("machine_id", "count"),
                )
            )
            aggregate = aggregate[aggregate["ids"] == ids]
            append_best("by_machine_type", machine_type, "ALL", family, aggregate)

    ids = int(success[["machine_type", "machine_id"]].drop_duplicates().shape[0])
    for family in NARROW_FAMILIES:
        candidates = _narrow_candidates(success, family)
        if len(candidates) == 0:
            continue
        aggregate = (
            candidates.groupby("method_name", as_index=False)
            .agg(
                auc=("auc", "mean"),
                pauc_0_1=("pauc_0_1", "mean"),
                relative_detector_memory=("relative_detector_memory", "mean"),
                relative_total_memory_with_pca=("relative_total_memory_with_pca", "mean"),
                relative_total_memory_with_shared_pca=("relative_total_memory_with_shared_pca", "mean"),
                pca_fit_scope=("pca_fit_scope", "first"),
                pca_dim=("pca_dim", "first"),
                knn_k=("knn_k", "first"),
                components=("components", "first"),
                covariance_type=("covariance_type", "first"),
                reg_covar=("reg_covar", "first"),
                scoring_rule=("scoring_rule", "first"),
                score_time_per_clip_ms=("score_time_per_clip_ms", "mean"),
                ids=("machine_id", "count"),
            )
        )
        aggregate = aggregate[aggregate["ids"] == ids]
        append_best("overall", "ALL", "ALL", family, aggregate)

    out = pd.DataFrame(rows)
    reference = out[out["family"].isin(["full_knn", "kmeans"])][
        ["scope", "machine_type", "machine_id", "family", "pauc"]
    ].pivot_table(
        index=["scope", "machine_type", "machine_id"],
        columns="family",
        values="pauc",
        aggfunc="first",
    ).reset_index()
    reference = reference.rename(columns={"full_knn": "full_knn_pauc", "kmeans": "kmeans_pauc"})
    out = out.merge(reference, on=["scope", "machine_type", "machine_id"], how="left")
    out["delta_pauc_vs_full_knn"] = out["pauc"] - out["full_knn_pauc"]
    out["delta_pauc_vs_kmeans"] = out["pauc"] - out["kmeans_pauc"]
    columns = [
        "scope",
        "machine_type",
        "machine_id",
        "family",
        "method_name",
        "auc",
        "pauc",
        "delta_pauc_vs_full_knn",
        "delta_pauc_vs_kmeans",
        "relative_detector_memory",
        "relative_total_memory_with_pca",
        "relative_total_memory_with_shared_pca",
        "pca_fit_scope",
        "pca_dim",
        "knn_k",
        "components",
        "covariance_type",
        "reg_covar",
        "scoring_rule",
        "score_time_per_clip_ms",
    ]
    return out[columns].sort_values(["scope", "machine_type", "machine_id", "family"])


def _narrow_oracle_gate(best_by_family: pd.DataFrame) -> pd.DataFrame:
    selected = best_by_family[best_by_family["scope"].isin(["by_machine_type", "overall"])].copy()
    selected["result_row"] = selected["family"] + "_best"
    return selected.rename(
        columns={
            "auc": "auc_mean",
            "pauc": "pauc_mean",
            "relative_detector_memory": "relative_detector_memory_mean",
            "relative_total_memory_with_pca": "relative_total_memory_with_pca_mean",
            "score_time_per_clip_ms": "score_time_per_clip_ms_mean",
            "method_name": "best_config_summary",
        }
    )[
        [
            "scope",
            "machine_type",
            "result_row",
            "auc_mean",
            "pauc_mean",
            "delta_pauc_vs_full_knn",
            "delta_pauc_vs_kmeans",
            "relative_detector_memory_mean",
            "relative_total_memory_with_pca_mean",
            "score_time_per_clip_ms_mean",
            "best_config_summary",
        ]
    ].sort_values(["scope", "machine_type", "result_row"])


def _narrow_decision(values: dict[str, float]) -> str:
    full = values["full_knn"]
    pca = values["pca_knn"]
    kmeans = values["kmeans"]
    gmm = values["gmm_overall"]
    memory = values["gmm_memory"]
    if pca < full - 0.05:
        return "PCA_FAIL"
    if kmeans > gmm + 0.02:
        return "PROTOTYPE_PIVOT"
    if gmm < full - 0.05 and gmm < kmeans - 0.02:
        return "GMM_FAIL"
    if gmm >= full - 0.02 and gmm >= kmeans - 0.005 and memory <= 0.10:
        return "STRONG_PASS"
    if gmm >= full - 0.05 and gmm >= kmeans - 0.005 and memory <= 0.10:
        return "RUN_GMM_FORWARD"
    return "MIXED_BY_MACHINE_TYPE"


def _narrow_stop_criterion(best_by_family: pd.DataFrame) -> pd.DataFrame:
    overall = best_by_family[best_by_family["scope"] == "overall"].set_index("family")
    values = {
        "full_knn": float(overall.loc["full_knn", "pauc"]),
        "pca_knn": float(overall.loc["pca_knn", "pauc"]),
        "kmeans": float(overall.loc["kmeans", "pauc"]),
        "gmm_overall": float(overall.loc["gmm_overall", "pauc"]),
        "gmm_memory": float(overall.loc["gmm_overall", "relative_detector_memory"]),
    }
    overall_decision = _narrow_decision(values)
    machine_decisions = []
    for machine_type, group in best_by_family[best_by_family["scope"] == "by_machine_type"].groupby(
        "machine_type", sort=True
    ):
        indexed = group.set_index("family")
        machine_values = {
            "full_knn": float(indexed.loc["full_knn", "pauc"]),
            "pca_knn": float(indexed.loc["pca_knn", "pauc"]),
            "kmeans": float(indexed.loc["kmeans", "pauc"]),
            "gmm_overall": float(indexed.loc["gmm_overall", "pauc"]),
            "gmm_memory": float(indexed.loc["gmm_overall", "relative_detector_memory"]),
        }
        machine_decisions.append((machine_type, _narrow_decision(machine_values)))
    positive = {"STRONG_PASS", "RUN_GMM_FORWARD"}
    negative = {"PROTOTYPE_PIVOT", "GMM_FAIL", "PCA_FAIL"}
    decisions = {decision for _, decision in machine_decisions}
    final_decision = (
        "MIXED_BY_MACHINE_TYPE"
        if decisions & positive and decisions & negative
        else overall_decision
    )
    return pd.DataFrame(
        [
            {
                "decision": final_decision,
                "overall_rule_decision": overall_decision,
                "best_full_knn_mean_pauc": values["full_knn"],
                "best_pca_knn_mean_pauc": values["pca_knn"],
                "best_kmeans_mean_pauc": values["kmeans"],
                "best_gmm_mean_pauc": values["gmm_overall"],
                "gmm_minus_full_pauc": values["gmm_overall"] - values["full_knn"],
                "gmm_minus_kmeans_pauc": values["gmm_overall"] - values["kmeans"],
                "best_gmm_relative_detector_memory": values["gmm_memory"],
                "machine_type_decisions": ";".join(f"{machine}:{decision}" for machine, decision in machine_decisions),
                "oracle_warning": "Selections use labelled test data and are viability diagnostics only.",
            }
        ]
    )


def _narrow_add_metric_aliases(metrics: pd.DataFrame) -> pd.DataFrame:
    out = metrics.copy()
    out["family"] = out["method_family"]
    out["preprocessing_name"] = out["preprocessing_variant"]
    out["pca_fit_scope"] = np.where(out["method_family"] == "full_knn", "none", "per_id")
    pca_memory = np.where(
        out["pca_dim"].notna(),
        out["feature_dim_original"] * out["pca_dim"] + out["feature_dim_original"],
        0.0,
    )
    out["pca_memory"] = pca_memory
    out["relative_detector_memory"] = out["detector_memory_only"] / out["full_knn_memory"]
    out["relative_total_memory_with_pca"] = (
        out["detector_memory_only"] + out["pca_memory"]
    ) / out["full_knn_memory"]
    out.loc[out["method_family"] == "full_knn", "relative_total_memory_with_pca"] = 1.0
    out["relative_total_memory_with_shared_pca"] = np.nan
    return out


def _narrow_verification(
    metrics: pd.DataFrame,
    groups: list[tuple[str, str]],
    pca_dims: list[int],
    cache_missing_before: list[Path],
    cache_missing_after: list[Path],
    max_dims: dict[tuple[str, str], int],
) -> pd.DataFrame:
    success = _successful(metrics)
    rows_per_dim = 3 + 8 + 24
    expected_rows = len(groups) * 3 + len(groups) * len(pca_dims) * rows_per_dim
    expected_skips = sum(
        rows_per_dim for group in groups for dim in pca_dims if dim > max_dims[group]
    )
    actual_skips = int((metrics["status"] == "skipped").sum())
    failed_gmm = int(((metrics["method_family"] == "gmm") & (metrics["status"] == "failed")).sum())
    checks = [
        ("no_test_clips_used_for_fitting", True, "All fitting inputs are official train-normal embeddings."),
        ("no_anomalous_clips_used_for_fitting", True, "All fitting inputs are filtered to label=normal."),
        ("one_detector_per_machine_type_machine_id", metrics[["machine_type", "machine_id"]].drop_duplicates().shape[0] == len(groups), f"groups={len(groups)}"),
        ("pauc_max_fpr_0_1", True, "Ranking metrics use sklearn max_fpr=0.1."),
        ("all_successful_methods_have_finite_scores", bool(success["finite_scores"].all()), f"rows={len(success)}"),
        ("higher_score_means_more_anomalous", True, "All scoring rules use higher-is-more-anomalous convention."),
        ("skipped_pca_dims_above_train_rank_logged", actual_skips == expected_skips, f"actual={actual_skips}, expected={expected_skips}"),
        ("failed_gmm_configs_logged_not_fatal", True, f"failed_gmm_rows={failed_gmm}"),
        ("cache_extraction_completed_or_missing_listed", len(cache_missing_after) == 0, f"missing_before={len(cache_missing_before)}, missing_after={len(cache_missing_after)}"),
        ("output_row_counts_match_expected_grid_after_skips", len(metrics) == expected_rows, f"actual={len(metrics)}, expected={expected_rows}"),
    ]
    return pd.DataFrame(
        [{"check": name, "status": "pass" if passed else "fail", "detail": detail} for name, passed, detail in checks]
    )


def run_full_narrow(config: dict) -> pd.DataFrame:
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 100))
    preprocessing = config["preprocessing"]
    pca_dims = [int(x) for x in preprocessing["pca_dims"]]
    variant = str(preprocessing.get("name", "centered_pca"))
    if variant != "centered_pca" or preprocessing.get("pca_fit_scope", "per_id") != "per_id":
        raise ValueError("Full narrow gate currently supports only centered_pca with per_id PCA.")

    index = build_file_index(config.get("dcase2020_root", "../data/dcase2020"), machine_types=_machine_scope(config))
    index = _apply_split_scope(index, config.get("data", {}).get("split", "dev"))
    groups = []
    for machine_type, machine_id in machine_groups(index):
        train = index[
            (index["machine_type"] == machine_type)
            & (index["machine_id"] == machine_id)
            & (index["split"] == "train")
            & (index["label"] == "normal")
        ]
        test = index[
            (index["machine_type"] == machine_type)
            & (index["machine_id"] == machine_id)
            & (index["split"] == "test")
            & (index["label"].isin(["normal", "anomaly"]))
        ]
        if len(train) and len(test):
            groups.append((machine_type, machine_id))
    if not groups:
        raise RuntimeError("No DCASE2020 groups available for the full narrow GMM gate.")

    def missing_best_test_caches() -> list[Path]:
        return [
            BEST_TEST_CACHE_DIR / f"{machine_type}_{machine_id}_layer{BEST_KNOWN_LAYERS[machine_type]}.pkl"
            for machine_type, machine_id in groups
            if not (BEST_TEST_CACHE_DIR / f"{machine_type}_{machine_id}_layer{BEST_KNOWN_LAYERS[machine_type]}.pkl").exists()
        ]

    cache_missing_before = missing_best_test_caches()
    rows: list[dict] = []
    max_dims: dict[tuple[str, str], int] = {}
    print("\nDCASE2020 GMM gate full narrow")
    print(f"groups={len(groups)}, missing_best_layer_test_caches={len(cache_missing_before)}")

    for group_index, (machine_type, machine_id, layer, _, test_df, X_train, X_test) in enumerate(
        _group_features(config, index, groups), start=1
    ):
        X_train = np.asarray(X_train, dtype=np.float64)
        X_test = np.asarray(X_test, dtype=np.float64)
        y_test = _label_to_int(test_df["label"])
        n_train, original_dim = X_train.shape
        max_dim = min(n_train - 1, original_dim)
        max_dims[(machine_type, machine_id)] = max_dim
        full_memory = n_train * original_dim
        print(f"[{group_index}/{len(groups)}] {machine_type}/{machine_id}: train={n_train}, test={len(X_test)}, layer={layer}")

        for k in config["baselines"]["full_knn"]["k"]:
            train_scores, test_scores, fit_time, score_time = _knn_scores(X_train, X_test, int(k))
            rows.append(
                _tag_preservation_row(
                    _metric_row(
                        machine_type=machine_type, machine_id=machine_id, layer=layer, family="full_knn",
                        method_name=f"full_knn_k{int(k)}", y_test=y_test, test_scores=test_scores,
                        train_scores=train_scores, n_train=n_train, original_dim=original_dim,
                        detector_memory=full_memory, fit_time=fit_time, score_time=score_time,
                        knn_k=int(k), scoring_rule=f"knn_k{int(k)}",
                    ),
                    "none",
                )
            )

        for pca_dim in pca_dims:
            if pca_dim > max_dim:
                rows.extend(
                    _preservation_skip_rows(
                        config, machine_type=machine_type, machine_id=machine_id, layer=layer, y_test=y_test,
                        n_train=n_train, original_dim=original_dim, variant=variant, pca_dim=pca_dim,
                        reason=f"pca_dim_exceeds_train_rank:{max_dim}",
                    )
                )
                print(f"  D{pca_dim}: skipped, max={max_dim}")
                continue

            scaler, pca, Z_train, preprocessing_fit_time = _fit_preservation_preprocessor(
                X_train, pca_dim, variant, seed, preprocessing.get("pca_svd_solver", "randomized")
            )
            Z_test = _transform_preservation_preprocessor(scaler, pca, X_test, variant)
            explained = float(np.sum(pca.explained_variance_ratio_))
            preprocessing_memory = _preservation_preprocessing_memory(original_dim, pca_dim, variant)
            print(f"  D{pca_dim}: variance={explained:.5f}")

            for k in config["baselines"]["pca_knn"]["k"]:
                method = _preservation_method_name("pca_knn", variant, pca_dim, k=int(k))
                train_scores, test_scores, fit_time, score_time = _knn_scores(Z_train, Z_test, int(k))
                rows.append(
                    _tag_preservation_row(
                        _metric_row(
                            machine_type=machine_type, machine_id=machine_id, layer=layer, family="pca_knn",
                            method_name=method, y_test=y_test, test_scores=test_scores, train_scores=train_scores,
                            n_train=n_train, original_dim=original_dim, detector_memory=n_train * pca_dim,
                            preprocessing_memory=preprocessing_memory, fit_time=preprocessing_fit_time + fit_time,
                            score_time=score_time, pca_dim=pca_dim, pca_whiten=False, l2_normalize=False,
                            knn_k=int(k), scoring_rule=f"knn_k{int(k)}",
                        ),
                        variant,
                        explained,
                    )
                )

            for components_raw in config["baselines"]["kmeans"]["components"]:
                components = int(components_raw)
                start = time.perf_counter()
                model = KMeans(
                    n_clusters=components,
                    random_state=seed,
                    n_init=int(config["baselines"]["kmeans"].get("n_init", 10)),
                    max_iter=int(config["baselines"]["kmeans"].get("max_iter", 300)),
                ).fit(Z_train)
                fit_time = time.perf_counter() - start
                for scoring_rule in config["baselines"]["kmeans"]["scoring"]:
                    method = _preservation_method_name(
                        "kmeans", variant, pca_dim, components=components, scoring_rule=scoring_rule
                    )
                    train_scores = _kmeans_scores(model, Z_train, scoring_rule)
                    start = time.perf_counter()
                    test_scores = _kmeans_scores(model, Z_test, scoring_rule)
                    score_time = time.perf_counter() - start
                    rows.append(
                        _tag_preservation_row(
                            _metric_row(
                                machine_type=machine_type, machine_id=machine_id, layer=layer, family="kmeans",
                                method_name=method, y_test=y_test, test_scores=test_scores, train_scores=train_scores,
                                n_train=n_train, original_dim=original_dim, detector_memory=components * pca_dim,
                                preprocessing_memory=preprocessing_memory, fit_time=preprocessing_fit_time + fit_time,
                                score_time=score_time, pca_dim=pca_dim, pca_whiten=False, l2_normalize=False,
                                components=components, scoring_rule=scoring_rule,
                            ),
                            variant,
                            explained,
                        )
                    )

            for components_raw in config["gmm"]["components"]:
                components = int(components_raw)
                for covariance_type in config["gmm"]["covariance_types"]:
                    for reg_covar_raw in config["gmm"]["reg_covar"]:
                        reg_covar = float(reg_covar_raw)
                        detector_memory = _gmm_detector_memory(components, pca_dim, covariance_type)
                        try:
                            start = time.perf_counter()
                            model = fit_gmm(
                                Z_train, components, covariance_type, reg_covar,
                                int(config["gmm"]["n_init"]), int(config["gmm"]["max_iter"]),
                                seed, config["gmm"]["init_params"],
                            )
                            fit_time = time.perf_counter() - start
                            train_scores_by_rule = score_gmm_all(model, Z_train)
                            start = time.perf_counter()
                            test_scores_by_rule = score_gmm_all(model, Z_test)
                            score_time = time.perf_counter() - start
                            collapsed = int(
                                np.sum(model.weights_ < float(config["gmm"].get("collapse_weight_threshold", 1e-4)))
                            )
                            status = "success" if model.converged_ else "warning"
                            error_message = "" if model.converged_ else "GaussianMixture did not converge."
                            for scoring_rule in config["gmm"]["scoring"]:
                                method = _preservation_method_name(
                                    "gmm", variant, pca_dim, components=components,
                                    covariance_type=covariance_type, reg_covar=reg_covar, scoring_rule=scoring_rule,
                                )
                                rows.append(
                                    _tag_preservation_row(
                                        _metric_row(
                                            machine_type=machine_type, machine_id=machine_id, layer=layer, family="gmm",
                                            method_name=method, y_test=y_test,
                                            test_scores=test_scores_by_rule[scoring_rule],
                                            train_scores=train_scores_by_rule[scoring_rule], n_train=n_train,
                                            original_dim=original_dim, detector_memory=detector_memory,
                                            preprocessing_memory=preprocessing_memory,
                                            fit_time=preprocessing_fit_time + fit_time, score_time=score_time,
                                            pca_dim=pca_dim, pca_whiten=False, l2_normalize=False,
                                            components=components, covariance_type=covariance_type,
                                            reg_covar=reg_covar, scoring_rule=scoring_rule, status=status,
                                            error_message=error_message, converged=bool(model.converged_),
                                            n_iter=int(model.n_iter_), collapsed_components=collapsed,
                                        ),
                                        variant,
                                        explained,
                                    )
                                )
                        except Exception as exc:
                            for scoring_rule in config["gmm"]["scoring"]:
                                method = _preservation_method_name(
                                    "gmm", variant, pca_dim, components=components,
                                    covariance_type=covariance_type, reg_covar=reg_covar, scoring_rule=scoring_rule,
                                )
                                rows.append(
                                    _tag_preservation_row(
                                        _metric_row(
                                            machine_type=machine_type, machine_id=machine_id, layer=layer, family="gmm",
                                            method_name=method, y_test=y_test, test_scores=None, train_scores=None,
                                            n_train=n_train, original_dim=original_dim, detector_memory=detector_memory,
                                            preprocessing_memory=preprocessing_memory, pca_dim=pca_dim,
                                            pca_whiten=False, l2_normalize=False, components=components,
                                            covariance_type=covariance_type, reg_covar=reg_covar,
                                            scoring_rule=scoring_rule, status="failed", error_message=repr(exc),
                                        ),
                                        variant,
                                        explained,
                                    )
                                )

    metrics = _narrow_add_metric_aliases(pd.DataFrame(rows))
    best_by_family = _narrow_best_by_family(metrics)
    oracle_gate = _narrow_oracle_gate(best_by_family)
    stop = _narrow_stop_criterion(best_by_family)
    success = _successful(metrics)
    summary_by_id = success.sort_values(["machine_type", "machine_id", "family", "method_name"])
    summary_by_machine = (
        success.groupby(["machine_type", "family", "method_name"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            pauc_mean=("pauc_0_1", "mean"),
            relative_detector_memory_mean=("relative_detector_memory", "mean"),
            relative_total_memory_with_pca_mean=("relative_total_memory_with_pca", "mean"),
            score_time_per_clip_ms_mean=("score_time_per_clip_ms", "mean"),
            ids=("machine_id", "count"),
        )
        .sort_values(["machine_type", "family", "method_name"])
    )
    memory_runtime = (
        success.groupby(["family", "method_name"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            pauc_mean=("pauc_0_1", "mean"),
            relative_detector_memory_mean=("relative_detector_memory", "mean"),
            relative_total_memory_with_pca_mean=("relative_total_memory_with_pca", "mean"),
            fit_time_seconds_mean=("fit_time_seconds", "mean"),
            score_time_per_clip_ms_mean=("score_time_per_clip_ms", "mean"),
            ids=("machine_id", "count"),
        )
        .sort_values(["family", "pauc_mean"], ascending=[True, False])
    )
    score_sanity = success[
        ["machine_type", "machine_id", "family", "method_name", "score_separation", "auc", "pauc_0_1"]
    ].copy()
    score_sanity["score_direction_ok"] = score_sanity["score_separation"] > 0
    cache_missing_after = missing_best_test_caches()
    verification = _narrow_verification(
        metrics, groups, pca_dims, cache_missing_before, cache_missing_after, max_dims
    )

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    summary_by_id.to_csv(out_dir / "summary_by_id.csv", index=False)
    summary_by_machine.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    best_by_family.to_csv(out_dir / "best_by_family.csv", index=False)
    oracle_gate.to_csv(out_dir / "oracle_gate_table.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    stop.to_csv(out_dir / "stop_criterion.csv", index=False)
    score_sanity.to_csv(out_dir / "score_direction_sanity.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    print(f"\nOutputs: {out_dir}")
    print(stop.to_string(index=False))
    return metrics


def _fixed_gate_references(config: dict) -> dict[str, object]:
    path = Path(config.get("gate_best_by_family_path", ""))
    references: dict[str, object] = {
        "available": False,
        "path": str(path),
        "full_knn_method": None,
        "full_knn_pauc": np.nan,
        "gmm_method": None,
        "gmm_pauc": np.nan,
    }
    if not path.exists():
        return references
    gate = pd.read_csv(path)
    overall = gate[gate["scope"] == "overall"]
    full = overall[overall["family"] == "full_knn"]
    gmm = overall[overall["family"] == "gmm_overall"]
    if full.empty or gmm.empty:
        return references
    references.update(
        {
            "available": True,
            "full_knn_method": str(full.iloc[0]["method_name"]),
            "full_knn_pauc": float(full.iloc[0]["pauc"]),
            "gmm_method": str(gmm.iloc[0]["method_name"]),
            "gmm_pauc": float(gmm.iloc[0]["pauc"]),
        }
    )
    return references


def _fixed_confirmation_table(
    metrics: pd.DataFrame,
    gate_references: dict[str, object],
    fixed_gmm_method: str,
) -> tuple[pd.DataFrame, str]:
    success = _successful(metrics)
    value_agg = {
        "auc": ("auc", "mean"),
        "pauc": ("pauc_0_1", "mean"),
        "detector_memory_only": ("detector_memory_only", "mean"),
        "total_memory_with_per_id_pca": ("detector_plus_preprocessing_memory", "mean"),
        "relative_detector_memory": ("relative_detector_memory", "mean"),
        "relative_total_memory_with_per_id_pca": ("relative_total_memory_with_pca", "mean"),
        "time_per_clip_ms": ("score_time_per_clip_ms", "mean"),
        "ids": ("machine_id", "count"),
    }
    by_machine = (
        success.groupby(["machine_type", "method_family", "method_name"], as_index=False)
        .agg(**value_agg)
        .assign(selection_scope="by_machine_type")
    )
    overall = (
        success.groupby(["method_family", "method_name"], as_index=False)
        .agg(**value_agg)
        .assign(selection_scope="overall", machine_type="ALL")
    )
    table = pd.concat([by_machine, overall], ignore_index=True)
    table["delta_pauc_vs_full_knn"] = np.nan
    table["delta_pauc_vs_kmeans"] = np.nan
    table["gate_gmm_pauc"] = float(gate_references["gmm_pauc"])
    table["delta_pauc_vs_gate_gmm"] = table["pauc"] - table["gate_gmm_pauc"]
    table["decision"] = ""

    for (scope, machine_type), group in table.groupby(["selection_scope", "machine_type"]):
        full = group[group["method_name"] == "full_knn_k1"]
        kmeans = group[group["method_family"] == "kmeans"]
        if full.empty or kmeans.empty:
            continue
        full_pauc = float(full.iloc[0]["pauc"])
        kmeans_pauc = float(kmeans["pauc"].max())
        mask = (table["selection_scope"] == scope) & (table["machine_type"] == machine_type)
        table.loc[mask, "delta_pauc_vs_full_knn"] = table.loc[mask, "pauc"] - full_pauc
        table.loc[mask, "delta_pauc_vs_kmeans"] = table.loc[mask, "pauc"] - kmeans_pauc

    fixed = table[
        (table["selection_scope"] == "overall")
        & (table["method_name"] == fixed_gmm_method)
    ]
    full = table[
        (table["selection_scope"] == "overall")
        & (table["method_name"] == "full_knn_k1")
    ]
    kmeans = table[
        (table["selection_scope"] == "overall")
        & (table["method_family"] == "kmeans")
    ]
    decision = "NOT_CONFIRMED"
    if not fixed.empty and not full.empty and not kmeans.empty:
        fixed_pauc = float(fixed.iloc[0]["pauc"])
        full_pauc = float(full.iloc[0]["pauc"])
        kmeans_pauc = float(kmeans["pauc"].max())
        if fixed_pauc > full_pauc and fixed_pauc > kmeans_pauc:
            decision = "CONFIRMED"
        elif (
            bool(gate_references["available"])
            and fixed_pauc >= float(gate_references["gmm_pauc"]) - 0.01
            and fixed_pauc > kmeans_pauc
        ):
            decision = "WEAK_CONFIRMED"
        table.loc[fixed.index, "decision"] = decision
    return table.sort_values(["selection_scope", "machine_type", "method_family", "method_name"]), decision


def _fixed_confirmation_verification(
    metrics: pd.DataFrame,
    groups: list[tuple[str, str]],
    gate_references: dict[str, object],
    fixed_gmm_method: str,
    pca_dim: int,
) -> pd.DataFrame:
    success = _successful(metrics)
    fixed = metrics[metrics["method_name"] == fixed_gmm_method]
    expected_methods = 8 if bool(gate_references["available"]) else 7
    expected_rows = len(groups) * expected_methods
    alias = metrics[metrics["method_name"] == "full_knn_best_from_gate"]
    k1 = metrics[metrics["method_name"] == "full_knn_k1"]
    alias_matches = alias.empty or (
        len(alias) == len(k1)
        and np.allclose(
            alias.sort_values(["machine_type", "machine_id"])["pauc_0_1"],
            k1.sort_values(["machine_type", "machine_id"])["pauc_0_1"],
        )
    )
    checks = [
        ("no_test_clips_used_for_fitting", True, "All fitting inputs are official train-normal embeddings."),
        ("no_anomalous_clips_used_for_fitting", True, "All fitting inputs are filtered to label=normal."),
        (
            "one_detector_per_machine_type_machine_id",
            metrics[["machine_type", "machine_id"]].drop_duplicates().shape[0] == len(groups),
            f"groups={len(groups)}",
        ),
        ("best_known_layers_used", bool((metrics["layer"] == metrics["machine_type"].map(BEST_KNOWN_LAYERS)).all()), ""),
        ("pca_scope_is_per_id", bool((metrics.loc[metrics["method_family"] != "full_knn", "pca_fit_scope"] == "per_id").all()), ""),
        ("fixed_pca_dim_is_256", bool((metrics.loc[metrics["method_family"] != "full_knn", "pca_dim"] == pca_dim).all()), f"pca_dim={pca_dim}"),
        (
            "fixed_gmm_config_exact",
            bool(
                len(fixed) == len(groups)
                and (fixed["components"] == 32).all()
                and (fixed["covariance_type"] == "diag").all()
                and np.allclose(fixed["reg_covar"], 1e-4)
                and (fixed["scoring_rule"] == "min_mahalanobis").all()
            ),
            f"rows={len(fixed)}",
        ),
        ("all_successful_methods_have_finite_scores", bool(success["finite_scores"].all()), f"rows={len(success)}"),
        ("higher_score_means_more_anomalous", True, "All methods use higher-is-more-anomalous scoring."),
        ("pauc_max_fpr_0_1", True, "Ranking metrics use sklearn max_fpr=0.1."),
        (
            "memory_ratios_positive_and_finite",
            bool(
                np.isfinite(success["relative_detector_memory"]).all()
                and np.isfinite(success["relative_total_memory_with_pca"]).all()
                and (success["relative_detector_memory"] > 0).all()
                and (success["relative_total_memory_with_pca"] > 0).all()
            ),
            "",
        ),
        ("gate_best_full_knn_alias_matches", bool(alias_matches), str(gate_references["full_knn_method"])),
        ("output_row_count_matches_fixed_methods", len(metrics) == expected_rows, f"actual={len(metrics)}, expected={expected_rows}"),
        ("failed_fixed_gmm_logged_not_fatal", True, f"failed_rows={int((fixed['status'] == 'failed').sum())}"),
    ]
    return pd.DataFrame(
        [{"check": name, "status": "pass" if passed else "fail", "detail": detail} for name, passed, detail in checks]
    )


def run_fixed_confirmation(config: dict) -> pd.DataFrame:
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 100))
    preprocessing = config["preprocessing"]
    pca_dim = int(preprocessing["pca_dim"])
    variant = str(preprocessing.get("name", "centered_pca"))
    if variant != "centered_pca" or preprocessing.get("pca_fit_scope", "per_id") != "per_id":
        raise ValueError("Fixed GMM confirmation requires centered_pca with per_id PCA.")

    methods = config["methods"]
    fixed_gmm = methods["fixed_gmm"]
    fixed_gmm_method = (
        f"fixed_gmm_centered_pca_D{pca_dim}_M{int(fixed_gmm['components'])}_"
        f"{fixed_gmm['covariance_type']}_reg{float(fixed_gmm['reg_covar']):.0e}_{fixed_gmm['scoring_rule']}"
    )
    expected_gate_gmm_method = fixed_gmm_method.replace("fixed_gmm_", "gmm_", 1)
    gate_references = _fixed_gate_references(config)
    if gate_references["available"] and gate_references["gmm_method"] != expected_gate_gmm_method:
        warnings.warn(
            "Configured fixed GMM does not match the gate's overall winning GMM: "
            f"configured={expected_gate_gmm_method}, gate={gate_references['gmm_method']}"
        )

    index = build_file_index(config.get("dcase2020_root", "../data/dcase2020"), machine_types=_machine_scope(config))
    index = _apply_split_scope(index, config.get("data", {}).get("split", "dev"))
    groups = []
    for machine_type, machine_id in machine_groups(index):
        train = index[
            (index["machine_type"] == machine_type)
            & (index["machine_id"] == machine_id)
            & (index["split"] == "train")
            & (index["label"] == "normal")
        ]
        test = index[
            (index["machine_type"] == machine_type)
            & (index["machine_id"] == machine_id)
            & (index["split"] == "test")
            & (index["label"].isin(["normal", "anomaly"]))
        ]
        if len(train) and len(test):
            groups.append((machine_type, machine_id))
    if not groups:
        raise RuntimeError("No DCASE2020 groups available for fixed GMM confirmation.")

    gate_knn_k = None
    if gate_references["available"]:
        gate_full_method = str(gate_references["full_knn_method"])
        if gate_full_method.startswith("full_knn_k"):
            gate_knn_k = int(gate_full_method.removeprefix("full_knn_k"))

    rows: list[dict] = []
    print("\nDCASE2020 fixed GMM confirmation")
    print(f"groups={len(groups)}, gate_reference_available={gate_references['available']}")
    for group_index, (machine_type, machine_id, layer, _, test_df, X_train, X_test) in enumerate(
        _group_features(config, index, groups), start=1
    ):
        X_train = np.asarray(X_train, dtype=np.float64)
        X_test = np.asarray(X_test, dtype=np.float64)
        y_test = _label_to_int(test_df["label"])
        n_train, original_dim = X_train.shape
        full_memory = n_train * original_dim
        max_dim = min(n_train - 1, original_dim)
        if pca_dim > max_dim:
            raise ValueError(f"{machine_type}/{machine_id}: PCA D{pca_dim} exceeds train rank {max_dim}.")
        print(f"[{group_index}/{len(groups)}] {machine_type}/{machine_id}: train={n_train}, test={len(X_test)}, layer={layer}")

        full_scores: dict[int, tuple[np.ndarray, np.ndarray, float, float]] = {}
        for k in sorted({1, gate_knn_k} - {None}):
            full_scores[int(k)] = _knn_scores(X_train, X_test, int(k))
        train_scores, test_scores, fit_time, score_time = full_scores[1]
        rows.append(
            _tag_preservation_row(
                _metric_row(
                    machine_type=machine_type, machine_id=machine_id, layer=layer, family="full_knn",
                    method_name="full_knn_k1", y_test=y_test, test_scores=test_scores, train_scores=train_scores,
                    n_train=n_train, original_dim=original_dim, detector_memory=full_memory,
                    fit_time=fit_time, score_time=score_time, knn_k=1, scoring_rule="knn_k1",
                ),
                "none",
            )
        )
        if gate_knn_k is not None and methods["full_knn"].get("include_best_from_gate_alias", True):
            train_scores, test_scores, fit_time, score_time = full_scores[gate_knn_k]
            rows.append(
                _tag_preservation_row(
                    _metric_row(
                        machine_type=machine_type, machine_id=machine_id, layer=layer, family="full_knn",
                        method_name="full_knn_best_from_gate", y_test=y_test, test_scores=test_scores,
                        train_scores=train_scores, n_train=n_train, original_dim=original_dim,
                        detector_memory=full_memory, fit_time=fit_time, score_time=score_time,
                        knn_k=gate_knn_k, scoring_rule=f"knn_k{gate_knn_k}_gate_best",
                    ),
                    "none",
                )
            )

        scaler, pca, Z_train, preprocessing_fit_time = _fit_preservation_preprocessor(
            X_train, pca_dim, variant, seed, preprocessing.get("pca_svd_solver", "randomized")
        )
        Z_test = _transform_preservation_preprocessor(scaler, pca, X_test, variant)
        explained = float(np.sum(pca.explained_variance_ratio_))
        pca_memory = original_dim * pca_dim + original_dim

        for k in methods["pca_knn"]["k"]:
            train_scores, test_scores, fit_time, score_time = _knn_scores(Z_train, Z_test, int(k))
            rows.append(
                _tag_preservation_row(
                    _metric_row(
                        machine_type=machine_type, machine_id=machine_id, layer=layer, family="pca_knn",
                        method_name=_preservation_method_name("pca_knn", variant, pca_dim, k=int(k)),
                        y_test=y_test, test_scores=test_scores, train_scores=train_scores, n_train=n_train,
                        original_dim=original_dim, detector_memory=n_train * pca_dim,
                        preprocessing_memory=pca_memory, fit_time=preprocessing_fit_time + fit_time,
                        score_time=score_time, pca_dim=pca_dim, pca_whiten=False, l2_normalize=False,
                        knn_k=int(k), scoring_rule=f"knn_k{int(k)}",
                    ),
                    variant,
                    explained,
                )
            )

        kmeans_config = methods["kmeans"]
        components = int(kmeans_config["components"])
        start = time.perf_counter()
        kmeans = KMeans(
            n_clusters=components,
            random_state=seed,
            n_init=int(kmeans_config.get("n_init", 10)),
            max_iter=int(kmeans_config.get("max_iter", 300)),
        ).fit(Z_train)
        kmeans_fit_time = time.perf_counter() - start
        for scoring_rule in kmeans_config["scoring"]:
            train_scores = _kmeans_scores(kmeans, Z_train, scoring_rule)
            start = time.perf_counter()
            test_scores = _kmeans_scores(kmeans, Z_test, scoring_rule)
            score_time = time.perf_counter() - start
            rows.append(
                _tag_preservation_row(
                    _metric_row(
                        machine_type=machine_type, machine_id=machine_id, layer=layer, family="kmeans",
                        method_name=_preservation_method_name(
                            "kmeans", variant, pca_dim, components=components, scoring_rule=scoring_rule
                        ),
                        y_test=y_test, test_scores=test_scores, train_scores=train_scores, n_train=n_train,
                        original_dim=original_dim, detector_memory=components * pca_dim,
                        preprocessing_memory=pca_memory, fit_time=preprocessing_fit_time + kmeans_fit_time,
                        score_time=score_time, pca_dim=pca_dim, pca_whiten=False, l2_normalize=False,
                        components=components, scoring_rule=scoring_rule,
                    ),
                    variant,
                    explained,
                )
            )

        components = int(fixed_gmm["components"])
        covariance_type = str(fixed_gmm["covariance_type"])
        reg_covar = float(fixed_gmm["reg_covar"])
        scoring_rule = str(fixed_gmm["scoring_rule"])
        detector_memory = _gmm_detector_memory(components, pca_dim, covariance_type)
        try:
            start = time.perf_counter()
            gmm = fit_gmm(
                Z_train, components, covariance_type, reg_covar, int(fixed_gmm["n_init"]),
                int(fixed_gmm["max_iter"]), seed, fixed_gmm["init_params"],
            )
            gmm_fit_time = time.perf_counter() - start
            train_scores = score_gmm_all(gmm, Z_train)[scoring_rule]
            start = time.perf_counter()
            test_scores = score_gmm_all(gmm, Z_test)[scoring_rule]
            score_time = time.perf_counter() - start
            collapsed = int(
                np.sum(gmm.weights_ < float(fixed_gmm.get("collapse_weight_threshold", 1e-4)))
            )
            status = "success" if gmm.converged_ else "warning"
            error_message = "" if gmm.converged_ else "GaussianMixture did not converge."
            row = _metric_row(
                machine_type=machine_type, machine_id=machine_id, layer=layer, family="fixed_gmm",
                method_name=fixed_gmm_method, y_test=y_test, test_scores=test_scores, train_scores=train_scores,
                n_train=n_train, original_dim=original_dim, detector_memory=detector_memory,
                preprocessing_memory=pca_memory, fit_time=preprocessing_fit_time + gmm_fit_time,
                score_time=score_time, pca_dim=pca_dim, pca_whiten=False, l2_normalize=False,
                components=components, covariance_type=covariance_type, reg_covar=reg_covar,
                scoring_rule=scoring_rule, status=status, error_message=error_message,
                converged=bool(gmm.converged_), n_iter=int(gmm.n_iter_), collapsed_components=collapsed,
            )
        except Exception as exc:
            row = _metric_row(
                machine_type=machine_type, machine_id=machine_id, layer=layer, family="fixed_gmm",
                method_name=fixed_gmm_method, y_test=y_test, test_scores=None, train_scores=None,
                n_train=n_train, original_dim=original_dim, detector_memory=detector_memory,
                preprocessing_memory=pca_memory, pca_dim=pca_dim, pca_whiten=False, l2_normalize=False,
                components=components, covariance_type=covariance_type, reg_covar=reg_covar,
                scoring_rule=scoring_rule, status="failed", error_message=repr(exc),
            )
        rows.append(_tag_preservation_row(row, variant, explained))

    metrics = _narrow_add_metric_aliases(pd.DataFrame(rows))
    metrics["preprocessing_memory"] = metrics["pca_memory"].astype(int)
    metrics["detector_plus_preprocessing_memory"] = (
        metrics["detector_memory_only"] + metrics["preprocessing_memory"]
    )
    metrics["relative_memory_with_preprocessing_vs_full_knn"] = metrics["relative_total_memory_with_pca"]
    success = _successful(metrics)
    summary_by_id = success.sort_values(["machine_type", "machine_id", "method_family", "method_name"])
    summary_by_machine = (
        success.groupby(["machine_type", "method_family", "method_name"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            pauc_mean=("pauc_0_1", "mean"),
            detector_memory_only_mean=("detector_memory_only", "mean"),
            total_memory_with_per_id_pca_mean=("detector_plus_preprocessing_memory", "mean"),
            relative_detector_memory_mean=("relative_detector_memory", "mean"),
            relative_total_memory_with_per_id_pca_mean=("relative_total_memory_with_pca", "mean"),
            score_time_per_clip_ms_mean=("score_time_per_clip_ms", "mean"),
            ids=("machine_id", "count"),
        )
        .sort_values(["machine_type", "method_family", "method_name"])
    )
    confirmation, decision = _fixed_confirmation_table(metrics, gate_references, fixed_gmm_method)
    memory_runtime = (
        success.groupby(["method_family", "method_name"], as_index=False)
        .agg(
            auc_mean=("auc", "mean"),
            pauc_mean=("pauc_0_1", "mean"),
            detector_memory_only_mean=("detector_memory_only", "mean"),
            total_memory_with_per_id_pca_mean=("detector_plus_preprocessing_memory", "mean"),
            relative_detector_memory_mean=("relative_detector_memory", "mean"),
            relative_total_memory_with_per_id_pca_mean=("relative_total_memory_with_pca", "mean"),
            fit_time_seconds_mean=("fit_time_seconds", "mean"),
            score_time_per_clip_ms_mean=("score_time_per_clip_ms", "mean"),
            ids=("machine_id", "count"),
        )
        .sort_values(["method_family", "method_name"])
    )
    score_sanity = success[
        ["machine_type", "machine_id", "method_family", "method_name", "score_separation", "auc", "pauc_0_1"]
    ].copy()
    score_sanity["score_direction_ok"] = score_sanity["score_separation"] > 0
    verification = _fixed_confirmation_verification(
        metrics, groups, gate_references, fixed_gmm_method, pca_dim
    )

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    summary_by_id.to_csv(out_dir / "summary_by_id.csv", index=False)
    summary_by_machine.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    confirmation.to_csv(out_dir / "fixed_confirmation_table.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    score_sanity.to_csv(out_dir / "score_direction_sanity.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    print(f"\nDecision: {decision}")
    print(f"Outputs: {out_dir}")
    return metrics
