from __future__ import annotations

import time

import numpy as np
from sklearn.cluster import KMeans


def nearest_source_indices(
    source: np.ndarray,
    target: np.ndarray,
    k: int,
) -> np.ndarray:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    k_eff = min(int(k), len(source))
    if k_eff <= 0:
        raise ValueError("Analytic MemMixup requires at least one source neighbor.")
    squared = (
        np.sum(target * target, axis=1, keepdims=True)
        + np.sum(source * source, axis=1)[None, :]
        - 2.0 * target @ source.T
    )
    return np.argsort(np.maximum(squared, 0.0), axis=1)[:, :k_eff]


def build_analytic_components(
    source: np.ndarray,
    target: np.ndarray,
    neighbor_indices: np.ndarray,
    alpha: float,
    reg: float,
    clusters: int | None,
    seed: int,
    kmeans_n_init: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    means = []
    variances = []
    source_scale = 1.0 - float(alpha)
    cached_labels: dict[tuple[int, ...], np.ndarray] = {}
    for target_index, indices in enumerate(np.asarray(neighbor_indices, dtype=int)):
        neighbors = source[indices]
        if clusters is None:
            groups = [neighbors]
        else:
            cluster_count = min(int(clusters), len(neighbors))
            cache_key = tuple(indices.tolist())
            labels = cached_labels.get(cache_key)
            if labels is None:
                labels = KMeans(
                    n_clusters=cluster_count,
                    random_state=int(seed),
                    n_init=int(kmeans_n_init),
                ).fit_predict(neighbors)
                cached_labels[cache_key] = labels
            groups = [neighbors[labels == label] for label in range(cluster_count)]
        for group in groups:
            source_mean = group.mean(axis=0)
            source_variance = group.var(axis=0)
            means.append(float(alpha) * target[target_index] + source_scale * source_mean)
            variances.append(source_scale**2 * source_variance + float(reg))
    component_means = np.asarray(means, dtype=np.float64)
    component_variances = np.asarray(variances, dtype=np.float64)
    if not np.isfinite(component_means).all() or not np.isfinite(component_variances).all():
        raise FloatingPointError("Analytic MemMixup components contain non-finite values.")
    if np.any(component_variances <= 0.0):
        raise FloatingPointError("Analytic MemMixup component variances must be positive.")
    return component_means, component_variances


def build_clustered_analytic_components_with_metadata(
    source: np.ndarray,
    target: np.ndarray,
    neighbor_indices: np.ndarray,
    alpha: float,
    reg: float,
    clusters: int,
    seed: int,
    kmeans_n_init: int = 10,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    means = []
    variances = []
    target_indices = []
    cluster_labels = []
    cluster_sizes = []
    mean_source_distances = []
    source_scale = 1.0 - float(alpha)
    cached_labels: dict[tuple[int, ...], np.ndarray] = {}
    for target_index, indices in enumerate(np.asarray(neighbor_indices, dtype=int)):
        neighbors = source[indices]
        cluster_count = min(int(clusters), len(neighbors))
        cache_key = tuple(indices.tolist())
        labels = cached_labels.get(cache_key)
        if labels is None:
            labels = KMeans(
                n_clusters=cluster_count,
                random_state=int(seed),
                n_init=int(kmeans_n_init),
            ).fit_predict(neighbors)
            cached_labels[cache_key] = labels
        for label in range(cluster_count):
            group = neighbors[labels == label]
            source_mean = group.mean(axis=0)
            source_variance = group.var(axis=0)
            means.append(float(alpha) * target[target_index] + source_scale * source_mean)
            variances.append(source_scale**2 * source_variance + float(reg))
            target_indices.append(target_index)
            cluster_labels.append(label)
            cluster_sizes.append(len(group))
            mean_source_distances.append(
                np.linalg.norm(group - target[target_index], axis=1).mean()
            )
    component_means = np.asarray(means, dtype=np.float64)
    component_variances = np.asarray(variances, dtype=np.float64)
    metadata = {
        "target_index": np.asarray(target_indices, dtype=int),
        "cluster_label": np.asarray(cluster_labels, dtype=int),
        "cluster_size": np.asarray(cluster_sizes, dtype=int),
        "mean_source_distance": np.asarray(mean_source_distances, dtype=np.float64),
    }
    if not np.isfinite(component_means).all() or not np.isfinite(component_variances).all():
        raise FloatingPointError("Analytic MemMixup components contain non-finite values.")
    if not np.isfinite(metadata["mean_source_distance"]).all():
        raise FloatingPointError("Analytic MemMixup component metadata contains non-finite values.")
    if np.any(component_variances <= 0.0):
        raise FloatingPointError("Analytic MemMixup component variances must be positive.")
    return component_means, component_variances, metadata


def score_min_diagonal_mahalanobis(
    samples: np.ndarray,
    component_means: np.ndarray,
    component_variances: np.ndarray,
    batch_size: int = 128,
) -> tuple[np.ndarray, float]:
    samples = np.asarray(samples, dtype=np.float64)
    means = np.asarray(component_means, dtype=np.float64)
    variances = np.asarray(component_variances, dtype=np.float64)
    outputs = []
    start_time = time.perf_counter()
    for start in range(0, len(samples), int(batch_size)):
        batch = samples[start : start + int(batch_size)]
        squared = ((batch[:, None, :] - means[None, :, :]) ** 2 / variances[None, :, :]).sum(
            axis=2
        )
        outputs.append(squared.min(axis=1))
    elapsed = time.perf_counter() - start_time
    scores = np.concatenate(outputs)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Analytic MemMixup scoring produced non-finite values.")
    return scores, elapsed


def score_weighted_min_diagonal_mahalanobis(
    samples: np.ndarray,
    component_means: np.ndarray,
    component_variances: np.ndarray,
    component_weights: np.ndarray,
    batch_size: int = 128,
) -> tuple[np.ndarray, float]:
    samples = np.asarray(samples, dtype=np.float64)
    means = np.asarray(component_means, dtype=np.float64)
    variances = np.asarray(component_variances, dtype=np.float64)
    weights = np.asarray(component_weights, dtype=np.float64)
    if weights.shape != (len(means),):
        raise ValueError(
            f"Expected one weight per analytic component, got {weights.shape} for {len(means)}."
        )
    if not np.isfinite(weights).all() or np.any(weights <= 0.0):
        raise FloatingPointError("Analytic MemMixup component weights must be positive and finite.")
    outputs = []
    start_time = time.perf_counter()
    for start in range(0, len(samples), int(batch_size)):
        batch = samples[start : start + int(batch_size)]
        squared = ((batch[:, None, :] - means[None, :, :]) ** 2 / variances[None, :, :]).sum(
            axis=2
        )
        outputs.append((squared / weights[None, :]).min(axis=1))
    elapsed = time.perf_counter() - start_time
    scores = np.concatenate(outputs)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Weighted analytic MemMixup scoring produced non-finite values.")
    return scores, elapsed
