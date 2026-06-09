from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture


def fit_gmm(
    X: np.ndarray,
    n_components: int,
    covariance_type: str,
    reg_covar: float,
    n_init: int,
    max_iter: int,
    seed: int,
    init_params: str = "kmeans",
) -> GaussianMixture:
    model = GaussianMixture(
        n_components=int(n_components),
        covariance_type=str(covariance_type),
        reg_covar=float(reg_covar),
        n_init=int(n_init),
        max_iter=int(max_iter),
        random_state=int(seed),
        init_params=str(init_params),
    )
    return model.fit(np.asarray(X, dtype=np.float64))


def _component_mahalanobis_and_log_det(
    model: GaussianMixture,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    n_samples, n_features = X.shape
    n_components = int(model.n_components)
    mahalanobis = np.empty((n_samples, n_components), dtype=np.float64)
    log_det = np.empty(n_components, dtype=np.float64)

    if model.covariance_type == "tied":
        precision_cholesky = np.asarray(model.precisions_cholesky_, dtype=np.float64)
        component_log_det = -2.0 * np.sum(np.log(np.diag(precision_cholesky)))
    for component in range(n_components):
        diff = X - model.means_[component]
        if model.covariance_type == "diag":
            precision_cholesky = np.asarray(model.precisions_cholesky_[component], dtype=np.float64)
            mahalanobis[:, component] = np.sum((diff * precision_cholesky) ** 2, axis=1)
            log_det[component] = -2.0 * np.sum(np.log(precision_cholesky))
        elif model.covariance_type == "tied":
            transformed = diff @ precision_cholesky
            mahalanobis[:, component] = np.sum(transformed * transformed, axis=1)
            log_det[component] = component_log_det
        elif model.covariance_type == "full":
            precision_cholesky = np.asarray(model.precisions_cholesky_[component], dtype=np.float64)
            transformed = diff @ precision_cholesky
            mahalanobis[:, component] = np.sum(transformed * transformed, axis=1)
            log_det[component] = -2.0 * np.sum(np.log(np.diag(precision_cholesky)))
        else:
            raise ValueError(f"Unsupported GMM covariance type: {model.covariance_type}")

    if not np.isfinite(mahalanobis).all() or not np.isfinite(log_det).all():
        raise FloatingPointError("GMM Mahalanobis calculation produced non-finite values.")
    if np.any(mahalanobis < -1e-8):
        raise FloatingPointError("GMM Mahalanobis calculation produced negative squared distances.")
    return np.maximum(mahalanobis, 0.0), log_det


def component_log_probabilities(model: GaussianMixture, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mahalanobis, log_det = _component_mahalanobis_and_log_det(model, X)
    n_features = np.asarray(X).shape[1]
    gaussian_log_prob = -0.5 * (
        n_features * np.log(2.0 * np.pi) + log_det[None, :] + mahalanobis
    )
    weighted = gaussian_log_prob + np.log(np.maximum(model.weights_, np.finfo(float).tiny))[None, :]
    return weighted, mahalanobis


def score_gmm(model: GaussianMixture, X: np.ndarray, scoring_rule: str) -> np.ndarray:
    scores = score_gmm_all(model, X)
    if scoring_rule not in scores:
        raise ValueError(f"Unsupported GMM scoring rule: {scoring_rule}")
    return scores[scoring_rule]


def score_gmm_all(model: GaussianMixture, X: np.ndarray) -> dict[str, np.ndarray]:
    weighted_log_prob, mahalanobis = component_log_probabilities(model, X)
    responsibilities = np.exp(weighted_log_prob - logsumexp(weighted_log_prob, axis=1, keepdims=True))
    scores = {
        "nll": -logsumexp(weighted_log_prob, axis=1),
        "max_component_nll": -np.max(weighted_log_prob, axis=1),
        "min_mahalanobis": np.min(mahalanobis, axis=1),
        "posterior_weighted_mahalanobis": np.sum(responsibilities * mahalanobis, axis=1),
    }
    for scoring_rule, values in scores.items():
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            raise FloatingPointError(f"GMM {scoring_rule} produced non-finite scores.")
        scores[scoring_rule] = values
    return scores
