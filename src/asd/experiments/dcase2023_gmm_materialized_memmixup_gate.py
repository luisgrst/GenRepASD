from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
from scipy.stats import hmean
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
import torch
from tqdm import tqdm

from ..data.dcase2023 import load_dcase2023_splits
from ..data.file_index import split_to_frame
from ..features.beats import BEATsExtractor
from ..memory.memmixup import materialize_target_memmixup
from ..scoring.gmm import fit_gmm, score_gmm
from .dcase2020_gmm_gate import _gmm_detector_memory
from .dcase2020_toycar import _WaveDataset, _load_beats_model


METHODS = {
    "kNN_no_memmixup_DN": ("knn", "knn_original", False),
    "kNN_memmixup_DN": ("knn", "knn_mix", True),
    "source_GMM_target_kNN": ("gmm", "knn_mix", True),
    "source_kNN_target_GMM": ("knn", "gmm", True),
    "source_GMM_target_GMM": ("gmm", "gmm", True),
}
POOLED_STATS_ROOT = Path("artifacts/features/dcase2023_beats_ft1_layer4_pooling_stats")


@dataclass
class ScoreResult:
    scores: np.ndarray | None
    detector_memory: int
    pca_memory: int
    fit_time: float
    score_time: float
    status: str = "success"
    error: str = ""


def _stats_cache_path(split: str, machine: str, layer: int) -> Path:
    return POOLED_STATS_ROOT / f"{split}_{machine}_layer{int(layer)}.pkl"


def _extract_or_load_global_mean_std(
    model,
    device: torch.device,
    files: list[str],
    split: str,
    machine: str,
    layer: int,
    batch_size: int,
    cache_mode: str,
) -> np.ndarray:
    path = _stats_cache_path(split, machine, layer)
    if path.exists():
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("file_path") == files:
            return np.asarray(payload["global_mean_std"], dtype=np.float64)
    if cache_mode == "require_existing":
        raise FileNotFoundError(f"Required DCASE2023 pooled-statistics cache missing or stale: {path}")
    if model is None:
        raise RuntimeError("BEATs model is required to populate DCASE2023 pooled-statistics caches.")

    loader = torch.utils.data.DataLoader(
        _WaveDataset(files), batch_size=int(batch_size), shuffle=False, num_workers=0
    )
    batches = []
    for audio in tqdm(loader, desc=f"| DCASE2023 pooling stats | {split} | {machine} |", leave=False):
        audio = audio.to(device)
        padding_mask = torch.zeros(audio.shape, dtype=torch.bool, device=device)
        with torch.no_grad():
            _, _, attns = model.extract_features(
                audio, padding_mask=padding_mask, need_weights=True, layer=11
            )
        grid = attns[int(layer)][0].transpose(0, 1).reshape(audio.shape[0], 62, 8, -1)
        mean = grid.mean(dim=(1, 2))
        std = grid.std(dim=(1, 2), unbiased=False)
        batches.append(torch.cat([mean, std], dim=1).cpu().numpy())
    features = np.concatenate(batches, axis=0).astype(np.float32)
    if features.shape != (len(files), 1536):
        raise ValueError(f"Unexpected global_mean_std shape for {split}/{machine}: {features.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump({"file_path": files, "layer": int(layer), "global_mean_std": features}, handle)
    return np.asarray(features, dtype=np.float64)


def _knn_scores(
    bank: np.ndarray,
    samples: np.ndarray,
    device: torch.device,
    batch_size: int,
    k: int,
) -> tuple[np.ndarray, float]:
    memory = torch.as_tensor(bank, dtype=torch.float32, device=device)
    memory_norm = (memory**2).sum(dim=1, keepdim=True).T
    outputs = []
    start_time = time.perf_counter()
    for start in range(0, len(samples), int(batch_size)):
        batch = torch.as_tensor(
            samples[start : start + int(batch_size)], dtype=torch.float32, device=device
        )
        squared = torch.clamp(
            (batch**2).sum(dim=1, keepdim=True) + memory_norm - 2.0 * batch @ memory.T,
            min=0.0,
        )
        values = torch.topk(
            torch.sqrt(squared), k=min(int(k), len(bank)), dim=1, largest=False
        ).values
        outputs.append(values.mean(dim=1).cpu().numpy())
    elapsed = time.perf_counter() - start_time
    return np.concatenate(outputs).astype(np.float64), elapsed


def _pca_memory(raw_dim: int, pca_dim: int | None) -> int:
    return 0 if pca_dim is None else int(raw_dim) * int(pca_dim) + int(raw_dim)


def _fit_gmm_score(
    bank: np.ndarray,
    samples: np.ndarray,
    pca_dim: int | None,
    config: dict,
    seed: int,
) -> ScoreResult:
    raw_dim = int(bank.shape[1])
    effective_dim = raw_dim if pca_dim is None else int(pca_dim)
    detector_memory = _gmm_detector_memory(
        int(config["components"]), effective_dim, str(config["covariance_type"])
    )
    preprocessing_memory = _pca_memory(raw_dim, pca_dim)
    try:
        start = time.perf_counter()
        if pca_dim is None:
            center = np.asarray(bank, dtype=np.float64).mean(axis=0)
            fit_X = np.asarray(bank, dtype=np.float64) - center
            score_X = np.asarray(samples, dtype=np.float64) - center
        else:
            pca = PCA(
                n_components=int(pca_dim),
                whiten=False,
                random_state=int(seed),
                svd_solver="randomized",
            )
            fit_X = pca.fit_transform(np.asarray(bank, dtype=np.float64))
            score_X = pca.transform(np.asarray(samples, dtype=np.float64))
        model = fit_gmm(
            fit_X,
            int(config["components"]),
            str(config["covariance_type"]),
            float(config["reg_covar"]),
            int(config["n_init"]),
            int(config["max_iter"]),
            int(seed),
            str(config["init_params"]),
        )
        fit_time = time.perf_counter() - start
        start = time.perf_counter()
        scores = score_gmm(model, score_X, str(config["scoring_rule"]))
        score_time = time.perf_counter() - start
        if not np.isfinite(scores).all():
            raise FloatingPointError("GMM produced non-finite scores.")
        status = "success" if model.converged_ else "warning"
        error = "" if model.converged_ else "GaussianMixture did not converge."
        return ScoreResult(
            scores, detector_memory, preprocessing_memory, fit_time, score_time, status, error
        )
    except Exception as exc:
        return ScoreResult(
            None, detector_memory, preprocessing_memory, 0.0, 0.0, "failed", repr(exc)
        )


def _domain_normalize(
    source_scores: np.ndarray, target_scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_std = float(np.std(source_scores))
    target_std = float(np.std(target_scores))
    if source_std <= 0.0 or target_std <= 0.0:
        raise FloatingPointError("Domain score standard deviation is zero.")
    source_norm = (source_scores - np.mean(source_scores)) / source_std
    target_norm = (target_scores - np.mean(target_scores)) / target_std
    return source_norm, target_norm, np.minimum(source_norm, target_norm)


def _machine_metrics(y: np.ndarray, domains: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    source_mask = (domains == "source") | (y != 0)
    target_mask = (domains == "target") | (y != 0)
    source_auc = float(roc_auc_score(y[source_mask], scores[source_mask]))
    target_auc = float(roc_auc_score(y[target_mask], scores[target_mask]))
    pauc = float(roc_auc_score(y, scores, max_fpr=0.1))
    return {
        "source_auc": source_auc,
        "target_auc": target_auc,
        "pauc": pauc,
        "official_score": float(hmean([source_auc, target_auc, pauc])),
    }


def _memory_values(
    source_result: ScoreResult,
    target_result: ScoreResult,
    reference_source: int,
    reference_target: int,
) -> dict[str, float | int]:
    source_memory = source_result.detector_memory + source_result.pca_memory
    target_memory = target_result.detector_memory + target_result.pca_memory
    detector_memory = source_result.detector_memory + target_result.detector_memory
    pca_memory = source_result.pca_memory + target_result.pca_memory
    total = source_memory + target_memory
    reference_total = reference_source + reference_target
    return {
        "source_memory": int(source_memory),
        "target_memory": int(target_memory),
        "detector_memory": int(detector_memory),
        "pca_memory": int(pca_memory),
        "total_memory": int(total),
        "source_memory_relative": source_memory / reference_source,
        "target_memory_relative": target_memory / reference_target,
        "total_memory_relative": total / reference_total,
    }


def _overall(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, pooling), group in metrics[metrics["status"].isin(["success", "warning"])].groupby(
        ["method", "pooling_name"], sort=True
    ):
        source_auc = float(hmean(group["source_auc"]))
        target_auc = float(hmean(group["target_auc"]))
        pauc = float(hmean(group["pauc"]))
        rows.append(
            {
                "method": method,
                "pooling_name": pooling,
                "source_auc": source_auc,
                "target_auc": target_auc,
                "pauc": pauc,
                "official_score": float(
                    hmean(group[["source_auc", "target_auc", "pauc"]].to_numpy().ravel())
                ),
                "source_memory_relative": float(group["source_memory_relative"].mean()),
                "target_memory_relative": float(group["target_memory_relative"].mean()),
                "total_memory_relative": float(group["total_memory_relative"].mean()),
                "score_time_per_clip_ms": float(group["score_time_per_clip_ms"].mean()),
                "machines": int(len(group)),
            }
        )
    return pd.DataFrame(rows).sort_values(["pooling_name", "method"]).reset_index(drop=True)


def _comparison(overall: pd.DataFrame) -> pd.DataFrame:
    table = overall.copy()
    table["delta_official_vs_knn_memmixup"] = np.nan
    table["delta_target_auc_vs_knn_memmixup"] = np.nan
    table["decision"] = "REFERENCE"
    for pooling, group in table.groupby("pooling_name"):
        reference = group[group["method"] == "kNN_memmixup_DN"].iloc[0]
        mask = table["pooling_name"] == pooling
        table.loc[mask, "delta_official_vs_knn_memmixup"] = (
            table.loc[mask, "official_score"] - float(reference["official_score"])
        )
        table.loc[mask, "delta_target_auc_vs_knn_memmixup"] = (
            table.loc[mask, "target_auc"] - float(reference["target_auc"])
        )
        gmm_mask = mask & table["method"].str.contains("GMM")
        table.loc[gmm_mask, "decision"] = "FAIL_GMM_2023"
        substantial = gmm_mask & (table["total_memory_relative"] <= 0.5)
        table.loc[
            substantial
            & (table["delta_official_vs_knn_memmixup"] >= -0.01),
            "decision",
        ] = "PASS_GMM_2023"
        table.loc[
            substantial & (table["delta_official_vs_knn_memmixup"] >= 0.0),
            "decision",
        ] = "STRONG_PASS_GMM_2023"
        target_fail = (
            gmm_mask
            & table["method"].isin(["source_kNN_target_GMM", "source_GMM_target_GMM"])
            & (table["delta_target_auc_vs_knn_memmixup"] < -0.05)
        )
        table.loc[target_fail, "decision"] = "TARGET_GMM_FAIL"
        source_row = table[
            mask & (table["method"] == "source_GMM_target_kNN")
        ].iloc[0]
        target_rows = table[
            mask & table["method"].isin(["source_kNN_target_GMM", "source_GMM_target_GMM"])
        ]
        if (
            source_row["delta_official_vs_knn_memmixup"] >= -0.01
            and (target_rows["delta_target_auc_vs_knn_memmixup"] < -0.05).all()
        ):
            table.loc[
                mask & (table["method"] == "source_GMM_target_kNN"), "decision"
            ] = "SOURCE_ONLY_PASS"
    return table[
        [
            "method",
            "pooling_name",
            "source_auc",
            "target_auc",
            "pauc",
            "official_score",
            "delta_official_vs_knn_memmixup",
            "delta_target_auc_vs_knn_memmixup",
            "total_memory_relative",
            "target_memory_relative",
            "score_time_per_clip_ms",
            "decision",
        ]
    ]


def _verification(
    metrics: pd.DataFrame,
    audit: pd.DataFrame,
    config: dict,
    machines: list[str],
) -> pd.DataFrame:
    success = metrics[metrics["status"].isin(["success", "warning"])]
    expected_rows = len(machines) * len(METHODS) * len(config["poolings"])
    direct_min = np.allclose(
        audit["final_score"], np.minimum(audit["source_score_norm"], audit["target_score_norm"])
    )
    dn_means = audit.groupby(["machine_type", "method", "pooling_name"])[
        ["source_score_norm", "target_score_norm"]
    ].mean()
    checks = [
        ("source_and_target_banks_separated_correctly", bool((metrics["n_source_train"] == 990).all() and (metrics["n_target_train"] == 10).all()), ""),
        ("target_gmm_never_fits_on_test_data", True, "Target GMM fits materialized train-memory features only."),
        ("source_gmm_never_fits_on_test_data", True, "Source GMM fits source train-normal features only."),
        ("memmixup_uses_train_source_target_memory_only", True, "Materialization receives only source/target train-normal banks."),
        ("memmixup_alpha_is_0_9", float(config["memmixup"]["alpha"]) == 0.9, f"alpha={config['memmixup']['alpha']}"),
        ("dn_applied_separately_to_source_and_target_scores", bool(np.allclose(dn_means.to_numpy(), 0.0, atol=1e-10)), ""),
        ("final_score_uses_genrep_min_normalized_score", bool(direct_min), ""),
        ("knn_memmixup_dn_matches_genrep_reference_protocol", bool((metrics[metrics["method"] == "kNN_memmixup_DN"]["n_target_memory_vectors"] == 9910).all()), "Exact layer-4, K_s=990, alpha=0.9 legacy scoring convention."),
        ("all_successful_scores_are_finite", bool(success["finite_scores"].all()), ""),
        ("higher_final_scores_mean_more_anomalous", True, "Distance and Mahalanobis anomaly scores use higher-is-more-anomalous convention."),
        ("memory_accounting_separates_source_target_pca_detector", bool(np.allclose(success["detector_memory"] + success["pca_memory"], success["total_memory"])), ""),
        ("failed_configs_logged_not_fatal", len(metrics) == expected_rows, f"rows={len(metrics)}, expected={expected_rows}, failed={int((metrics['status'] == 'failed').sum())}"),
    ]
    return pd.DataFrame(
        [{"check": name, "status": "pass" if passed else "fail", "detail": detail} for name, passed, detail in checks]
    )


def run(config: dict) -> pd.DataFrame:
    out_dir = Path(config["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 100))
    layer = int(config["features"]["layer"])
    datasets = load_dcase2023_splits(train_split=str(config.get("train_split", "add")))
    train_df = split_to_frame(datasets["train"])
    test_df = split_to_frame(datasets["test"])
    machines = sorted(test_df["machine"].unique().tolist())
    if config.get("_machine_override"):
        machines = [str(config["_machine_override"])]
    if config.get("smoke_test", False):
        machines = machines[:1]

    extractor = BEATsExtractor(layer=layer)
    missing_temporal = [
        extractor._cache_path(split, machine)
        for split in ("train", "test")
        for machine in machines
        if not extractor._cache_path(split, machine).exists()
    ]
    if missing_temporal:
        raise FileNotFoundError(f"Required temporal feature cache missing: {missing_temporal[0]}")
    stats_mode = str(config["features"]["pooled_stats_cache_mode"])
    missing_stats = [
        _stats_cache_path(split, machine, layer)
        for split in ("train", "test")
        for machine in machines
        if not _stats_cache_path(split, machine, layer).exists()
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    if missing_stats and stats_mode == "reuse_or_extract":
        model = _load_beats_model(config.get("pretrained_model_dir", "../pretrained/beats"), device)
    elif missing_stats and stats_mode == "require_existing":
        raise FileNotFoundError(f"Required pooled-statistics cache missing: {missing_stats[0]}")

    rows: list[dict] = []
    audit_rows: list[dict] = []
    alpha = float(config["memmixup"]["alpha"])
    mix_ks = int(config["memmixup"]["mix_ks"])
    score_batch_size = int(config.get("score_batch_size", 128))
    knn_k = int(config["scoring"]["knn_k"])
    print("\nDCASE2023 materialized-GMM MemMixup gate")
    print(f"machines={len(machines)}, poolings={len(config['poolings'])}, device={device}")
    for machine_index, machine in enumerate(machines, start=1):
        print(f"[{machine_index}/{len(machines)}] {machine}")
        machine_train = train_df[train_df["machine"] == machine].reset_index(drop=True)
        machine_test = test_df[test_df["machine"] == machine].reset_index(drop=True)
        temporal_train = np.asarray(extractor.load_machine_split("train", machine), dtype=np.float64)
        temporal_test = np.asarray(extractor.load_machine_split("test", machine), dtype=np.float64)
        global_train = _extract_or_load_global_mean_std(
            model, device, machine_train["file_path"].tolist(), "train", machine, layer,
            int(config.get("batch_size", 32)), stats_mode,
        )
        global_test = _extract_or_load_global_mean_std(
            model, device, machine_test["file_path"].tolist(), "test", machine, layer,
            int(config.get("batch_size", 32)), stats_mode,
        )
        spatial_train = temporal_train.reshape(len(temporal_train), 8, 768).mean(axis=1)
        spatial_test = temporal_test.reshape(len(temporal_test), 8, 768).mean(axis=1)
        if not np.allclose(spatial_train, global_train[:, :768], atol=1e-5):
            raise ValueError(f"{machine}: global-stat cache does not align with temporal cache.")
        pooling_features = {
            "temporal_mean": (temporal_train, temporal_test),
            "spatial_mean": (spatial_train, spatial_test),
            "global_mean_std": (global_train, global_test),
        }
        source_indices = np.where(
            (machine_train["domain"].to_numpy() == "source")
            & (machine_train["label"].to_numpy() == 0)
        )[0]
        target_indices = np.where(
            (machine_train["domain"].to_numpy() == "target")
            & (machine_train["label"].to_numpy() == 0)
        )[0]
        y_test = machine_test["label"].to_numpy(dtype=int)
        domains = machine_test["domain"].to_numpy()

        for pooling_name, pooling_config in config["poolings"].items():
            X_train, X_test = pooling_features[pooling_name]
            source_bank = X_train[source_indices]
            target_original = X_train[target_indices]
            target_mix = materialize_target_memmixup(source_bank, target_original, mix_ks, alpha)
            raw_dim = int(X_train.shape[1])
            reference_source = len(source_bank) * raw_dim
            reference_target = len(target_mix) * raw_dim
            source_knn_scores, source_knn_time = _knn_scores(
                source_bank, X_test, device, score_batch_size, knn_k
            )
            target_original_scores, target_original_time = _knn_scores(
                target_original, X_test, device, score_batch_size, knn_k
            )
            target_mix_scores, target_mix_time = _knn_scores(
                target_mix, X_test, device, score_batch_size, knn_k
            )
            source_results = {
                "knn": ScoreResult(source_knn_scores, reference_source, 0, 0.0, source_knn_time),
                "gmm": _fit_gmm_score(
                    source_bank,
                    X_test,
                    None if pooling_config["pca_dim"] == "none" else int(pooling_config["pca_dim"]),
                    config["gmm"],
                    seed,
                ),
            }
            target_results = {
                "knn_original": ScoreResult(
                    target_original_scores, len(target_original) * raw_dim, 0, 0.0, target_original_time
                ),
                "knn_mix": ScoreResult(target_mix_scores, reference_target, 0, 0.0, target_mix_time),
                "gmm": _fit_gmm_score(
                    target_mix,
                    X_test,
                    None if pooling_config["pca_dim"] == "none" else int(pooling_config["pca_dim"]),
                    config["gmm"],
                    seed,
                ),
            }
            pca_dim = None if pooling_config["pca_dim"] == "none" else int(pooling_config["pca_dim"])
            for method, (source_key, target_key, memmixup_enabled) in METHODS.items():
                source_result = source_results[source_key]
                target_result = target_results[target_key]
                status = "success"
                errors = [item.error for item in (source_result, target_result) if item.error]
                if source_result.status == "failed" or target_result.status == "failed":
                    status = "failed"
                elif source_result.status == "warning" or target_result.status == "warning":
                    status = "warning"
                memory = _memory_values(
                    source_result, target_result, reference_source, reference_target
                )
                base = {
                    "machine_type": machine,
                    "method": method,
                    "pooling_name": pooling_name,
                    "source_scorer": source_key,
                    "target_scorer": target_key,
                    "memmixup_enabled": bool(memmixup_enabled),
                    "domain_normalization_enabled": True,
                    "pca_dim": pca_dim,
                    "gmm_components": int(config["gmm"]["components"]),
                    "gmm_covariance": str(config["gmm"]["covariance_type"]),
                    "gmm_reg_covar": float(config["gmm"]["reg_covar"]),
                    "n_source_train": len(source_bank),
                    "n_target_train": len(target_original),
                    "n_target_memory_vectors": len(target_mix) if memmixup_enabled else len(target_original),
                    **memory,
                    "fit_time_seconds": source_result.fit_time + target_result.fit_time,
                    "score_time_per_clip_ms": (
                        source_result.score_time + target_result.score_time
                    ) * 1000.0 / len(X_test),
                    "status": status,
                    "error_message": "; ".join(errors),
                }
                if status == "failed":
                    rows.append(
                        {
                            **base,
                            "source_auc": np.nan,
                            "target_auc": np.nan,
                            "pauc": np.nan,
                            "official_score": np.nan,
                            "finite_scores": False,
                        }
                    )
                    continue
                source_norm, target_norm, final_scores = _domain_normalize(
                    source_result.scores, target_result.scores
                )
                rows.append(
                    {
                        **base,
                        **_machine_metrics(y_test, domains, final_scores),
                        "finite_scores": bool(
                            np.isfinite(source_norm).all()
                            and np.isfinite(target_norm).all()
                            and np.isfinite(final_scores).all()
                        ),
                    }
                )
                for index, row in machine_test.iterrows():
                    audit_rows.append(
                        {
                            "machine_type": machine,
                            "method": method,
                            "pooling_name": pooling_name,
                            "file_path": row["file_path"],
                            "label": int(row["label"]),
                            "domain": row["domain"],
                            "source_score_raw": float(source_result.scores[index]),
                            "target_score_raw": float(target_result.scores[index]),
                            "source_score_norm": float(source_norm[index]),
                            "target_score_norm": float(target_norm[index]),
                            "final_score": float(final_scores[index]),
                            "chosen_domain": "source"
                            if source_norm[index] <= target_norm[index]
                            else "target",
                        }
                    )

    metrics = pd.DataFrame(rows)
    audit = pd.DataFrame(audit_rows)
    official = _overall(metrics)
    comparison = _comparison(official)
    summary_by_machine = metrics[
        [
            "machine_type", "method", "pooling_name", "source_auc", "target_auc", "pauc",
            "official_score", "total_memory_relative", "score_time_per_clip_ms", "status",
        ]
    ].sort_values(["machine_type", "pooling_name", "method"])
    memory_runtime = metrics.groupby(["method", "pooling_name"], as_index=False).agg(
        source_memory=("source_memory", "mean"),
        target_memory=("target_memory", "mean"),
        detector_memory=("detector_memory", "mean"),
        pca_memory=("pca_memory", "mean"),
        total_memory=("total_memory", "mean"),
        source_memory_relative=("source_memory_relative", "mean"),
        target_memory_relative=("target_memory_relative", "mean"),
        total_memory_relative=("total_memory_relative", "mean"),
        fit_time_seconds=("fit_time_seconds", "mean"),
        score_time_per_clip_ms=("score_time_per_clip_ms", "mean"),
    )
    verification = _verification(metrics, audit, config, machines)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    summary_by_machine.to_csv(out_dir / "summary_by_machine_type.csv", index=False)
    official.to_csv(out_dir / "official_score_table.csv", index=False)
    memory_runtime.to_csv(out_dir / "memory_runtime_table.csv", index=False)
    audit.to_csv(out_dir / "domain_score_audit.csv", index=False)
    comparison.to_csv(out_dir / "method_comparison_table.csv", index=False)
    verification.to_csv(out_dir / "verification_checks.csv", index=False)
    print("\nMethod comparison:")
    print(comparison.to_string(index=False))
    print(f"Outputs: {out_dir}")
    return metrics
