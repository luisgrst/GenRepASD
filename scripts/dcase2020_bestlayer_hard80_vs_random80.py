from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.asd.experiments.dcase2020_toycar import (
    _WaveDataset,
    _deterministic_split,
    _knn1_scores,
    _load_beats_model,
    _safe_ranking_metrics,
    _select_hard_normals,
    _threshold_rows,
)
from src.datasets.prepare_dcase2020 import get_dcase2020


RESULTS_DIR = PROJECT_ROOT / "results"
FEATURE_CACHE_DIR = PROJECT_ROOT / "artifacts" / "features"
TRAIN_CACHE_DIR = FEATURE_CACHE_DIR / "train_features_beats_ft1" / "temp_dcase2020_train"
TEST_CACHE_DIR = FEATURE_CACHE_DIR / "train_features_beats_ft1" / "temp_dcase2020_test"
BEST_LAYER_PATH = RESULTS_DIR / "dcase2020_standard_genrep_evaltest_layer3_6_best.csv"
ALL12_BEST_LAYER_PATH = RESULTS_DIR / "dcase2020_standard_genrep_best_each_machine.csv"
FULL_FILE_INDEX_PATH = RESULTS_DIR / "dcase2020_all_machines_file_index.csv"
BEST_TEST_CACHE_DIR = FEATURE_CACHE_DIR / "test_features_dcase2020_beats_ft1_bestlayer_temporal"


def _load_best_layers(path: Path) -> dict[str, int]:
    best = pd.read_csv(path)
    if "variant" in best.columns:
        best = best[best["variant"] == "standard_genrep_norm"].copy()
    return {str(row.machine): int(row.layer) for row in best.itertuples(index=False)}


def _load_train_layer_cache(machine: str, layer: int) -> np.ndarray:
    train_path = TRAIN_CACHE_DIR / f"train_temporal_{machine}.pkl"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing cached BEATs train features for {machine}: {train_path}")
    with train_path.open("rb") as f:
        train_layers = pickle.load(f)
    layer_idx = layer - 1
    return train_layers[layer_idx].cpu().numpy()


def _extract_or_load_test_layer(
    test_df: pd.DataFrame,
    machine_type: str,
    machine_id: str,
    layer: int,
    model,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    BEST_TEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = BEST_TEST_CACHE_DIR / f"{machine_type}_{machine_id}_layer{layer}.pkl"
    files = test_df["file_path"].tolist()
    if cache_path.exists():
        with cache_path.open("rb") as f:
            payload = pickle.load(f)
        if payload.get("file_path") == files:
            return np.asarray(payload["embeddings"], dtype=np.float32)
    if model is None:
        raise ValueError(f"Cache miss for {cache_path}, but no BEATs model was loaded.")

    ds = _WaveDataset(files)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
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
    with cache_path.open("wb") as f:
        pickle.dump(
            {
                "file_path": files,
                "embeddings": embeddings,
                "metadata": test_df.to_dict("records"),
                "backend": "beats_ft1",
                "layer": layer,
                "pooling": "temporal",
            },
            f,
        )
    return embeddings


def _threshold_metric_rows(base: dict, calibration_scores: np.ndarray, y_test: np.ndarray, test_scores: np.ndarray) -> list[dict]:
    row = {
        "dataset": "dcase2020",
        "machine_type": base["machine_type"],
        "machine_id": base["machine_id"],
        "variant": base["variant"],
    }
    return _threshold_rows(row, calibration_scores, y_test, test_scores)


def _metric_row(
    machine_type: str,
    machine_id: str,
    layer: int,
    variant: str,
    train_total: int,
    seed_n: int,
    refinement_n: int,
    calibration_n: int,
    added_n: int,
    memory_n: int,
    y_test: np.ndarray,
    scores: np.ndarray,
) -> dict:
    row = {
        "dataset": "dcase2020",
        "machine_type": machine_type,
        "machine_id": machine_id,
        "layer": layer,
        "variant": variant,
        "oracle_ablation": False,
        "seed_count": 100,
        "add_K": 80,
        "num_train_normals_total": train_total,
        "num_seed_normals": seed_n,
        "num_refinement_normals": refinement_n,
        "num_calibration_normals": calibration_n,
        "num_added_normals": added_n,
        "num_memory_vectors": memory_n,
        "embedding_dim": 6144,
    }
    row.update(_safe_ranking_metrics(y_test, scores))
    return row


def _summaries(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric_cols = [
        "AUC",
        "pAUC",
        "Recall@0.1%FPR",
        "Recall@0.5%FPR",
        "Recall@1%FPR",
        "Recall@5%FPR",
        "Recall@10%FPR",
        "FPR@80%Recall",
        "FPR@90%Recall",
        "FPR@95%Recall",
        "score_gap",
        "standardized_gap",
        "num_memory_vectors",
        "num_added_normals",
    ]
    by_machine = (
        metrics.groupby(["machine_type", "variant"], as_index=False)[numeric_cols]
        .mean(numeric_only=True)
        .sort_values(["machine_type", "variant"])
    )
    overall = (
        metrics.groupby("variant", as_index=False)[numeric_cols]
        .mean(numeric_only=True)
        .sort_values("variant")
    )
    return by_machine, overall


def run(
    seed: int = 0,
    pretrained_model_dir: str = "../pretrained/beats",
    batch_size: int = 32,
    layer_source: str = "layer3_6",
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if layer_source == "all12":
        best_layers = _load_best_layers(ALL12_BEST_LAYER_PATH)
        output_stem = "dcase2020_all12best_seed100_hard80_vs_random80"
    elif layer_source == "layer3_6":
        best_layers = _load_best_layers(BEST_LAYER_PATH)
        output_stem = "dcase2020_bestlayer_seed100_hard80_vs_random80"
    else:
        raise ValueError(f"Unsupported layer_source: {layer_source}")
    full_index = pd.read_csv(FULL_FILE_INDEX_PATH)
    datasets = get_dcase2020("train")
    train = datasets["train"]

    train_machine = np.asarray(train["machine_names"])
    train_attr = np.asarray(train["file_attrs"])
    train_label = np.asarray(train["label_list"])
    train_files = np.asarray(train["file_list"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_beats_model(pretrained_model_dir, device)
    print(f"device={device}")
    print(f"best_layers={best_layers}")

    metrics_rows: list[dict] = []
    threshold_rows: list[dict] = []
    selection_rows: list[pd.DataFrame] = []

    for machine_type in sorted(best_layers):
        layer = best_layers[machine_type]
        X_train_all = _load_train_layer_cache(machine_type, layer)
        train_machine_idx = np.where(train_machine == machine_type)[0]
        if X_train_all.shape[0] != len(train_machine_idx):
            raise ValueError(
                f"Cache/order mismatch for {machine_type}: "
                f"train cache {X_train_all.shape[0]} vs metadata {len(train_machine_idx)}"
            )

        local_train_attr = train_attr[train_machine_idx]
        local_train_label = train_label[train_machine_idx]
        local_train_files = train_files[train_machine_idx]

        machine_index = full_index[full_index["machine_type"] == machine_type].copy()
        candidate_ids = sorted(machine_index[machine_index["split"] == "train"]["machine_id"].dropna().unique().tolist())
        for machine_id in candidate_ids:
            standard_attr = f"{machine_type}_{str(machine_id).split('_')[-1]}"
            train_local = np.where((local_train_attr == standard_attr) & (local_train_label == 0))[0]
            test_df = machine_index[
                (machine_index["machine_id"] == machine_id)
                & (machine_index["split"] == "test")
                & (machine_index["label"].isin(["normal", "anomaly"]))
            ].reset_index(drop=True)
            if len(train_local) == 0 or len(test_df) == 0:
                continue
            y_test = (test_df["label"].to_numpy() == "anomaly").astype(int)
            if len(np.unique(y_test)) < 2:
                continue

            X_train = X_train_all[train_local]
            X_test = _extract_or_load_test_layer(
                test_df,
                machine_type,
                str(machine_id),
                layer,
                model,
                device,
                batch_size,
            )
            seed_idx, refinement_idx, calibration_idx = _deterministic_split(len(X_train), 100, seed)
            seed_memory = X_train[seed_idx]
            refinement_X = X_train[refinement_idx]
            calibration_X = X_train[calibration_idx]
            if len(refinement_X) == 0:
                continue

            calibration_scores = _knn1_scores(seed_memory, calibration_X, device)
            seed_scores = _knn1_scores(seed_memory, X_test, device)
            seed_row = _metric_row(
                machine_type,
                str(machine_id),
                layer,
                "seed100_knn",
                len(X_train),
                len(seed_memory),
                len(refinement_X),
                len(calibration_X),
                0,
                len(seed_memory),
                y_test,
                seed_scores,
            )
            metrics_rows.append(seed_row)
            threshold_rows.extend(_threshold_metric_rows(seed_row, calibration_scores, y_test, seed_scores))

            refinement_scores = _knn1_scores(seed_memory, refinement_X, device)
            ref_df = pd.DataFrame(
                {
                    "file_path": local_train_files[train_local][refinement_idx],
                    "dataset": "dcase2020",
                    "machine_type": machine_type,
                    "machine_id": machine_id,
                    "split": "train",
                    "label": "normal",
                    "domain": "single",
                }
            )

            selected_hard, selected_df, band = _select_hard_normals(
                seed_memory,
                refinement_X,
                ref_df,
                refinement_scores,
                80,
            )
            hard_X = refinement_X[selected_hard] if len(selected_hard) else np.empty((0, X_train.shape[1]), dtype=np.float32)
            hard_memory = np.concatenate([seed_memory, hard_X], axis=0)
            hard_scores = _knn1_scores(hard_memory, X_test, device)
            hard_row = _metric_row(
                machine_type,
                str(machine_id),
                layer,
                "seed100_hard80",
                len(X_train),
                len(seed_memory),
                len(refinement_X),
                len(calibration_X),
                len(hard_X),
                len(hard_memory),
                y_test,
                hard_scores,
            )
            metrics_rows.append(hard_row)
            threshold_rows.extend(_threshold_metric_rows(hard_row, calibration_scores, y_test, hard_scores))
            if len(selected_df):
                selected_df = selected_df.copy()
                selected_df["variant"] = "seed100_hard80"
                selected_df["layer"] = layer
                selected_df["selection_band"] = band
                selection_rows.append(selected_df)

            rng = np.random.default_rng(seed)
            random_count = min(80, len(refinement_idx))
            random_selected = rng.permutation(len(refinement_idx))[:random_count]
            random_X = refinement_X[random_selected]
            random_memory = np.concatenate([seed_memory, random_X], axis=0)
            random_scores = _knn1_scores(random_memory, X_test, device)
            random_row = _metric_row(
                machine_type,
                str(machine_id),
                layer,
                "seed100_random80",
                len(X_train),
                len(seed_memory),
                len(refinement_X),
                len(calibration_X),
                len(random_X),
                len(random_memory),
                y_test,
                random_scores,
            )
            metrics_rows.append(random_row)
            threshold_rows.extend(_threshold_metric_rows(random_row, calibration_scores, y_test, random_scores))
            selection_rows.append(
                pd.DataFrame(
                    {
                        "file_path": ref_df.iloc[random_selected]["file_path"].to_numpy(),
                        "dataset": "dcase2020",
                        "machine_type": machine_type,
                        "machine_id": machine_id,
                        "split": "train",
                        "label": "normal",
                        "domain": "single",
                        "variant": "seed100_random80",
                        "layer": layer,
                        "random_rank": np.arange(1, len(random_selected) + 1),
                    }
                )
            )
            print(
                f"{machine_type}/{machine_id} layer={layer}: "
                f"seed AUC={seed_row['AUC']:.4f}, "
                f"hard AUC={hard_row['AUC']:.4f}, random AUC={random_row['AUC']:.4f}"
            )

    metrics = pd.DataFrame(metrics_rows)
    thresholds = pd.DataFrame(threshold_rows)
    selected = pd.concat(selection_rows, ignore_index=True, sort=False) if selection_rows else pd.DataFrame()
    by_machine, overall = _summaries(metrics)

    metrics_path = RESULTS_DIR / f"{output_stem}.csv"
    thresholds_path = RESULTS_DIR / f"{output_stem}_thresholds.csv"
    selected_path = RESULTS_DIR / f"{output_stem}_selected_normals.csv"
    by_machine_path = RESULTS_DIR / f"{output_stem}_summary_by_machine.csv"
    overall_path = RESULTS_DIR / f"{output_stem}_summary.csv"

    metrics.to_csv(metrics_path, index=False)
    thresholds.to_csv(thresholds_path, index=False)
    selected.to_csv(selected_path, index=False)
    by_machine.to_csv(by_machine_path, index=False)
    overall.to_csv(overall_path, index=False)

    print("\nWrote:")
    for path in [metrics_path, thresholds_path, selected_path, by_machine_path, overall_path]:
        print(path)
    print("\nOverall:")
    print(overall[["variant", "AUC", "pAUC", "Recall@1%FPR", "Recall@5%FPR", "num_memory_vectors"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pretrained_model_dir", default="../pretrained/beats")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--layer_source", choices=["layer3_6", "all12"], default="layer3_6")
    args = parser.parse_args()
    run(
        seed=args.seed,
        pretrained_model_dir=args.pretrained_model_dir,
        batch_size=args.batch_size,
        layer_source=args.layer_source,
    )


if __name__ == "__main__":
    main()
