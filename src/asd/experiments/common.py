from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
import yaml

from asd.data.dcase2023 import load_dcase2023_splits
from asd.data.file_index import split_to_frame
from asd.features.beats import BEATsExtractor
from asd.features.yamnet import YAMNetExtractor
from asd.features.efficientat import EfficientATExtractor
from asd.memory.banks import MemoryBank
from asd.memory.sampling import sample_source_count
from asd.metrics.ranking import ranking_metrics
from asd.scoring.knn import DomainNormalizedKNNScorer


def make_extractor(cfg: dict):
    b = cfg["backend"]
    if b == "beats":
        return BEATsExtractor(layer=int(cfg.get("layer", 4)))
    if b == "yamnet":
        return YAMNetExtractor(pooling=str(cfg.get("pooling", "mean_frame")))
    if b == "efficientat":
        return EfficientATExtractor(model_name=str(cfg.get("model_name", "mn40_as")), tap_id=str(cfg.get("tap_id", "final_default")))
    raise ValueError(f"Unknown backend: {b}")


def evaluate_machine(dataset: dict, machine: str, extractor, cfg: dict) -> tuple[dict, pd.DataFrame]:
    train_df = split_to_frame(dataset["train"])
    test_df = split_to_frame(dataset["test"])
    train_df = train_df[train_df["machine"] == machine].reset_index(drop=True)
    test_df = test_df[test_df["machine"] == machine].reset_index(drop=True)
    X_train = extractor.load_machine_split("train", machine)
    X_test = extractor.load_machine_split("test", machine)

    source_idx = np.where((train_df["domain"] == "source") & (train_df["label"] == 0))[0]
    target_idx = np.where((train_df["domain"] == "target") & (train_df["label"] == 0))[0]
    test_normal_idx = np.where(test_df["label"].to_numpy() == 0)[0]
    test_is_source = test_df["domain"].to_numpy() == "source"
    source_n = cfg["memory"].get("source_count", "all")
    Xs, picked = sample_source_count(X_train[source_idx], source_n, seed=int(cfg.get("seed", 0)))
    source_files = train_df.iloc[source_idx[picked]]["file_path"].tolist()
    Xt = X_train[target_idx]
    target_files = train_df.iloc[target_idx]["file_path"].tolist()
    mem = MemoryBank(source_X=Xs, target_X=Xt, source_files=source_files, target_files=target_files, metadata=pd.DataFrame())

    def legacy_domain_scores(source_bank: np.ndarray, target_bank: np.ndarray, X: np.ndarray, knn_k: int) -> np.ndarray:
        scorer = DomainNormalizedKNNScorer(knn_k=knn_k)
        scorer.source = source_bank
        scorer.target = target_bank
        s = scorer._knn(source_bank, X)
        t = scorer._knn(target_bank, X)
        s = (s - np.mean(s)) / (np.std(s) + 1e-12)
        t = (t - np.mean(t)) / (np.std(t) + 1e-12)
        return np.minimum(s, t)

    hard_k = int(cfg["memory"].get("hard_k", 0))
    hard_rows = []
    selected_hard_global_idx = np.array([], dtype=int)
    hard_k_used = 0
    if hard_k > 0:
        knn_k = int(cfg["scoring"].get("knn_k", 1))
        baseline_scores = legacy_domain_scores(mem.source_X, mem.target_X, X_test, knn_k=knn_k)
        hard_order = test_normal_idx[np.argsort(-baseline_scores[test_normal_idx])]
        k = min(hard_k, len(hard_order))
        hard_k_used = int(k)
        selected_hard_global_idx = hard_order[:k]
        hard_source_idx = selected_hard_global_idx[test_is_source[selected_hard_global_idx]]
        hard_target_idx = selected_hard_global_idx[~test_is_source[selected_hard_global_idx]]
        if len(hard_source_idx) > 0:
            mem.source_X = np.concatenate([mem.source_X, X_test[hard_source_idx]], axis=0)
        if len(hard_target_idx) > 0:
            mem.target_X = np.concatenate([mem.target_X, X_test[hard_target_idx]], axis=0)
        for r, j in enumerate(selected_hard_global_idx.tolist(), start=1):
            hard_rows.append(
                {
                    "machine": machine,
                    "rank": r,
                    "file_path": test_df.iloc[j]["file_path"],
                    "domain": test_df.iloc[j]["domain"],
                    "selected_for_hard_memory": True,
                }
            )
    mix_ks = int(cfg["memory"].get("mix_ks", 0))
    if mix_ks > 0:
        # Legacy behavior: append target-bank mixes built from nearest source neighbors.
        source_bank_current = mem.source_X
        target_original_current = mem.target_X
        k_mix = min(mix_ks, source_bank_current.shape[0])
        if k_mix <= 0:
            k_mix = 0
        # Build nearest source index with explicit pairwise distance.
        D = np.sqrt(np.maximum(
            np.sum(target_original_current**2, axis=1, keepdims=True)
            + np.sum(source_bank_current**2, axis=1)[None, :]
            - 2 * target_original_current @ source_bank_current.T,
            0.0,
        ))
        nn = np.argsort(D, axis=1)[:, :k_mix]
        mixed_batches = []
        for tid, src_ids in enumerate(nn):
            nearest_sources = source_bank_current[src_ids]
            mixed_batches.append(0.9 * target_original_current[tid] + 0.1 * nearest_sources)
        mixed = np.concatenate(mixed_batches, axis=0) if mixed_batches else np.empty((0, target_original_current.shape[1]))
        mem.target_X = np.concatenate([target_original_current, mixed], axis=0)

    knn_k = int(cfg["scoring"].get("knn_k", 1))
    eval_mask = np.ones(len(test_df), dtype=bool)
    if len(selected_hard_global_idx) > 0:
        eval_mask[selected_hard_global_idx] = False
    scores = legacy_domain_scores(mem.source_X, mem.target_X, X_test[eval_mask], knn_k=knn_k)
    m = ranking_metrics(test_df["label"].to_numpy()[eval_mask], scores)
    row = {
        "machine": machine,
        "variant": cfg["experiment"],
        "backend": cfg["features"]["backend"],
        "layer_or_tap": str(cfg["features"].get("layer", cfg["features"].get("tap_id", cfg["features"].get("pooling", "default")))),
        "oracle_ablation": bool(hard_k > 0),
        "source_count_used": int(Xs.shape[0]),
        "hard_K_used": hard_k_used,
        "mix_Ks": mix_ks,
        "knn_k": knn_k,
        "embedding_dim": int(X_train.shape[1]),
        "num_memory_vectors": int(mem.count_vectors()),
        **m,
    }
    return row, pd.DataFrame(hard_rows)


def run_and_write(cfg: dict, out_dir: Path) -> pd.DataFrame:
    ds = load_dcase2023_splits(train_split=str(cfg.get("train_split", "add")))
    extractor = make_extractor(cfg["features"])
    machines = sorted(set(ds["test"]["machine_names"]))
    if cfg.get("_machine_override"):
        machines = [cfg["_machine_override"]]
    rows, hard_rows = [], []
    for machine in machines:
        row, hard_df = evaluate_machine(ds, machine, extractor, cfg)
        rows.append(row)
        if len(hard_df):
            hard_rows.append(hard_df)
    metrics = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    if hard_rows:
        pd.concat(hard_rows, ignore_index=True).to_csv(out_dir / "selected_hard_normals.csv", index=False)
    pd.DataFrame({"backend": [cfg["features"]["backend"]], "embedding_dim": [int(metrics["embedding_dim"].iloc[0])] }).to_csv(out_dir / "feature_summary.csv", index=False)
    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with (out_dir / "run_summary.md").open("w", encoding="utf-8") as f:
        f.write(f"# {cfg['experiment']}\n\n")
        f.write("```\n")
        f.write(metrics.to_string(index=False))
        f.write("\n```\n")
    return metrics
