# Grinder Scoring Logic Scout

## Scope

This scout covers scoring code in `run_genrep_dcase2023.py` relevant to a refined-memory grinder layer-5 sweep.

## kNN Scoring

- `calc_dist_matrix(x, y)` computes Euclidean distances with torch matrix operations.
- `compute_knn_scores(train_all_lasts, test_all_lasts, mode, aggregation)` is the main original GenRep scorer.
  - For clip-level scoring, it flattens features and computes distances to the memory bank.
  - It splits memory into source and target banks with `source_dist = dist_matrix[:, :990]` and `target_dist = dist_matrix[:, 990:]`.
  - It uses `torch.topk(..., k=top_k, largest=False)` and averages the top-k distances.
- `genrep_domain_normalized_scores(...)` and `genrep_domain_normalized_details(...)` were added for explicit source/target-bank experiments.
  - They implement the same source/target kNN distance computation without relying on the fixed `:990` split.
  - `genrep_domain_normalized_details(...)` also exposes raw source/target distances, normalized scores, chosen domain, and nearest-neighbor metadata.

## top_k Configurability

- `--top_k` is already a CLI flag.
- The parsed value is stored globally as `top_k = args.top_k`.
- Existing kNN helpers use the global `top_k`.
- For a scoring sweep, the explicit-bank helper should accept a local `knn_k` so multiple k values can be tested in one run without changing global CLI state.

## Domain Normalization

The original GenRep path computes separate source and target kNN scores, then standardizes each score stream over the scored test/evaluation set:

- `standardized_source_scores = (value_source - mean(value_source)) / std(value_source)`
- `standardized_target_scores = (value_target - mean(value_target)) / std(value_target)`
- final score is `np.minimum(standardized_source_scores, standardized_target_scores)`

Higher final score means more anomalous because it is a distance-like score.

This behavior is reused by the explicit-bank helpers and should be preserved for refined-memory kNN variants.

## MemMixup

There are two MemMixup implementations:

- Original script path under `if n_mix_support is not None`:
  - Takes target training features.
  - Finds nearest source features.
  - Creates `mixed = alpha * target + (1 - alpha) * source_neighbor`.
  - Appends mixed features to the train memory.
- Hard-normal tradeoff branch:
  - Uses only small `mix_Ks`.
  - Applies mixup only to target-bank normals, including official target normals and oracle hard target normals.
  - Uses `mixed = 0.9 * target + 0.1 * source_neighbor`.
  - Keeps original target features and appends mixed features to the target bank.

The refined scoring sweep should reuse the small target-only MemMixup behavior, not the large original `n_mix_support` path.

## PCA-Mahalanobis Availability

Reusable helpers already exist:

- `fit_mahalanobis_pca(X_fit, pca_dim)`
  - `StandardScaler()`
  - `PCA(n_components=pca_dim, random_state=0)`
  - diagonal Gaussian mean/variance in PCA space
- `mahalanobis_pca_scores(X, scaler, pca, mu, var)`
  - returns `sum(((z - mu) ** 2) / var)`

Higher Mahalanobis score is more anomalous.

Constraint to watch: sklearn PCA requires `pca_dim <= min(n_samples, n_features)`. Refined memory has fewer than 256 vectors for some mix settings, so invalid PCA dimensions must be skipped or reported rather than silently changed.

## Score Direction

All existing ranking metrics assume higher score is more anomalous:

- kNN scores are distances.
- domain-normalized kNN scores are standardized distances.
- PCA-Mahalanobis scores are squared normalized distances.
- `eval_score(...)` directly passes scores to ROC/AUC metrics.
- Existing code warns if AUC is below 0.5 but does not flip scores.

## Caching and Logging Side Effects

- Train features are cached under `train_features_<model>/temp_<dataset>_<train_split>/train_<pooling>_<machine>.pkl`.
- Test features are cached under `train_features_<model>/temp_<dataset>_<eval_split>/<eval_split>_<pooling>_<machine>.pkl`.
- Experiment branches write CSVs under `results/`.
- The script also creates timestamped log dirs under `out/...` unless a branch disables it.
- Official submission writes are behind `--save_official`; the refined sweep should not use this path.
- Dataset/audio folders are not modified by the scoring helpers.

## Threshold Calibration

The refined-memory setup uses oracle hard normals selected from test labels and excludes them from evaluation. There is no separate clean calibration-normal split in this mode. Threshold metrics should therefore be skipped unless a non-test calibration split is explicitly introduced later.
