# Repository Continuity Notes

These notes are for AI/code agents working in this repository. Read this file before adding experiments or changing runner paths.

## DCASE2020 State

- DCASE2020 support is intentionally isolated from the DCASE2023 path. Do not add more substantial DCASE2020 logic to `run_genrep_dcase2023.py`; use thin compatibility wrappers only if needed.
- Preferred CLI is `scripts/run_experiment.py` with YAML configs in `configs/experiments/`.
- `scripts/run_experiment.py` must keep both the project root and `src` on `sys.path`; BEATs lives in the top-level `beats/` package.
- `src/asd/data/dcase2020.py` owns DCASE2020 file indexing/scouting. It builds rows with `file_path`, `dataset=dcase2020`, `machine_type`, `machine_id`, `split`, `label`, and single-domain metadata. It also handles local root fallback and eval metadata labels.
- `src/asd/experiments/dcase2020_toycar.py` is the existing DCASE2020 BEATs hard-normal module. Despite the name, it supports all DCASE2020 machines via `machine_types=None`.
- DCASE2020 differs from DCASE2023: one memory bank per `machine_type/machine_id`, official train normals only for memory/refinement/calibration, test labels only for final metrics, no source/target split, no target bank, no source/target normalization, and no MemMixup.
- Existing DCASE2020 hard-normal code uses BEATs ft1, temporal pooling, layer 4, one bank per machine ID, and no test clips in memory.
- For new DCASE2020 work, prefer clean modules under `src/asd/experiments/` and shared helpers under `src/asd/data`, `src/asd/features`, `src/asd/scoring`, and `src/asd/memory`.

## Useful DCASE2020 Results

- Standard GenRep 2020 all-12 best layers:
  - ToyCar: layer 5
  - ToyConveyor: layer 12
  - fan: layer 12
  - pump: layer 12
  - slider: layer 12
  - valve: layer 12
- Intermediate-only layer recheck output: `results/dcase2020_standard_genrep_evaltest_layer3_6_recheck.csv`.
- Hard-vs-random script: `scripts/dcase2020_bestlayer_hard80_vs_random80.py`.
- Hard-vs-random outputs:
  - `results/dcase2020_bestlayer_seed100_hard80_vs_random80*.csv`
  - `results/dcase2020_all12best_seed100_hard80_vs_random80*.csv` when run with `--layer_source all12`.

## DCASE2020 Full kNN Baseline

- Dedicated config: `configs/experiments/dcase2020_full_knn_genrep_baseline.yaml`.
- Dedicated module: `src/asd/experiments/dcase2020_single_domain.py`.
- This baseline uses all official train normals for each machine ID as the memory bank and scores labelled test clips by single-domain kNN distance.
- The baseline is intentionally separate from hard-normal variants so outputs contain only `full_train_knn` rows.

## DCASE2020 Memory Retention Curves

- Dedicated config: `configs/experiments/dcase2020_memory_retention.yaml`.
- Dedicated module: `src/asd/experiments/dcase2020_memory_retention.py`.
- This experiment compares normal-memory policies at fixed retention ratios per `machine_type/machine_id`: `full`, `random`, `easy`, `hard`, `medoid`, and `hybrid`.
- Difficulty is leave-one-out kNN distance within train-normal embeddings only; test clips and labels are never used for memory selection.
- Outputs include `metrics.csv`, `metrics.jsonl`, `summary_by_id.csv`, `summary_by_machine_type.csv`, `difficulty_extremes.csv`, `score_direction_sanity.csv`, `selection_audit.csv`, and dependency-free SVG plots under `plots/`.

## DCASE2020 Hardness Percentile Sweep

- Dedicated config: `configs/experiments/dcase2020_hardness_percentile.yaml`.
- Dedicated module: `src/asd/experiments/dcase2020_hardness_percentile.py`.
- This experiment reuses Experiment 2 scoring and difficulty, but replaces hard-only selection with per-machine-ID difficulty percentile bands: `band_00_10`, `band_10_30`, `band_30_70`, `band_70_90`, and `band_90_100`.
- Band assignment is per `machine_type/machine_id`, never global. Memory selection uses train-normal embeddings only.
- Outputs include `metrics.csv`, `summary_by_id.csv`, `summary_by_machine_type.csv`, `band_delta_vs_full.csv`, `band_70_90_minus_90_100.csv`, `band_inventory.csv`, `selection_audit.csv`, and SVG plots under `plots/`.

## DCASE2020 Supported-Hard vs Isolated-Hard

- Dedicated config: `configs/experiments/dcase2020_supported_hard.yaml`.
- Dedicated module: `src/asd/experiments/dcase2020_supported_hard.py`.
- This experiment tests whether hard normals help only when they are locally supported by other train-normal samples.
- Difficulty is leave-one-out kNN with `k_difficulty=5`; support distance is leave-one-out kNN with `k_support=20`. Both are computed per `machine_type/machine_id` from train-normal embeddings only.
- The hard pool is the top 20% by difficulty per machine ID. `supported_hard` uses hard-pool samples at or below the hard-pool median support distance; `isolated_hard` uses samples above that median.
- Outputs include `metrics.csv`, `summary_by_id.csv`, `summary_by_machine_type.csv`, `supported_vs_isolated_delta.csv`, `candidate_inventory.csv`, `selection_audit.csv`, `score_direction_sanity.csv`, and SVG plots under `plots/`.

## DCASE2020 ID-Specific vs Pooled Memory

- Dedicated config: `configs/experiments/dcase2020_pooled_memory.yaml`.
- Dedicated module: `src/asd/experiments/dcase2020_pooled_memory.py`.
- This experiment compares `id_specific`, `machine_type_pooled`, and `leave_one_id_out` memory banks for the same DCASE2020 test IDs.
- Policies are intentionally small: `full`, `medoid`, `hybrid`, and `hard` at 10%, 25%, and 100% retention. Retention is relative to the available train-normal pool for that bank setup.
- Selection is computed after the bank pool is defined. Pooled banks include only the same machine type; leave-one-ID-out banks exclude the test machine ID's train normals.
- Outputs include `metrics.csv`, `summary_by_id.csv`, `summary_by_machine_type.csv`, `mismatch_penalty.csv`, `selection_audit.csv`, `score_direction_sanity.csv`, and SVG plots under `plots/`.

## DCASE2020 Threshold Stability

- Dedicated config: `configs/experiments/dcase2020_threshold_stability.yaml`.
- Dedicated module: `src/asd/experiments/dcase2020_threshold_stability.py`.
- This experiment evaluates normal-only deployment thresholds for `id_specific`, `machine_type_pooled`, and `leave_one_id_out` banks.
- Policies are `full`, `medoid`, and `hybrid`; compressed policies use 25% retention. Thresholds are `q95`, `q99`, `q995`, and `mean_plus_3std`.
- Thresholds are computed from train-normal scores only. When a scored train sample is present in the selected memory, self-matches are excluded before threshold calibration.
- Outputs include `metrics.csv`, `summary_by_machine_type.csv`, `threshold_stability_summary.csv`, `worst_case_thresholds.csv`, `selection_audit.csv`, and SVG plots under `plots/`.

## DCASE2020 Scoring and Pooling Variants

- Dedicated config: `configs/experiments/dcase2020_scoring_pooling.yaml`.
- Dedicated module: `src/asd/experiments/dcase2020_scoring_pooling.py`.
- This compact experiment keeps only `id_specific` banks and compares `full_100`, `hybrid_25`, and `medoid_25`.
- Memory selection is intentionally reused from `dcase2020_pooled_memory._selection_plan`; do not fork selector logic for scoring-only variants.
- Whole-clip kNN scoring tests fixed `k` values shared by all machine IDs: `knn_k1`, `knn_k3`, `knn_k5`, and `knn_k10`.
- Optional ratio-normalized scorers are included as `knn_k1_ratio`, `knn_k3_ratio`, and `knn_k5_ratio`, using the leave-one-out kNN score of the nearest selected memory sample as the normalizer.
- q99 threshold metrics use train-normal scores only and exclude selected-memory self-matches before threshold calibration.
- Segment pooling is currently skipped because the DCASE2020 BEATs cache stores clip-level temporal embeddings, not per-segment embeddings.
- Outputs include `metrics.csv`, `summary_by_machine_type.csv`, `best_scoring_table.csv`, `efficient_vs_full_table.csv`, `selection_audit.csv`, `score_direction_sanity.csv`, `verification_checks.csv`, and SVG plots under `plots/`.

## DCASE2020 Fixed Scorer Confirmation

- Dedicated config: `configs/experiments/dcase2020_fixed_scorer_confirmation.yaml`.
- Dedicated module: `src/asd/experiments/dcase2020_fixed_scorer_confirmation.py`.
- This compact confirmation keeps only `id_specific` and `machine_type_pooled` banks.
- Policies are fixed to `full_100`, `medoid_25`, and `hybrid_25`; scoring is fixed to `knn_k1`, `ratio_knn_k3`, and `ratio_knn_k5`.
- q99 threshold metrics use train-normal pool scores only and exclude selected-memory self-matches.
- Outputs include `metrics.csv`, `summary_by_machine_type.csv`, `main_comparisons.csv`, `selection_audit.csv`, and `score_direction_sanity.csv`.

## DCASE2020 Final Comparison Table

- Dedicated config: `configs/experiments/dcase2020_final_comparison.yaml`.
- Dedicated module: `src/asd/experiments/dcase2020_final_comparison.py`.
- This is a consolidation run, not a new methodological experiment.
- Bank setups are `id_specific`, `machine_type_pooled`, and `leave_one_id_out`.
- Final methods are exactly `full_100_knn_k1`, `full_100_ratio_k5`, `hybrid_25_knn_k1`, `hybrid_25_ratio_k5`, and `medoid_25_ratio_k5`.
- q99 threshold metrics use train-normal pool scores only and exclude selected-memory self-matches.
- Main thesis output is `final_comparison_table.csv`; audit outputs include `metrics.csv`, `final_comparison_overall.csv`, `selection_audit.csv`, and `score_direction_sanity.csv`.

## DCASE2020 Prototype-Radius Viability

- Dedicated config: `configs/experiments/dcase2020_prototype_radius_viability.yaml`.
- Dedicated module: `src/asd/experiments/dcase2020_prototype_radius_viability.py`.
- This compact prototype check keeps only `id_specific` banks and compares final baselines against `centroid_radius_25` and `centroid_radius_10`.
- Prototype banks cluster train-normal embeddings per `machine_type/machine_id`; each prototype stores a centroid, p75 member-distance radius, and cluster size diagnostics.
- Prototype scoring is the mean of the 3 smallest centroid-normalized distances. q99 thresholds use train-normal scores only.
- Prototype `relative_memory` includes one centroid vector plus the stored radius and cluster-size scalar per prototype.
- Baseline rows `full_100_knn_k1` and `hybrid_25_ratio_k5` are verified against Experiment 8 when `results/refactor_check/dcase2020_final_comparison/metrics.csv` is present.
- Outputs include `metrics.csv`, `summary_by_machine_type.csv`, `overall_summary.csv`, `prototype_comparisons.csv`, `prototype_audit.csv`, `verification_checks.csv`, `stop_criterion.csv`, and `score_direction_sanity.csv`.

## DCASE2020 Segment-Level Scoring

- Dedicated config: `configs/experiments/dcase2020_segment_scoring.yaml`.
- Dedicated module: `src/asd/experiments/dcase2020_segment_scoring.py`.
- This compact diagnostic keeps only `id_specific` banks and compares clip baselines against segment-to-segment ratio-k5 scoring.
- Existing DCASE2023 frame-level code in `run_genrep_dcase2023.py` produces test frame embeddings but scores them against flattened train clip embeddings; treat that path as diagnostic, not a segment-memory template.
- DCASE2020 segment cache support writes per-clip arrays under `artifacts/features/train_features_dcase2020_beats_ft1_layer4_segments_temporal62_spectralmean/` and `artifacts/features/test_features_dcase2020_beats_ft1_layer4_segments_temporal62_spectralmean/`.
- Segment embeddings are true temporal outputs shaped `[num_clips, 62, 768]`, produced from BEATs layer outputs reshaped as `62 temporal x 8 spectral` and averaged over spectral positions.
- Segment memory is built from normal train segment embeddings only. For `hybrid_25_segment_ratio_k5`, reuse the existing hybrid-selected training clips and include all segments from those clips.
- Segment q99 threshold calibration scores train-normal clips with leave-one-clip-out exclusion: all segments from the scored clip are masked from the segment memory before pooling.
- Outputs include `metrics.csv`, `summary_by_machine_type.csv`, `summary_overall.csv`, `best_pooling_table.csv`, `segment_vs_clip_comparison.csv`, `segment_embedding_audit.csv`, `verification_checks.csv`, `decision_rule.csv`, and `dcase2023_frame_path_audit.md`.
