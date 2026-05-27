# DCASE2023T2 Grinder Data Scout

## Scope

This report scouts the DCASE2023T2 data path used by `run_genrep_dcase2023.py` for the grinder machine. Counts were derived by calling `src.datasets.prepare_dcase2023.get_dcase2023("add")` from the repo root with the local virtualenv.

## Relevant Code Paths

- `run_genrep_dcase2023.py`
  - CLI args define `--train_split`, `--eval_split`, `--machine_filter`, `--layer_filter`, `--top_k`, pooling mode, and experiment flags.
  - `datasets = get_dcase2023(train_split)` loads train/valid/test metadata.
  - `machine_names = np.unique(train_data["machine_names"])`, optionally filtered by `--machine_filter`.
  - `AudioDataset(..., machine_name=class_name, source_list=...)` filters each split to the selected machine.
  - Train features are cached at `train_features_<model>/temp_dcase2023_<train_split>/train_<pooling>_<machine>.pkl`.
  - Test features are cached at `train_features_<model>/temp_dcase2023_<eval_split>/<eval_split>_<pooling-or-temporal_frame_level>_<machine>.pkl`.
  - `compute_knn_scores(...)` assumes the first 990 training embeddings are source-domain and the remaining embeddings are target-domain. It then computes separate source and target kNN scores and takes the minimum after domain-wise score standardization.
- `src/datasets/prepare_dcase2023.py`
  - `get_dcase2023(train_split)` reads `data_config.yaml`, selects train dirs, and prepares train/valid/test dictionaries.
  - `get_filename_list(...)` recursively discovers `*.wav` files.
  - `get_data_list(...)` prepares train/valid files from filenames.
  - `get_test_data_list(...)` prepares eval test files from official evaluator ground-truth CSVs.
  - `get_meta_list(...)` labels train/valid files from filename tokens: `normal` -> 0, otherwise 1; `source` -> source, otherwise target.
  - `get_attributes(...)` parses machine type from the path, section id from `section_[0-9][0-9]`, and attribute tokens from filename fields after the sixth underscore-separated field.
- `src/datasets/audio_dataset.py`
  - `AudioDataset` filters by machine and can further filter by `domain="source"` or `domain="target"`.

## Root Paths and File Patterns

Dataset roots are configured in `data_config.yaml`.

- Official eval support/train grinder folder:
  - `../database/dcase2023t2/data/dcase2023t2/eval_data/raw/grinder/train`
- Official eval test grinder folder:
  - `../database/dcase2023t2/data/dcase2023t2/eval_data/raw/grinder/test`
- Train filename patterns observed:
  - `section_00_source_train_normal_####_...wav`
  - `section_00_target_train_normal_####_...wav`
- Test filename pattern observed:
  - `section_00_####.wav`
- Test labels:
  - `dcase2023_task2_evaluator/ground_truth_data/ground_truth_grinder_section_00_test.csv`
- Test domains:
  - `dcase2023_task2_evaluator/ground_truth_domain/ground_truth_grinder_section_00_test.csv`

## Grinder Counts

Runtime split: `train_split="add"`, `eval_split="test"`.

| Split | Domain | Normal | Anomaly | Total |
| --- | --- | ---: | ---: | ---: |
| train | source | 990 | 0 | 990 |
| train | target | 10 | 0 | 10 |
| test | source | 107 | 27 | 134 |
| test | target | 36 | 30 | 66 |
| test | all | 143 | 57 | 200 |

There are no grinder entries in the `valid` split because grinder is an eval machine in this repo configuration.

## Where the 10 Target Normals Enter the Memory Bank

For `train_split="add"`, grinder train files are loaded from the eval support folder. The sorted file order places all `section_00_source_train_normal_...wav` files before all `section_00_target_train_normal_...wav` files. `run_genrep_dcase2023.py` keeps this order when extracting `train_feature_layers`.

`compute_knn_scores(...)` then splits the memory bank as:

- `source_dist = dist_matrix[:, :990]`
- `target_dist = dist_matrix[:, 990:]`

Therefore the official 10 target training normals are the tail of the grinder train memory bank.

## Additional Confirmed Target-Normal Availability

No additional confirmed-normal target-domain files exist in the official grinder training/support split. The official training split has exactly 10 target-domain normal grinder clips.

The only additional confirmed target-domain normal grinder clips found by this repo are in the eval test split via ground-truth labels: 36 target-domain normal test clips. Using them in the memory bank would use test labels and must be treated as an ORACLE, non-deployable ablation. Any such clips must be removed from evaluation.

## Leakage Risks

- Training/support labels are inferred from filenames, but eval test labels and domains are loaded from ground-truth CSVs. This is valid for evaluation, but not for deployable training decisions.
- Adding any test-normal clip to the memory bank requires using test labels and is leakage unless explicitly marked as oracle ablation.
- Test anomalies must never enter the memory bank. They are only identifiable through ground-truth labels and should remain evaluation-only.
- The current kNN code hardcodes the source/target split at 990 source samples. Any experiment that changes target-bank size must avoid relying on `990:]` unless it preserves source-first ordering and explicitly constructs the source and target banks.
