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
