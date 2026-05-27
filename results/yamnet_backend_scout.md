# YAMNet Backend Scout

## Existing BEATs Backend

- BEATs is loaded in `run_genrep_dcase2023.py` in the model section after `get_dcase2023(train_split)`.
- For `model_name == beats_ft1`, the checkpoint path is:
  - `../pretrained/beats/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1.pt` when called with `--pretrained_model_dir ../pretrained/beats`
- The script imports `BEATs` and `BEATsConfig` from `beats.BEATs`, loads the PyTorch checkpoint, builds the model, loads the state dict, moves the model to CUDA, and calls `model.eval()`.

## Existing Audio Loading

- Audio clips are loaded by `src/datasets/audio_dataset.py::AudioDataset.get_data`.
- The loader uses `torchaudio.load(filename)`.
- It requires `sr == 16000`.
- If `audio_length` is set, `AudioDataset.adjust_size` trims or zero-pads the waveform to `audio_length`.
- The default `audio_length` in `run_genrep_dcase2023.py` is `160000`, so the current pipeline uses 10 seconds at 16 kHz.

## Existing BEATs Feature Extraction

- Train and test features are extracted in the per-machine loop in `run_genrep_dcase2023.py`.
- The script calls:
  - `model.extract_features(x, padding_mask=padding_mask, need_weights=True, layer=11)`
- BEATs attention/layer tensors are pooled as follows:
  - temporal pooling: `reshape(bs, 62, 8, -1).mean(1)`
  - spectral pooling: `reshape(bs, 62, 8, -1).mean(2)`
  - default clip pooling: mean over sequence frames
- The first BEATs pass is skipped with `[1:]`, leaving 12 layer tensors.
- With temporal pooling, cached feature shape is currently:
  - train: `torch.Size([12, 1000, 6144])`
  - test: `torch.Size([12, 200, 6144])`
- Layer 4 in user-facing terms maps to index `3` in the cached tensor.

## Existing Feature Cache

- BEATs caches are pickle files.
- Cache root is `args.save_path + f'_{model_name}'`.
- For the current BEATs ft1 temporal DCASE2023 evaluation setup:
  - train: `train_features_beats_ft1/temp_dcase2023_add/train_temporal_<machine>.pkl`
  - test: `train_features_beats_ft1/temp_dcase2023_test/test_temporal_<machine>.pkl`
- Cached BEATs payload is only the tensor/list of feature layers. File paths, labels, domains, section IDs, and machines are not stored in the pickle; they remain in `AudioDataset` and the `get_dcase2023` metadata dictionaries.

## Metadata

- Dataset roots are defined in `data_config.yaml`.
- DCASE2023 evaluation train dirs are under `../database/dcase2023t2/data/dcase2023t2/eval_data/raw/<machine>/train`.
- DCASE2023 evaluation test dirs are under `../database/dcase2023t2/data/dcase2023t2/eval_data/raw/<machine>/test`.
- `src/datasets/prepare_dcase2023.py` collects file paths, labels, source/target domain strings, machine names, and file attributes.
- Training labels/domains come from filename tokens:
  - normal/anomaly: `"normal"` in filename -> `0`, otherwise `1`
  - source/target: `"source"` in filename -> `source`, otherwise `target`
- Test labels/domains are loaded from official evaluator CSVs:
  - `dcase2023_task2_evaluator/ground_truth_data/ground_truth_<machine>_section_00_test.csv`
  - `dcase2023_task2_evaluator/ground_truth_domain/ground_truth_<machine>_section_00_test.csv`
- Section IDs are parsed by `section_id_from_file` using `section_[0-9][0-9]`.

## Refined Memory Logic

- Refined hard-normal experiments consume plain NumPy arrays of embeddings.
- Source and target official normal indices are selected from:
  - `train_dataset.source_list`
  - `train_dataset.label_list`
- Hard normals are selected from confirmed-normal test clips by scoring the test set with source_count=100 and official target normals only, then taking the highest-scoring normal clips.
- Source-domain hard normals are added to the source bank.
- Target-domain hard normals are added to the target bank.
- Added hard normals are excluded from evaluation.
- Small MemMixup uses target-bank vectors and nearest source-bank vectors:
  - `mixed = 0.9 * target + 0.1 * source_neighbor`

## Domain-Normalized kNN Scoring

- Domain-normalized scoring is implemented in:
  - `genrep_domain_normalized_scores`
  - `genrep_domain_normalized_details`
- Both compute source-bank and target-bank nearest-neighbor distances separately.
- Each score stream is standardized using the current evaluated samples:
  - `(score - mean) / std`
- The final anomaly score is:
  - `min(source_score_norm, target_score_norm)`
- Higher scores are treated as more anomalous.

## Local Dependency Check

Initial check showed `tensorflow` and `tensorflow_hub` missing. After installation, TensorFlow initially failed because the venv had `numpy==2.4.6`, while SciPy and TensorFlow-compatible binaries in this environment require an older NumPy ABI. NumPy was pinned to `1.26.4`.

Current active venv check:

- `tensorflow`: available, version `2.21.0`
- `tensorflow_hub`: available, version `0.16.1`
- `numpy`: available, version `1.26.4`
- `librosa`: available
- `soundfile`: available
- `scipy`: available, version `1.14.1`
- `torchaudio`: available

On native Windows, TensorFlow reports CPU-only execution for this install.

## Local YAMNet Files

- `../pretrained/yamnet/1/` exists.
- The extracted SavedModel is at:
  - `../pretrained/yamnet/1/extracted/saved_model.pb`
- The loader now searches below `--yamnet_model_dir`, so the default `../pretrained/yamnet/1` resolves to `../pretrained/yamnet/1/extracted`.

## Implementation Notes

- YAMNet should bypass the PyTorch BEATs loader and CUDA model path.
- YAMNet caches should not overwrite BEATs caches.
- A practical cache format is a pickle dict containing embeddings plus metadata:
  - `embeddings`
  - `file_paths`
  - `labels`
  - `domains`
  - `section_ids`
  - `machine`
  - `pooling`
  - `backend`
- The refined memory and domain-normalized scoring functions can consume YAMNet embeddings directly as 2D NumPy arrays with shape `(num_clips, 1024)`.
