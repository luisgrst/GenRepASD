# EfficientAT Backend Scout

- Requested repo dir: `..\pretrained\efficientat\EfficientAT`
- Resolved repo dir: `C:\Users\lupi2\Desktop\masterarbeit\code\pretrained\efficientat`
- EfficientAT repo exists: `True`
- Requested checkpoint: `C:\Users\lupi2\Desktop\masterarbeit\code\pretrained\efficientat\weights\mn40_as_mAP_484.pt`
- Checkpoint exists: `True`
- Import status: `ok`
- Setup problem: `none`
- Repo warning: `WARNING: EfficientAT repo not found at C:\Users\lupi2\Desktop\masterarbeit\code\pretrained\efficientat\EfficientAT; using C:\Users\lupi2\Desktop\masterarbeit\code\pretrained\efficientat instead.`

## Model And Checkpoint Loading

- Loader pattern: `get_mobilenet(width_mult=NAME_TO_WIDTH(model_name), pretrained_name=None, strides=[2, 2, 2, 2], head_type="mlp")`
- Model name: `mn40_as`
- Width multiplier: `4.0`
- Checkpoint format: `raw_state_dict`
- Missing checkpoint keys: `0`
- Unexpected checkpoint keys: `0`

## Audio Preprocessing

- EfficientAT `inference.py` loads mono audio at 32000 Hz.
- Mel frontend: `AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320)`.
- DCASE clips are resampled to 32000 Hz and pad/trimmed to 320000 samples.
- Forward call: `spec = mel(waveform); preds, features = model(spec.unsqueeze(0))`.

## Feature Shapes

- Shape probe file: `..\database\dcase2023t2\data\dcase2023t2\eval_data\raw\grinder\train\section_00_source_train_normal_0000_grindstone_2_plate_2.wav`
- Waveform shape: `(320000,)`
- Mel/spec shape: `(1, 128, 1000)`
- Raw preds shape: `(1, 527)`
- Raw features shape: `(1, 3840)`
- Final embedding shape: `(3840,)`
- Final embedding dim: `3840`
- Final embedding dtype: `float32`

## Cache Paths

- Train cache: `train_features_efficientat_mn40_as_default\temp_dcase2023_add\train_efficientat_mn40_as_default_grinder.pkl`
- Test cache: `test_features_efficientat_mn40_as_default\temp_dcase2023_test\test_efficientat_mn40_as_default_grinder.pkl`

## Dependency Notes

- The script temporarily prepends the EfficientAT repo to `sys.path` and imports `helpers.utils`, `models.mn.model`, and `models.preprocess`.
- No packages are installed by this script.
