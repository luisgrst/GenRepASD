# EfficientAT Tap Scout mn40_as

- Model name: `mn40_as`
- Repo dir: `C:\Users\lupi2\Desktop\masterarbeit\code\pretrained\efficientat`
- Weight path: `C:\Users\lupi2\Desktop\masterarbeit\code\pretrained\efficientat\weights\mn40_as_mAP_484.pt`
- Probe clip: `..\database\dcase2023t2\data\dcase2023t2\eval_data\raw\grinder\train\section_00_source_train_normal_0000_grindstone_2_plate_2.wav`
- Forward signature: `preds, features = model(spec.unsqueeze(0))`
- Tap pooling: `gap`
- Candidate hooked modules: `19`

## Selected First-Sweep Taps

- `early`: `features.2` (InvertedResidual), raw `(1, 96, 32, 250)`, dim `96`, interpreted as [B, C, T, F], global average pooled over T/F
- `middle_1`: `features.6` (InvertedResidual), raw `(1, 160, 16, 125)`, dim `160`, interpreted as [B, C, T, F], global average pooled over T/F
- `middle_2`: `features.10` (InvertedResidual), raw `(1, 320, 8, 63)`, dim `320`, interpreted as [B, C, T, F], global average pooled over T/F
- `late`: `features.15` (InvertedResidual), raw `(1, 640, 4, 32)`, dim `640`, interpreted as [B, C, T, F], global average pooled over T/F
- `pre_head`: `features.16` (ConvNormActivation), raw `(1, 3840, 4, 32)`, dim `3840`, interpreted as [B, C, T, F], global average pooled over T/F
- `final_default`: `final_default` (final_default), raw `(1, 3840)`, dim `3840`, current final/default feature

## Candidate Rows

```
       tap_id   module_name       module_class output_type         raw_shape  num_elements  tensor_like  usable  embedding_dim                                                      reason
   features_0    features.0 ConvNormActivation      Tensor  (1, 64, 64, 500)       2048000         True    True             64 interpreted as [B, C, T, F], global average pooled over T/F
   features_1    features.1   InvertedResidual      Tensor  (1, 64, 64, 500)       2048000         True    True             64 interpreted as [B, C, T, F], global average pooled over T/F
   features_2    features.2   InvertedResidual      Tensor  (1, 96, 32, 250)        768000         True    True             96 interpreted as [B, C, T, F], global average pooled over T/F
   features_3    features.3   InvertedResidual      Tensor  (1, 96, 32, 250)        768000         True    True             96 interpreted as [B, C, T, F], global average pooled over T/F
   features_4    features.4   InvertedResidual      Tensor (1, 160, 16, 125)        320000         True    True            160 interpreted as [B, C, T, F], global average pooled over T/F
   features_5    features.5   InvertedResidual      Tensor (1, 160, 16, 125)        320000         True    True            160 interpreted as [B, C, T, F], global average pooled over T/F
   features_6    features.6   InvertedResidual      Tensor (1, 160, 16, 125)        320000         True    True            160 interpreted as [B, C, T, F], global average pooled over T/F
   features_7    features.7   InvertedResidual      Tensor   (1, 320, 8, 63)        161280         True    True            320 interpreted as [B, C, T, F], global average pooled over T/F
   features_8    features.8   InvertedResidual      Tensor   (1, 320, 8, 63)        161280         True    True            320 interpreted as [B, C, T, F], global average pooled over T/F
   features_9    features.9   InvertedResidual      Tensor   (1, 320, 8, 63)        161280         True    True            320 interpreted as [B, C, T, F], global average pooled over T/F
  features_10   features.10   InvertedResidual      Tensor   (1, 320, 8, 63)        161280         True    True            320 interpreted as [B, C, T, F], global average pooled over T/F
  features_11   features.11   InvertedResidual      Tensor   (1, 448, 8, 63)        225792         True    True            448 interpreted as [B, C, T, F], global average pooled over T/F
  features_12   features.12   InvertedResidual      Tensor   (1, 448, 8, 63)        225792         True    True            448 interpreted as [B, C, T, F], global average pooled over T/F
  features_13   features.13   InvertedResidual      Tensor   (1, 640, 4, 32)         81920         True    True            640 interpreted as [B, C, T, F], global average pooled over T/F
  features_14   features.14   InvertedResidual      Tensor   (1, 640, 4, 32)         81920         True    True            640 interpreted as [B, C, T, F], global average pooled over T/F
  features_15   features.15   InvertedResidual      Tensor   (1, 640, 4, 32)         81920         True    True            640 interpreted as [B, C, T, F], global average pooled over T/F
  features_16   features.16 ConvNormActivation      Tensor  (1, 3840, 4, 32)        491520         True    True           3840 interpreted as [B, C, T, F], global average pooled over T/F
 classifier_0  classifier.0  AdaptiveAvgPool2d      Tensor   (1, 3840, 1, 1)          3840         True    True           3840 interpreted as [B, C, T, F], global average pooled over T/F
 classifier_2  classifier.2             Linear      Tensor         (1, 5120)          5120         True    True           5120                                                          ok
final_default final_default      final_default      Tensor         (1, 3840)          3840         True    True           3840                               model exported final features
```
