# DCASE2020 Hardness Percentile Sweep

- Groups evaluated: 1
- Groups skipped: 18
- Retention ratios: [0.01, 0.05, 0.1, 0.25]
- Random seeds: [0, 1, 2, 3, 4]
- Difficulty k: 5

## Full-Memory Score Direction

```
machine_type machine_id  mean_normal_score  mean_anomaly_score  score_separation      auc  pauc_0_1  score_direction_ok
      ToyCar      id_01           3.201983            5.008194          1.806211 0.925693  0.802176                True
```

## band_70_90 minus band_90_100 pAUC@0.1

```
machine_type  retention_ratio  band_70_90_pauc_0_1  band_90_100_pauc_0_1  band_70_90_minus_band_90_100_pauc_0_1
      ToyCar             0.01             0.521531              0.514069                               0.007462
      ToyCar             0.05             0.774037              0.755013                               0.019025
      ToyCar             0.10             0.777284              0.796024                              -0.018740
      ToyCar             0.25             0.790955              0.796024                              -0.005069
```

## Skipped Groups

- `ToyCar/id_05`: train_normals=0, labelled_test=515
- `ToyCar/id_06`: train_normals=0, labelled_test=515
- `ToyCar/id_07`: train_normals=0, labelled_test=515
- `ToyConveyor/id_04`: train_normals=0, labelled_test=555
- `ToyConveyor/id_05`: train_normals=0, labelled_test=555
- `ToyConveyor/id_06`: train_normals=0, labelled_test=555
- `fan/id_01`: train_normals=0, labelled_test=426
- `fan/id_03`: train_normals=0, labelled_test=458
- `fan/id_05`: train_normals=0, labelled_test=458
- `pump/id_01`: train_normals=0, labelled_test=216
- `pump/id_03`: train_normals=0, labelled_test=213
- `pump/id_05`: train_normals=0, labelled_test=348
- `slider/id_01`: train_normals=0, labelled_test=278
- `slider/id_03`: train_normals=0, labelled_test=278
- `slider/id_05`: train_normals=0, labelled_test=278
- `valve/id_01`: train_normals=0, labelled_test=220
- `valve/id_03`: train_normals=0, labelled_test=220
- `valve/id_05`: train_normals=0, labelled_test=500