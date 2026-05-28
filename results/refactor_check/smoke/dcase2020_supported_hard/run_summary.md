# DCASE2020 Supported-Hard vs Isolated-Hard

- Groups evaluated: 1
- Groups skipped: 18
- Retention ratios: [0.05, 0.1, 0.25]
- Random seeds: [0, 1, 2, 3, 4]
- Difficulty k: 5
- Support k: 20
- Hard pool fraction: 0.2
- Hybrid hard fraction: 0.2

## Full-Memory Score Direction

```
machine_type machine_id  mean_normal_score  mean_anomaly_score  score_separation      auc  pauc_0_1  score_direction_ok
      ToyCar      id_01           3.201983            5.008194          1.806211 0.925693  0.802176                True
```

## Supported vs Isolated Delta

```
machine_type  retention_ratio  supported_hard_pauc  isolated_hard_pauc  hard_pauc  medoid_pauc  hybrid_supported_hard_pauc  hybrid_isolated_hard_pauc  supported_minus_isolated  hybrid_supported_minus_hybrid_isolated  hybrid_supported_minus_medoid  hybrid_supported_minus_original_hybrid
      ToyCar             0.05             0.810378            0.713773   0.713773     0.766519                    0.762417                   0.760082                  0.096605                                0.002335                      -0.004101                                0.002335
      ToyCar             0.10             0.796992            0.809923   0.796024     0.798758                    0.802916                   0.801208                 -0.012930                                0.001709                       0.004158                                0.001709
      ToyCar             0.25             0.796992            0.809923   0.818808     0.793404                    0.806049                   0.803543                 -0.012930                                0.002506                       0.012645                                0.002506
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