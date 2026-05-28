# DCASE2020 ID-Specific vs Pooled Memory

- Groups evaluated: 1
- Groups skipped: 18
- Retention ratios: [0.1, 0.25, 1.0]
- Policies: ['full', 'medoid', 'hybrid', 'hard']
- Difficulty k: 5

## Full-Memory Score Direction

```
machine_type machine_id          bank_setup  mean_normal_score  mean_anomaly_score  score_separation      auc  pauc_0_1  score_direction_ok
      ToyCar      id_01         id_specific           3.201982            5.008194          1.806211 0.925693  0.802176                True
      ToyCar      id_01 machine_type_pooled           3.187538            4.589202          1.401665 0.919318  0.784803                True
      ToyCar      id_01    leave_one_id_out           3.838784            4.818985          0.980200 0.839816  0.748234                True
```

## Mismatch Penalty

```
machine_type policy  retention_ratio  id_specific_pauc  pooled_pauc  leave_one_id_out_pauc  pooled_minus_id_specific  leave_one_out_minus_id_specific
      ToyCar   full             1.00          0.802176     0.784803               0.748234                 -0.017373                        -0.053942
      ToyCar   hard             0.10          0.796024     0.722260               0.769993                 -0.073764                        -0.026031
      ToyCar   hard             0.25          0.818808     0.754842               0.789075                 -0.063967                        -0.029733
      ToyCar   hard             1.00          0.802176     0.784803               0.748234                 -0.017373                        -0.053942
      ToyCar hybrid             0.10          0.801208     0.782411               0.741741                 -0.018797                        -0.059467
      ToyCar hybrid             0.25          0.803543     0.798189               0.736728                 -0.005354                        -0.066815
      ToyCar hybrid             1.00          0.802176     0.784803               0.748234                 -0.017373                        -0.053942
      ToyCar medoid             0.10          0.798758     0.767430               0.712634                 -0.031328                        -0.086124
      ToyCar medoid             0.25          0.793404     0.779506               0.718700                 -0.013898                        -0.074704
      ToyCar medoid             1.00          0.802176     0.784803               0.748234                 -0.017373                        -0.053942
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