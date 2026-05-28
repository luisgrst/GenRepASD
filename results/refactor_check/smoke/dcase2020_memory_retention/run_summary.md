# DCASE2020 Memory Retention Curves

- Groups evaluated: 1
- Groups skipped: 18
- Retention ratios: [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
- Random seeds: [0, 1, 2, 3, 4]
- Difficulty k: 5
- Medoid max clusters: 128
- Hybrid hard fraction: 0.2

## Full-Memory Score Direction

```
machine_type machine_id  mean_normal_score  mean_anomaly_score  score_separation      auc  pauc_0_1  score_direction_ok
      ToyCar      id_01           3.201983            5.008194          1.806211 0.925693  0.802176                True
```

## Machine-Type Summary

```
machine_type policy  retention_ratio  auc_mean  auc_std  pauc_0_1_mean  pauc_0_1_std
      ToyCar   easy             0.01  0.754026      NaN       0.511848           NaN
      ToyCar   easy             0.02  0.850952      NaN       0.694634           NaN
      ToyCar   easy             0.05  0.853685      NaN       0.699932           NaN
      ToyCar   easy             0.10  0.863323      NaN       0.694463           NaN
      ToyCar   easy             0.25  0.868193      NaN       0.692185           NaN
      ToyCar   easy             0.50  0.883496      NaN       0.704090           NaN
      ToyCar   easy             1.00  0.925693      NaN       0.802176           NaN
      ToyCar   full             1.00  0.925693      NaN       0.802176           NaN
      ToyCar   hard             0.01  0.680639      NaN       0.529392           NaN
      ToyCar   hard             0.02  0.697251      NaN       0.517202           NaN
      ToyCar   hard             0.05  0.819275      NaN       0.713773           NaN
      ToyCar   hard             0.10  0.849762      NaN       0.796024           NaN
      ToyCar   hard             0.25  0.878236      NaN       0.818808           NaN
      ToyCar   hard             0.50  0.925022      NaN       0.829859           NaN
      ToyCar   hard             1.00  0.925693      NaN       0.802176           NaN
      ToyCar hybrid             0.01  0.859470      NaN       0.690704           NaN
      ToyCar hybrid             0.02  0.885335      NaN       0.724937           NaN
      ToyCar hybrid             0.05  0.902933      NaN       0.760082           NaN
      ToyCar hybrid             0.10  0.917576      NaN       0.801208           NaN
      ToyCar hybrid             0.25  0.917446      NaN       0.803543           NaN
      ToyCar hybrid             0.50  0.916553      NaN       0.806847           NaN
      ToyCar hybrid             1.00  0.925693      NaN       0.802176           NaN
      ToyCar medoid             0.01  0.881353      NaN       0.734735           NaN
      ToyCar medoid             0.02  0.893528      NaN       0.739348           NaN
      ToyCar medoid             0.05  0.910682      NaN       0.766519           NaN
      ToyCar medoid             0.10  0.923755      NaN       0.798758           NaN
      ToyCar medoid             0.25  0.917673      NaN       0.793404           NaN
      ToyCar medoid             0.50  0.910676      NaN       0.786910           NaN
      ToyCar medoid             1.00  0.925693      NaN       0.802176           NaN
      ToyCar random             0.01  0.792024 0.050503       0.591832      0.103163
      ToyCar random             0.02  0.871155 0.012609       0.720905      0.022945
      ToyCar random             0.05  0.887895 0.010544       0.736648      0.020367
      ToyCar random             0.10  0.900906 0.005979       0.765681      0.009321
      ToyCar random             0.25  0.911502 0.005147       0.784267      0.011707
      ToyCar random             0.50  0.921276 0.002837       0.794725      0.011229
      ToyCar random             1.00  0.925693 0.000000       0.802176      0.000000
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