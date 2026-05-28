# DCASE2020 Hardness Percentile Sweep

- Groups evaluated: 23
- Groups skipped: 18
- Retention ratios: [0.01, 0.05, 0.1, 0.25]
- Random seeds: [0, 1, 2, 3, 4]
- Difficulty k: 5

## Full-Memory Score Direction

```
machine_type machine_id  mean_normal_score  mean_anomaly_score  score_separation      auc  pauc_0_1  score_direction_ok
      ToyCar      id_01           3.201983            5.008194          1.806211 0.925693  0.802176                True
      ToyCar      id_02           3.076955            5.013316          1.936361 0.960399  0.882537                True
      ToyCar      id_03           3.281137            4.159504          0.878367 0.854329  0.713662                True
      ToyCar      id_04           3.087149            4.975190          1.888041 0.989790  0.954377                True
 ToyConveyor      id_01           3.122532            3.986021          0.863490 0.782758  0.650263                True
 ToyConveyor      id_02           3.216218            3.604999          0.388781 0.672864  0.558099                True
 ToyConveyor      id_03           3.516106            4.361413          0.845307 0.821150  0.667167                True
         fan      id_00           3.819993            4.347675          0.527682 0.628919  0.519203                True
         fan      id_02           3.565805            5.208802          1.642996 0.859276  0.556077                True
         fan      id_04           3.742058            4.509047          0.766989 0.726983  0.505596                True
         fan      id_06           3.646663            6.745993          3.099330 0.942715  0.779268                True
        pump      id_00           4.544712            5.928221          1.383509 0.753497  0.542510                True
        pump      id_02           4.145354            6.285242          2.139889 0.846486  0.707444                True
        pump      id_04           5.341770            9.800045          4.458275 0.989900  0.955263                True
        pump      id_06           4.444097            6.267822          1.823725 0.810588  0.635707                True
      slider      id_00           4.158957            8.236915          4.077958 0.947416  0.740982                True
      slider      id_02           4.109397            6.810901          2.701504 0.873258  0.768185                True
      slider      id_04           3.755690            5.262217          1.506527 0.866011  0.580721                True
      slider      id_06           4.337517            4.860126          0.522609 0.667921  0.495565                True
       valve      id_00           3.791770            4.257172          0.465402 0.628992  0.523220                True
       valve      id_02           3.968037            4.328256          0.360219 0.623167  0.499123                True
       valve      id_04           3.859247            4.366457          0.507210 0.671083  0.496053                True
       valve      id_06           4.147425            4.124977         -0.022447 0.555583  0.484649               False
```

## band_70_90 minus band_90_100 pAUC@0.1

```
machine_type  retention_ratio  band_70_90_pauc_0_1  band_90_100_pauc_0_1  band_70_90_minus_band_90_100_pauc_0_1
      ToyCar             0.01             0.542931              0.567608                              -0.024677
      ToyCar             0.05             0.706724              0.697485                               0.009239
      ToyCar             0.10             0.726233              0.737246                              -0.011012
      ToyCar             0.25             0.807804              0.737246                               0.070558
 ToyConveyor             0.01             0.507857              0.521193                              -0.013336
 ToyConveyor             0.05             0.570919              0.530292                               0.040627
 ToyConveyor             0.10             0.580073              0.548705                               0.031368
 ToyConveyor             0.25             0.585103              0.548705                               0.036398
         fan             0.01             0.541603              0.582348                              -0.040745
         fan             0.05             0.563967              0.571003                              -0.007036
         fan             0.10             0.525637              0.605268                              -0.079631
         fan             0.25             0.589979              0.605268                              -0.015289
        pump             0.01             0.587504              0.577549                               0.009955
        pump             0.05             0.613010              0.613310                              -0.000300
        pump             0.10             0.619848              0.629149                              -0.009301
        pump             0.25             0.652682              0.629149                               0.023533
      slider             0.01             0.522275              0.564816                              -0.042541
      slider             0.05             0.569559              0.534077                               0.035482
      slider             0.10             0.548098              0.545055                               0.003043
      slider             0.25             0.573551              0.545055                               0.028496
       valve             0.01             0.509209              0.513214                              -0.004005
       valve             0.05             0.499434              0.508199                              -0.008765
       valve             0.10             0.518693              0.507013                               0.011680
       valve             0.25             0.500879              0.507013                              -0.006134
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