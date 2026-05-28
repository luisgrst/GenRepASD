# DCASE2020 Supported-Hard vs Isolated-Hard

- Groups evaluated: 23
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

## Supported vs Isolated Delta

```
machine_type  retention_ratio  supported_hard_pauc  isolated_hard_pauc  hard_pauc  medoid_pauc  hybrid_supported_hard_pauc  hybrid_isolated_hard_pauc  supported_minus_isolated  hybrid_supported_minus_hybrid_isolated  hybrid_supported_minus_medoid  hybrid_supported_minus_original_hybrid
      ToyCar             0.05             0.756595            0.709561   0.709561     0.808391                    0.810785                   0.809165                  0.047034                                0.001619                       0.002394                                0.001619
      ToyCar             0.10             0.797156            0.725271   0.737246     0.825558                    0.832046                   0.830086                  0.071885                                0.001959                       0.006487                                0.001959
      ToyCar             0.25             0.797156            0.725271   0.817420     0.822546                    0.834106                   0.830727                  0.071885                                0.003379                       0.011560                                0.003379
 ToyConveyor             0.05             0.551107            0.544166   0.543364     0.589642                    0.590894                   0.594199                  0.006941                               -0.003306                       0.001252                               -0.003306
 ToyConveyor             0.10             0.577398            0.566155   0.548705     0.600325                    0.598733                   0.608352                  0.011243                               -0.009619                      -0.001592                               -0.009619
 ToyConveyor             0.25             0.577398            0.566155   0.604971     0.606554                    0.617715                   0.632412                  0.011243                               -0.014697                       0.011161                               -0.013800
         fan             0.05             0.577013            0.568202   0.572958     0.568553                    0.566938                   0.570586                  0.008810                               -0.003648                      -0.001615                               -0.003648
         fan             0.10             0.570700            0.622652   0.604604     0.576956                    0.586103                   0.575987                 -0.051952                                0.010116                       0.009147                                0.010116
         fan             0.25             0.570700            0.622652   0.612314     0.583243                    0.591503                   0.589682                 -0.051952                                0.001821                       0.008261                                0.001821
        pump             0.05             0.605354            0.643585   0.643585     0.625703                    0.631678                   0.650547                 -0.038232                               -0.018869                       0.005974                               -0.018869
        pump             0.10             0.620683            0.643430   0.634281     0.655838                    0.654176                   0.657304                 -0.022747                               -0.003128                      -0.001662                               -0.003128
        pump             0.25             0.620683            0.643430   0.689984     0.696668                    0.701655                   0.706526                 -0.022747                               -0.004872                       0.004987                               -0.004872
      slider             0.05             0.528102            0.568019   0.568019     0.603070                    0.575165                   0.590356                 -0.039917                               -0.015191                      -0.027905                               -0.015191
      slider             0.10             0.552250            0.554319   0.545424     0.624088                    0.620823                   0.621501                 -0.002070                               -0.000678                      -0.003265                               -0.000678
      slider             0.25             0.552250            0.554319   0.603132     0.625530                    0.638158                   0.636187                 -0.002070                                0.001971                       0.012628                                0.001971
       valve             0.05             0.506493            0.505592   0.505592     0.504964                    0.505744                   0.507491                  0.000901                               -0.001747                       0.000780                               -0.001747
       valve             0.10             0.499685            0.511610   0.507013     0.506613                    0.505746                   0.506382                 -0.011925                               -0.000636                      -0.000867                               -0.000636
       valve             0.25             0.499685            0.511610   0.499631     0.503757                    0.505411                   0.500117                 -0.011925                                0.005294                       0.001654                                0.005294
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