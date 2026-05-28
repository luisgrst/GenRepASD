# DCASE2020 Threshold Stability

- Groups evaluated: 23
- Groups skipped: 18
- Policies: ['full', 'medoid', 'hybrid']
- Threshold rules: ['q95', 'q99', 'q995', 'mean_plus_3std']
- Compressed retention ratio: 0.25
- Train threshold scores exclude self-matches when a scored train sample is present in memory.

## Threshold Stability Summary

```
         bank_setup policy  retention_ratio threshold_rule  test_fpr_mean  test_fpr_std  test_fpr_max  test_tpr_mean  test_tpr_std  f1_mean
        id_specific   full             1.00 mean_plus_3std       0.013005      0.013490      0.050000       0.185268      0.236861 0.257710
        id_specific   full             1.00            q95       0.056758      0.023189      0.100000       0.385413      0.327262 0.464497
        id_specific   full             1.00            q99       0.014636      0.012879      0.050000       0.205437      0.244699 0.282024
        id_specific   full             1.00           q995       0.008401      0.009889      0.040000       0.161997      0.223015 0.228133
        id_specific hybrid             0.25 mean_plus_3std       0.008921      0.010342      0.040000       0.158336      0.224352 0.222692
        id_specific hybrid             0.25            q95       0.055818      0.023659      0.110000       0.373584      0.324492 0.451239
        id_specific hybrid             0.25            q99       0.011856      0.010900      0.040000       0.207538      0.250300 0.283891
        id_specific hybrid             0.25           q995       0.007508      0.007197      0.030000       0.162874      0.224684 0.228647
        id_specific medoid             0.25 mean_plus_3std       0.013277      0.014516      0.060000       0.160146      0.217941 0.227444
        id_specific medoid             0.25            q95       0.063800      0.029273      0.120000       0.373085      0.316392 0.452783
        id_specific medoid             0.25            q99       0.015964      0.013912      0.060000       0.195764      0.241675 0.269858
        id_specific medoid             0.25           q995       0.008293      0.009588      0.040000       0.148473      0.207602 0.213200
   leave_one_id_out   full             1.00 mean_plus_3std       0.243727      0.365527      1.000000       0.347408      0.363572 0.318401
   leave_one_id_out   full             1.00            q95       0.421739      0.378790      1.000000       0.516385      0.382484 0.439694
   leave_one_id_out   full             1.00            q99       0.270124      0.367803      1.000000       0.362692      0.383854 0.312149
   leave_one_id_out   full             1.00           q995       0.229379      0.359627      1.000000       0.317426      0.373889 0.278973
   leave_one_id_out hybrid             0.25 mean_plus_3std       0.198944      0.364748      1.000000       0.266685      0.335676 0.252787
   leave_one_id_out hybrid             0.25            q95       0.351056      0.345942      1.000000       0.479583      0.361854 0.435987
   leave_one_id_out hybrid             0.25            q99       0.227578      0.363079      1.000000       0.324636      0.349238 0.307909
   leave_one_id_out hybrid             0.25           q995       0.199379      0.362417      1.000000       0.285728      0.345167 0.269713
   leave_one_id_out medoid             0.25 mean_plus_3std       0.199130      0.362787      1.000000       0.259498      0.333126 0.245656
   leave_one_id_out medoid             0.25            q95       0.337516      0.343270      1.000000       0.468160      0.357798 0.432267
   leave_one_id_out medoid             0.25            q99       0.209876      0.359780      1.000000       0.299834      0.342479 0.286971
   leave_one_id_out medoid             0.25           q995       0.188137      0.360749      1.000000       0.248226      0.339018 0.227924
machine_type_pooled   full             1.00 mean_plus_3std       0.018960      0.021133      0.074286       0.193807      0.261677 0.253370
machine_type_pooled   full             1.00            q95       0.100464      0.105669      0.408571       0.362650      0.360306 0.401320
machine_type_pooled   full             1.00            q99       0.028410      0.039622      0.148571       0.222782      0.299374 0.273639
machine_type_pooled   full             1.00           q995       0.013952      0.019771      0.068571       0.174298      0.250152 0.230800
machine_type_pooled hybrid             0.25 mean_plus_3std       0.004938      0.007037      0.030000       0.107511      0.149429 0.166831
machine_type_pooled hybrid             0.25            q95       0.055881      0.026904      0.117143       0.306444      0.302394 0.379700
machine_type_pooled hybrid             0.25            q99       0.011095      0.009397      0.030000       0.159307      0.199631 0.229494
machine_type_pooled hybrid             0.25           q995       0.005264      0.006278      0.020000       0.125620      0.175034 0.187111
machine_type_pooled medoid             0.25 mean_plus_3std       0.010319      0.011292      0.040000       0.105882      0.140846 0.166356
machine_type_pooled medoid             0.25            q95       0.061721      0.027869      0.120000       0.297868      0.292596 0.372338
machine_type_pooled medoid             0.25            q99       0.016135      0.012672      0.040000       0.149643      0.189702 0.217659
machine_type_pooled medoid             0.25           q995       0.008145      0.010104      0.030000       0.113325      0.166010 0.170214
```

## Worst Cases

```
         bank_setup policy  retention_ratio threshold_rule worst_fpr_machine_type worst_fpr_machine_id  worst_test_fpr  corresponding_test_tpr  corresponding_f1
        id_specific   full             1.00 mean_plus_3std                   pump                id_00        0.050000                0.104895          0.184049
        id_specific   full             1.00            q95                   pump                id_00        0.100000                0.279720          0.414508
        id_specific   full             1.00            q99                 slider                id_00        0.050000                0.500000          0.660482
        id_specific   full             1.00           q995                 slider                id_00        0.040000                0.373596          0.539554
        id_specific hybrid             0.25 mean_plus_3std                   pump                id_00        0.040000                0.083916          0.150943
        id_specific hybrid             0.25            q95                 slider                id_00        0.110000                0.910112          0.937771
        id_specific hybrid             0.25            q99                   pump                id_00        0.040000                0.090909          0.162500
        id_specific hybrid             0.25           q995                 slider                id_00        0.030000                0.376404          0.543611
        id_specific medoid             0.25 mean_plus_3std                   pump                id_00        0.060000                0.090909          0.160494
        id_specific medoid             0.25            q95                   pump                id_00        0.120000                0.216783          0.333333
        id_specific medoid             0.25            q99                   pump                id_00        0.060000                0.090909          0.160494
        id_specific medoid             0.25           q995                 slider                id_00        0.040000                0.205056          0.337182
   leave_one_id_out   full             1.00 mean_plus_3std            ToyConveyor                id_01        1.000000                1.000000          0.500000
   leave_one_id_out   full             1.00            q95                   pump                id_04        1.000000                0.900000          0.620690
   leave_one_id_out   full             1.00            q99            ToyConveyor                id_01        1.000000                1.000000          0.500000
   leave_one_id_out   full             1.00           q995            ToyConveyor                id_01        1.000000                1.000000          0.500000
   leave_one_id_out hybrid             0.25 mean_plus_3std            ToyConveyor                id_01        1.000000                1.000000          0.500000
   leave_one_id_out hybrid             0.25            q95                   pump                id_04        1.000000                0.870000          0.606272
   leave_one_id_out hybrid             0.25            q99            ToyConveyor                id_01        1.000000                1.000000          0.500000
   leave_one_id_out hybrid             0.25           q995            ToyConveyor                id_01        1.000000                1.000000          0.500000
   leave_one_id_out medoid             0.25 mean_plus_3std            ToyConveyor                id_01        1.000000                1.000000          0.500000
   leave_one_id_out medoid             0.25            q95                   pump                id_04        1.000000                0.860000          0.601399
   leave_one_id_out medoid             0.25            q99            ToyConveyor                id_01        1.000000                1.000000          0.500000
   leave_one_id_out medoid             0.25           q995            ToyConveyor                id_01        1.000000                1.000000          0.500000
machine_type_pooled   full             1.00 mean_plus_3std                 ToyCar                id_03        0.074286                0.490566          0.617577
machine_type_pooled   full             1.00            q95                 ToyCar                id_03        0.408571                0.852830          0.712934
machine_type_pooled   full             1.00            q99                 ToyCar                id_03        0.148571                0.649057          0.703476
machine_type_pooled   full             1.00           q995                 ToyCar                id_01        0.068571                0.655303          0.750542
machine_type_pooled hybrid             0.25 mean_plus_3std                    fan                id_00        0.030000                0.004914          0.009709
machine_type_pooled hybrid             0.25            q95                 ToyCar                id_03        0.117143                0.528302          0.627803
machine_type_pooled hybrid             0.25            q99                    fan                id_00        0.030000                0.007371          0.014528
machine_type_pooled hybrid             0.25           q995                    fan                id_00        0.020000                0.002457          0.004878
machine_type_pooled medoid             0.25 mean_plus_3std                    fan                id_00        0.040000                0.009828          0.019277
machine_type_pooled medoid             0.25            q95                    fan                id_00        0.120000                0.130221          0.224576
machine_type_pooled medoid             0.25            q99                    fan                id_00        0.040000                0.009828          0.019277
machine_type_pooled medoid             0.25           q995                  valve                id_06        0.030000                0.008333          0.016129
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