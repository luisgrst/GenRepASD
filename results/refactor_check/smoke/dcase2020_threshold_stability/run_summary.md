# DCASE2020 Threshold Stability

- Groups evaluated: 1
- Groups skipped: 18
- Policies: ['full', 'medoid', 'hybrid']
- Threshold rules: ['q95', 'q99', 'q995', 'mean_plus_3std']
- Compressed retention ratio: 0.25
- Train threshold scores exclude self-matches when a scored train sample is present in memory.

## Threshold Stability Summary

```
         bank_setup policy  retention_ratio threshold_rule  test_fpr_mean  test_fpr_std  test_fpr_max  test_tpr_mean  test_tpr_std  f1_mean
        id_specific   full             1.00 mean_plus_3std       0.008571           NaN      0.008571       0.431818           NaN 0.598425
        id_specific   full             1.00            q95       0.065714           NaN      0.065714       0.689394           NaN 0.776119
        id_specific   full             1.00            q99       0.011429           NaN      0.011429       0.503788           NaN 0.663342
        id_specific   full             1.00           q995       0.005714           NaN      0.005714       0.363636           NaN 0.530387
        id_specific hybrid             0.25 mean_plus_3std       0.008571           NaN      0.008571       0.431818           NaN 0.598425
        id_specific hybrid             0.25            q95       0.068571           NaN      0.068571       0.708333           NaN 0.787368
        id_specific hybrid             0.25            q99       0.008571           NaN      0.008571       0.511364           NaN 0.671642
        id_specific hybrid             0.25           q995       0.008571           NaN      0.008571       0.416667           NaN 0.583554
        id_specific medoid             0.25 mean_plus_3std       0.005714           NaN      0.005714       0.412879           NaN 0.581333
        id_specific medoid             0.25            q95       0.065714           NaN      0.065714       0.670455           NaN 0.762931
        id_specific medoid             0.25            q99       0.008571           NaN      0.008571       0.481061           NaN 0.644670
        id_specific medoid             0.25           q995       0.005714           NaN      0.005714       0.412879           NaN 0.581333
   leave_one_id_out   full             1.00 mean_plus_3std       0.331429           NaN      0.331429       0.818182           NaN 0.724832
   leave_one_id_out   full             1.00            q95       0.802857           NaN      0.802857       0.958333           NaN 0.634085
   leave_one_id_out   full             1.00            q99       0.560000           NaN      0.560000       0.886364           NaN 0.674352
   leave_one_id_out   full             1.00           q995       0.451429           NaN      0.451429       0.844697           NaN 0.691473
   leave_one_id_out hybrid             0.25 mean_plus_3std       0.040000           NaN      0.040000       0.500000           NaN 0.643902
   leave_one_id_out hybrid             0.25            q95       0.500000           NaN      0.500000       0.852273           NaN 0.677711
   leave_one_id_out hybrid             0.25            q99       0.200000           NaN      0.200000       0.734848           NaN 0.734848
   leave_one_id_out hybrid             0.25           q995       0.085714           NaN      0.085714       0.617424           NaN 0.713348
   leave_one_id_out medoid             0.25 mean_plus_3std       0.042857           NaN      0.042857       0.443182           NaN 0.590909
   leave_one_id_out medoid             0.25            q95       0.451429           NaN      0.451429       0.840909           NaN 0.689441
   leave_one_id_out medoid             0.25            q99       0.100000           NaN      0.100000       0.636364           NaN 0.719486
   leave_one_id_out medoid             0.25           q995       0.042857           NaN      0.042857       0.443182           NaN 0.590909
machine_type_pooled   full             1.00 mean_plus_3std       0.074286           NaN      0.074286       0.681818           NaN 0.765957
machine_type_pooled   full             1.00            q95       0.342857           NaN      0.342857       0.939394           NaN 0.784810
machine_type_pooled   full             1.00            q99       0.125714           NaN      0.125714       0.814394           NaN 0.822180
machine_type_pooled   full             1.00           q995       0.068571           NaN      0.068571       0.655303           NaN 0.750542
machine_type_pooled hybrid             0.25 mean_plus_3std       0.005714           NaN      0.005714       0.352273           NaN 0.518106
machine_type_pooled hybrid             0.25            q95       0.100000           NaN      0.100000       0.734848           NaN 0.787018
machine_type_pooled hybrid             0.25            q99       0.017143           NaN      0.017143       0.511364           NaN 0.666667
machine_type_pooled hybrid             0.25           q995       0.008571           NaN      0.008571       0.431818           NaN 0.598425
machine_type_pooled medoid             0.25 mean_plus_3std       0.002857           NaN      0.002857       0.337121           NaN 0.502825
machine_type_pooled medoid             0.25            q95       0.100000           NaN      0.100000       0.708333           NaN 0.769547
machine_type_pooled medoid             0.25            q99       0.020000           NaN      0.020000       0.473485           NaN 0.631313
machine_type_pooled medoid             0.25           q995       0.011429           NaN      0.011429       0.405303           NaN 0.570667
```

## Worst Cases

```
         bank_setup policy  retention_ratio threshold_rule worst_fpr_machine_type worst_fpr_machine_id  worst_test_fpr  corresponding_test_tpr  corresponding_f1
        id_specific   full             1.00 mean_plus_3std                 ToyCar                id_01        0.008571                0.431818          0.598425
        id_specific   full             1.00            q95                 ToyCar                id_01        0.065714                0.689394          0.776119
        id_specific   full             1.00            q99                 ToyCar                id_01        0.011429                0.503788          0.663342
        id_specific   full             1.00           q995                 ToyCar                id_01        0.005714                0.363636          0.530387
        id_specific hybrid             0.25 mean_plus_3std                 ToyCar                id_01        0.008571                0.431818          0.598425
        id_specific hybrid             0.25            q95                 ToyCar                id_01        0.068571                0.708333          0.787368
        id_specific hybrid             0.25            q99                 ToyCar                id_01        0.008571                0.511364          0.671642
        id_specific hybrid             0.25           q995                 ToyCar                id_01        0.008571                0.416667          0.583554
        id_specific medoid             0.25 mean_plus_3std                 ToyCar                id_01        0.005714                0.412879          0.581333
        id_specific medoid             0.25            q95                 ToyCar                id_01        0.065714                0.670455          0.762931
        id_specific medoid             0.25            q99                 ToyCar                id_01        0.008571                0.481061          0.644670
        id_specific medoid             0.25           q995                 ToyCar                id_01        0.005714                0.412879          0.581333
   leave_one_id_out   full             1.00 mean_plus_3std                 ToyCar                id_01        0.331429                0.818182          0.724832
   leave_one_id_out   full             1.00            q95                 ToyCar                id_01        0.802857                0.958333          0.634085
   leave_one_id_out   full             1.00            q99                 ToyCar                id_01        0.560000                0.886364          0.674352
   leave_one_id_out   full             1.00           q995                 ToyCar                id_01        0.451429                0.844697          0.691473
   leave_one_id_out hybrid             0.25 mean_plus_3std                 ToyCar                id_01        0.040000                0.500000          0.643902
   leave_one_id_out hybrid             0.25            q95                 ToyCar                id_01        0.500000                0.852273          0.677711
   leave_one_id_out hybrid             0.25            q99                 ToyCar                id_01        0.200000                0.734848          0.734848
   leave_one_id_out hybrid             0.25           q995                 ToyCar                id_01        0.085714                0.617424          0.713348
   leave_one_id_out medoid             0.25 mean_plus_3std                 ToyCar                id_01        0.042857                0.443182          0.590909
   leave_one_id_out medoid             0.25            q95                 ToyCar                id_01        0.451429                0.840909          0.689441
   leave_one_id_out medoid             0.25            q99                 ToyCar                id_01        0.100000                0.636364          0.719486
   leave_one_id_out medoid             0.25           q995                 ToyCar                id_01        0.042857                0.443182          0.590909
machine_type_pooled   full             1.00 mean_plus_3std                 ToyCar                id_01        0.074286                0.681818          0.765957
machine_type_pooled   full             1.00            q95                 ToyCar                id_01        0.342857                0.939394          0.784810
machine_type_pooled   full             1.00            q99                 ToyCar                id_01        0.125714                0.814394          0.822180
machine_type_pooled   full             1.00           q995                 ToyCar                id_01        0.068571                0.655303          0.750542
machine_type_pooled hybrid             0.25 mean_plus_3std                 ToyCar                id_01        0.005714                0.352273          0.518106
machine_type_pooled hybrid             0.25            q95                 ToyCar                id_01        0.100000                0.734848          0.787018
machine_type_pooled hybrid             0.25            q99                 ToyCar                id_01        0.017143                0.511364          0.666667
machine_type_pooled hybrid             0.25           q995                 ToyCar                id_01        0.008571                0.431818          0.598425
machine_type_pooled medoid             0.25 mean_plus_3std                 ToyCar                id_01        0.002857                0.337121          0.502825
machine_type_pooled medoid             0.25            q95                 ToyCar                id_01        0.100000                0.708333          0.769547
machine_type_pooled medoid             0.25            q99                 ToyCar                id_01        0.020000                0.473485          0.631313
machine_type_pooled medoid             0.25           q995                 ToyCar                id_01        0.011429                0.405303          0.570667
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