# DCASE2020 Full kNN GenRep Baseline

- Backend: `beats_ft1`
- Layer: `4`
- Pooling: `temporal`
- Device: `cuda`
- Groups evaluated: 23
- Groups skipped: 18

## Overall

```
       variant      AUC    pAUC  Recall@0.1%FPR  Recall@0.5%FPR  Recall@1%FPR  Recall@5%FPR  Recall@10%FPR  FPR@80%Recall  FPR@90%Recall  FPR@95%Recall  score_gap  standardized_gap  num_train_normals_total  num_memory_vectors  num_test_clips
full_train_knn 0.799947 0.65295         0.13344        0.149578      0.214574      0.386055       0.469128       0.309186         0.4195       0.496053   1.502954            0.9928                874.73913           874.73913      472.521739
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