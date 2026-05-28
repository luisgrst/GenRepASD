# encoder_comparison_yamnet

```
  machine                   variant backend layer_or_tap  oracle_ablation  source_count_used  hard_K_used  mix_Ks  knn_k  embedding_dim  num_memory_vectors      AUC     pAUC  Recall@1%FPR  Recall@5%FPR  Recall@10%FPR  FPR@90%Recall  FPR@95%Recall  score_gap  standardized_gap
 ToyDrone encoder_comparison_yamnet  yamnet   mean_frame             True                100           40       1      1           1024                 179 0.650667 0.629825      0.250000      0.310000       0.350000       0.800000       0.916667   0.280625          0.602915
ToyNscale encoder_comparison_yamnet  yamnet   mean_frame             True                100           40       1      1           1024                 179 0.803667 0.751754      0.480000      0.540000       0.610000       0.633333       0.766667   0.828704          0.987106
  ToyTank encoder_comparison_yamnet  yamnet   mean_frame             True                100           40       1      1           1024                 179 0.798833 0.728947      0.320000      0.510000       0.620000       0.700000       0.833333   0.406476          0.880217
   Vacuum encoder_comparison_yamnet  yamnet   mean_frame             True                100           40       1      1           1024                 176 0.780667 0.741228      0.440000      0.530000       0.570000       0.750000       0.766667   0.257082          0.939771
  bandsaw encoder_comparison_yamnet  yamnet   mean_frame             True                100           40       1      1           1024                 177 0.693592 0.679785      0.328767      0.424658       0.424658       0.816092       0.931034   0.621561          0.715105
  grinder encoder_comparison_yamnet  yamnet   mean_frame             True                100           40       1      1           1024                 170 0.784023 0.717165      0.385965      0.508772       0.561404       0.776699       0.912621   0.751527          1.020871
   shaker encoder_comparison_yamnet  yamnet   mean_frame             True                100           40       1      1           1024                 176 0.872330 0.867179      0.737374      0.747475       0.757576       0.590164       0.803279   1.101373          1.079769
```
