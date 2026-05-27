# encoder_comparison_efficientat

```
  machine                        variant     backend  layer_or_tap  oracle_ablation  source_count_used  hard_K_used  mix_Ks  knn_k  embedding_dim  num_memory_vectors      AUC     pAUC  Recall@1%FPR  Recall@5%FPR  Recall@10%FPR  FPR@90%Recall  FPR@95%Recall  score_gap  standardized_gap
 ToyDrone encoder_comparison_efficientat efficientat final_default             True                100           40       1      1           3840                 180 0.777167 0.706140      0.300000      0.460000       0.520000       0.733333       0.833333   0.419296          0.879550
ToyNscale encoder_comparison_efficientat efficientat final_default             True                100           40       1      1           3840                 178 0.898833 0.848246      0.690000      0.720000       0.740000       0.450000       0.550000   1.120370          1.284212
  ToyTank encoder_comparison_efficientat efficientat final_default             True                100           40       1      1           3840                 181 0.823500 0.782456      0.450000      0.590000       0.660000       0.783333       0.866667   0.444378          0.902864
   Vacuum encoder_comparison_efficientat efficientat final_default             True                100           40       1      1           3840                 179 0.888333 0.854386      0.600000      0.770000       0.800000       0.516667       0.683333   0.430051          1.225529
  bandsaw encoder_comparison_efficientat efficientat final_default             True                100           40       1      1           3840                 177 0.689655 0.662134      0.246575      0.369863       0.438356       0.781609       0.873563   0.642040          0.681502
  grinder encoder_comparison_efficientat efficientat final_default             True                100           40       1      1           3840                 169 0.743826 0.685430      0.385965      0.403509       0.421053       0.689320       0.854369   0.797816          0.907152
   shaker encoder_comparison_efficientat efficientat final_default             True                100           40       1      1           3840                 182 0.881272 0.820117      0.575758      0.686869       0.757576       0.491803       0.655738   1.192860          1.196554
```
