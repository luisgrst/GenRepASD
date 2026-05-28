# Experiment Index

## baseline_beats_knn
Purpose: GenRep-style BEATs temporal pooled baseline with kNN domain-normalized scoring.
Main config: `configs/experiments/baseline_beats_knn.yaml`
Expected output: `results/refactor_check/baseline_beats_knn/metrics.csv`
Key previous result: baseline reference from legacy script.
Oracle/deployable: deployable.

## dcase2020_full_knn_genrep_baseline
Purpose: DCASE2020 single-domain GenRep baseline using all train normals per machine ID as the kNN memory bank.
Main config: `configs/experiments/dcase2020_full_knn_genrep_baseline.yaml`
Expected output: `results/refactor_check/dcase2020_full_knn_genrep_baseline/metrics.csv`
Key previous result: `full_train_knn` rows inside DCASE2020 hard-normal outputs.
Oracle/deployable: deployable.

## representation_audit
Purpose: BEATs layers 3-6 representation separability check with kNN and linear probe diagnostic.
Main config: `configs/experiments/representation_audit.yaml`
Expected output: `results/refactor_check/representation_audit/metrics.csv`
Key previous result: layer-wise grinder audit.
Oracle/deployable: diagnostic (includes supervised probe).

## hard_normal_oracle
Purpose: quantify hard-normal value and memory/accuracy tradeoff.
Main config: `configs/experiments/hard_normal_oracle.yaml`
Expected output: `results/refactor_check/hard_normal_oracle/metrics.csv`
Key previous result: hard-normal oracle scaling.
Oracle/deployable: oracle ablation.

## all_machines_best_refined
Purpose: compact refined default across all machines.
Main config: `configs/experiments/all_machines_best_refined.yaml`
Expected output: `results/refactor_check/all_machines_best_refined/metrics.csv`
Key previous result: refined layer-4 main table.
Oracle/deployable: oracle ablation.

## layer_sweep_refined
Purpose: BEATs layers 3-6 under refined setup.
Main config: `configs/experiments/layer_sweep_refined.yaml`
Expected output: `results/refactor_check/layer_sweep_refined/metrics.csv`
Key previous result: layer-4 best fixed default.
Oracle/deployable: oracle ablation.

## encoder_comparison
Purpose: BEATs vs YAMNet vs EfficientAT refined comparison.
Main config: `configs/experiments/encoder_comparison.yaml`
Expected output: `results/refactor_check/encoder_comparison/metrics.csv`
Key previous result: efficiency/accuracy backend table.
Oracle/deployable: oracle ablation.

## efficientat_tap_sweep
Purpose: EfficientAT tap comparison across selected tap IDs.
Main config: `configs/experiments/efficientat_tap_sweep.yaml`
Expected output: `results/refactor_check/efficientat_tap_sweep/metrics.csv`
Key previous result: middle_2 outperforming final-default.
Oracle/deployable: oracle ablation.
