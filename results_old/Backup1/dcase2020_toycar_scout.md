# DCASE2020 ToyCar Scout

- Requested root: `..\data\dcase2020`
- Resolved roots: `C:\Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2, C:\Users\lupi2\Desktop\masterarbeit\code\downloads\2020\eval_data_train_ToyCar`
- Root resolution: `fallback_missing_requested:C:\Users\lupi2\Desktop\masterarbeit\code\data\dcase2020`
- ToyCar train normal files: 6533
- ToyCar test normal files: 2150
- ToyCar test anomaly files: 1854
- Train anomaly-labelled files found: 0
- Machine IDs / sections found: id_01, id_02, id_03, id_04, id_05, id_06, id_07
- Sample rates: [16000]
- Clip durations: [10.687, 10.921, 10.927, 11.0]
- Label sources: {'filename': 8992, 'metadata': 1545}

## File Path Patterns
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\eval_data\ToyCar\test\id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\train_data\ToyCar\test\anomaly_id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\train_data\ToyCar\test\normal_id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\train_data\ToyCar\train\normal_id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\downloads\2020\eval_data_train_ToyCar\ToyCar\train\normal_id_##_########.wav`

## Sanity Checks
- PASS: training split contains only normal clips.
- PASS: test split contains normal and anomaly clips.
- PASS: each ToyCar ID has train normals and labelled test clips.

## Counts By ID

```
machine_id split   label  count
     id_01  test anomaly    264
     id_01  test  normal    350
     id_01 train  normal   1000
     id_02  test anomaly    265
     id_02  test  normal    350
     id_02 train  normal   1000
     id_03  test anomaly    265
     id_03  test  normal    350
     id_03 train  normal   1000
     id_04  test anomaly    265
     id_04  test  normal    350
     id_04 train  normal    533
     id_05  test anomaly    265
     id_05  test  normal    250
     id_05 train  normal   1000
     id_06  test anomaly    265
     id_06  test  normal    250
     id_06 train  normal   1000
     id_07  test anomaly    265
     id_07  test  normal    250
     id_07 train  normal   1000
```
