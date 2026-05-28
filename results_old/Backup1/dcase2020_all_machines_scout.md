# DCASE2020 all machines Scout

- Requested root: `..\data\dcase2020`
- Resolved roots: `C:\Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2`
- Root resolution: `fallback_missing_requested:C:\Users\lupi2\Desktop\masterarbeit\code\data\dcase2020`
- Train normal files: 20119
- Test normal files: 7958
- Test anomaly files: 10013
- Train anomaly-labelled files found: 0
- Machine groups found: ToyCar/id_01, ToyCar/id_02, ToyCar/id_03, ToyCar/id_04, ToyCar/id_05, ToyCar/id_06, ToyCar/id_07, ToyConveyor/id_01, ToyConveyor/id_02, ToyConveyor/id_03, ToyConveyor/id_04, ToyConveyor/id_05, ToyConveyor/id_06, fan/id_00, fan/id_01, fan/id_02, fan/id_03, fan/id_04, fan/id_05, fan/id_06, pump/id_00, pump/id_01, pump/id_02, pump/id_03, pump/id_04, pump/id_05, pump/id_06, slider/id_00, slider/id_01, slider/id_02, slider/id_03, slider/id_04, slider/id_05, slider/id_06, valve/id_00, valve/id_01, valve/id_02, valve/id_03, valve/id_04, valve/id_05, valve/id_06
- Sample rates: [16000]
- Clip durations: [10.0, 11.0]
- Label sources: {'filename': 30987, 'metadata': 7103}

## File Path Patterns
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\eval_data\ToyCar\test\id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\eval_data\ToyConveyor\test\id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\eval_data\fan\test\id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\train_data\ToyCar\test\anomaly_id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\train_data\ToyCar\test\normal_id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\train_data\ToyCar\train\normal_id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\train_data\ToyConveyor\test\anomaly_id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\train_data\ToyConveyor\test\normal_id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\train_data\ToyConveyor\train\normal_id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\train_data\fan\test\anomaly_id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\train_data\fan\test\normal_id_##_########.wav`
- `Users\lupi2\Desktop\masterarbeit\code\database\dcase2020t2\train_data\fan\train\normal_id_##_########.wav`

## Sanity Checks
- WARNING: ToyCar/id_05 has no train normal clips.
- WARNING: ToyCar/id_06 has no train normal clips.
- WARNING: ToyCar/id_07 has no train normal clips.
- WARNING: ToyConveyor/id_04 has no train normal clips.
- WARNING: ToyConveyor/id_05 has no train normal clips.
- WARNING: ToyConveyor/id_06 has no train normal clips.
- WARNING: fan/id_01 has no train normal clips.
- WARNING: fan/id_03 has no train normal clips.
- WARNING: fan/id_05 has no train normal clips.
- WARNING: pump/id_01 has no train normal clips.
- WARNING: pump/id_03 has no train normal clips.
- WARNING: pump/id_05 has no train normal clips.
- WARNING: slider/id_01 has no train normal clips.
- WARNING: slider/id_03 has no train normal clips.
- WARNING: slider/id_05 has no train normal clips.
- WARNING: valve/id_01 has no train normal clips.
- WARNING: valve/id_03 has no train normal clips.
- WARNING: valve/id_05 has no train normal clips.

## Counts By ID

```
machine_type machine_id split   label  count
      ToyCar      id_01  test anomaly    264
      ToyCar      id_01  test  normal    350
      ToyCar      id_01 train  normal   1000
      ToyCar      id_02  test anomaly    265
      ToyCar      id_02  test  normal    350
      ToyCar      id_02 train  normal   1000
      ToyCar      id_03  test anomaly    265
      ToyCar      id_03  test  normal    350
      ToyCar      id_03 train  normal   1000
      ToyCar      id_04  test anomaly    265
      ToyCar      id_04  test  normal    350
      ToyCar      id_04 train  normal   1000
      ToyCar      id_05  test anomaly    265
      ToyCar      id_05  test  normal    250
      ToyCar      id_06  test anomaly    265
      ToyCar      id_06  test  normal    250
      ToyCar      id_07  test anomaly    265
      ToyCar      id_07  test  normal    250
 ToyConveyor      id_01  test anomaly    400
 ToyConveyor      id_01  test  normal    800
 ToyConveyor      id_01 train  normal   1000
 ToyConveyor      id_02  test anomaly    355
 ToyConveyor      id_02  test  normal    800
 ToyConveyor      id_02 train  normal   1000
 ToyConveyor      id_03  test anomaly    355
 ToyConveyor      id_03  test  normal    799
 ToyConveyor      id_03 train  normal   1000
 ToyConveyor      id_04  test anomaly    355
 ToyConveyor      id_04  test  normal    200
 ToyConveyor      id_05  test anomaly    355
 ToyConveyor      id_05  test  normal    200
 ToyConveyor      id_06  test anomaly    355
 ToyConveyor      id_06  test  normal    200
         fan      id_00  test anomaly    407
         fan      id_00  test  normal    100
         fan      id_00 train  normal    911
         fan      id_01  test anomaly    326
         fan      id_01  test  normal    100
         fan      id_02  test anomaly    359
         fan      id_02  test  normal    100
         fan      id_02 train  normal    916
         fan      id_03  test anomaly    358
         fan      id_03  test  normal    100
         fan      id_04  test anomaly    348
         fan      id_04  test  normal    100
         fan      id_04 train  normal    933
         fan      id_05  test anomaly    349
         fan      id_05  test  normal    109
         fan      id_06  test anomaly    361
         fan      id_06  test  normal    100
         fan      id_06 train  normal    915
        pump      id_00  test anomaly    143
        pump      id_00  test  normal    100
        pump      id_00 train  normal    906
        pump      id_01  test anomaly    116
        pump      id_01  test  normal    100
        pump      id_02  test anomaly    111
        pump      id_02  test  normal    100
        pump      id_02 train  normal    905
        pump      id_03  test anomaly    113
        pump      id_03  test  normal    100
        pump      id_04  test anomaly    100
        pump      id_04  test  normal    100
        pump      id_04 train  normal    602
        pump      id_05  test anomaly    248
        pump      id_05  test  normal    100
        pump      id_06  test anomaly    102
        pump      id_06  test  normal    100
        pump      id_06 train  normal    936
      slider      id_00  test anomaly    356
      slider      id_00  test  normal    100
      slider      id_00 train  normal    968
      slider      id_01  test anomaly    178
      slider      id_01  test  normal    100
      slider      id_02  test anomaly    267
      slider      id_02  test  normal    100
      slider      id_02 train  normal    968
      slider      id_03  test anomaly    178
      slider      id_03  test  normal    100
      slider      id_04  test anomaly    178
      slider      id_04  test  normal    100
      slider      id_04 train  normal    434
      slider      id_05  test anomaly    178
      slider      id_05  test  normal    100
      slider      id_06  test anomaly     89
      slider      id_06  test  normal    100
      slider      id_06 train  normal    434
       valve      id_00  test anomaly    119
       valve      id_00  test  normal    100
       valve      id_00 train  normal    891
       valve      id_01  test anomaly    120
       valve      id_01  test  normal    100
       valve      id_02  test anomaly    120
       valve      id_02  test  normal    100
       valve      id_02 train  normal    608
       valve      id_03  test anomaly    120
       valve      id_03  test  normal    100
       valve      id_04  test anomaly    120
       valve      id_04  test  normal    100
       valve      id_04 train  normal    900
       valve      id_05  test anomaly    400
       valve      id_05  test  normal    100
       valve      id_06  test anomaly    120
       valve      id_06  test  normal    100
       valve      id_06 train  normal    892
```
