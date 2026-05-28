# DCASE2020 ID-Specific vs Pooled Memory

- Groups evaluated: 23
- Groups skipped: 18
- Retention ratios: [0.1, 0.25, 1.0]
- Policies: ['full', 'medoid', 'hybrid', 'hard']
- Difficulty k: 5

## Full-Memory Score Direction

```
machine_type machine_id          bank_setup  mean_normal_score  mean_anomaly_score  score_separation      auc  pauc_0_1  score_direction_ok
      ToyCar      id_01         id_specific           3.201982            5.008194          1.806211 0.925693  0.802176                True
      ToyCar      id_01 machine_type_pooled           3.187538            4.589202          1.401665 0.919318  0.784803                True
      ToyCar      id_01    leave_one_id_out           3.838784            4.818985          0.980200 0.839816  0.748234                True
      ToyCar      id_02         id_specific           3.076955            5.013316          1.936361 0.960399  0.882537                True
      ToyCar      id_02 machine_type_pooled           3.076239            4.909925          1.833686 0.948518  0.858874                True
      ToyCar      id_02    leave_one_id_out           3.619530            5.147613          1.528083 0.869919  0.823578                True
      ToyCar      id_03         id_specific           3.281137            4.159504          0.878367 0.854329  0.713662                True
      ToyCar      id_03 machine_type_pooled           3.271438            3.999581          0.728143 0.822825  0.663328                True
      ToyCar      id_03    leave_one_id_out           3.831311            4.100610          0.269300 0.624776  0.551312                True
      ToyCar      id_04         id_specific           3.087149            4.975190          1.888041 0.989790  0.954377                True
      ToyCar      id_04 machine_type_pooled           3.084214            4.564802          1.480587 0.964776  0.880721                True
      ToyCar      id_04    leave_one_id_out           3.648072            4.585678          0.937607 0.878102  0.791460                True
 ToyConveyor      id_01         id_specific           3.122532            3.986022          0.863490 0.782758  0.650263                True
 ToyConveyor      id_01 machine_type_pooled           3.122531            3.986021          0.863490 0.782759  0.650263                True
 ToyConveyor      id_01    leave_one_id_out           7.278494            7.177485         -0.101008 0.436713  0.500214               False
 ToyConveyor      id_02         id_specific           3.216218            3.604999          0.388781 0.672864  0.558099                True
 ToyConveyor      id_02 machine_type_pooled           3.216216            3.604998          0.388782 0.672866  0.558099                True
 ToyConveyor      id_02    leave_one_id_out           7.248853            7.315641          0.066788 0.541585  0.519978                True
 ToyConveyor      id_03         id_specific           3.516106            4.361413          0.845307 0.821150  0.667167                True
 ToyConveyor      id_03 machine_type_pooled           3.516105            4.361412          0.845307 0.821141  0.667167                True
 ToyConveyor      id_03    leave_one_id_out           7.500655            7.530491          0.029836 0.523202  0.523092                True
         fan      id_00         id_specific           3.819993            4.347675          0.527682 0.628919  0.519203                True
         fan      id_00 machine_type_pooled           3.767462            4.247166          0.479704 0.628034  0.514677                True
         fan      id_00    leave_one_id_out           5.071533            5.443587          0.372054 0.605295  0.508082                True
         fan      id_02         id_specific           3.565805            5.208801          1.642996 0.859276  0.556077                True
         fan      id_02 machine_type_pooled           3.557594            4.729192          1.171598 0.811838  0.529248                True
         fan      id_02    leave_one_id_out           5.987537            5.495202         -0.492335 0.409387  0.497874               False
         fan      id_04         id_specific           3.742058            4.509047          0.766989 0.726983  0.505596                True
         fan      id_04 machine_type_pooled           3.681479            4.423947          0.742468 0.730690  0.501815                True
         fan      id_04    leave_one_id_out           5.161400            5.359863          0.198463 0.559483  0.512250                True
         fan      id_06         id_specific           3.646663            6.745993          3.099330 0.942715  0.779268                True
         fan      id_06 machine_type_pooled           3.643570            4.554079          0.910509 0.720776  0.532439                True
         fan      id_06    leave_one_id_out           7.293553            5.475177         -1.818376 0.270083  0.518735               False
        pump      id_00         id_specific           4.544712            5.928220          1.383509 0.753497  0.542510                True
        pump      id_00 machine_type_pooled           4.490198            5.723468          1.233270 0.737902  0.545455                True
        pump      id_00    leave_one_id_out           5.797966            6.593279          0.795312 0.654965  0.546927                True
        pump      id_02         id_specific           4.145353            6.285242          2.139888 0.846486  0.707444                True
        pump      id_02 machine_type_pooled           4.143831            6.283166          2.139335 0.846667  0.707444                True
        pump      id_02    leave_one_id_out           6.333466            8.226456          1.892990 0.833153  0.606449                True
        pump      id_04         id_specific           5.341769            9.800045          4.458276 0.989900  0.955263                True
        pump      id_04 machine_type_pooled           5.341772            8.407773          3.066001 0.936600  0.777895                True
        pump      id_04    leave_one_id_out           9.750980            8.553864         -1.197116 0.266300  0.474737               False
        pump      id_06         id_specific           4.444098            6.267821          1.823723 0.810588  0.635707                True
        pump      id_06 machine_type_pooled           4.396032            5.876060          1.480028 0.804902  0.592879                True
        pump      id_06    leave_one_id_out           6.283046            6.536675          0.253629 0.574804  0.493808                True
      slider      id_00         id_specific           4.158957            8.236916          4.077959 0.947416  0.740982                True
      slider      id_00 machine_type_pooled           4.004622            7.696350          3.691728 0.955506  0.798936                True
      slider      id_00    leave_one_id_out           4.865198            7.738044          2.872846 0.941180  0.766263                True
      slider      id_02         id_specific           4.109397            6.810902          2.701505 0.873258  0.768185                True
      slider      id_02 machine_type_pooled           4.055664            6.623979          2.568315 0.860749  0.754583                True
      slider      id_02    leave_one_id_out           5.511475            6.803329          1.291855 0.713820  0.620540                True
      slider      id_04         id_specific           3.755690            5.262218          1.506527 0.866011  0.580721                True
      slider      id_04 machine_type_pooled           3.709818            5.201062          1.491244 0.869270  0.590183                True
      slider      id_04    leave_one_id_out           5.937999            6.220862          0.282863 0.578820  0.544352                True
      slider      id_06         id_specific           4.337516            4.860125          0.522609 0.667921  0.495565                True
      slider      id_06 machine_type_pooled           4.165696            4.737210          0.571514 0.685843  0.492608                True
      slider      id_06    leave_one_id_out           5.404936            5.451947          0.047011 0.539663  0.489651                True
       valve      id_00         id_specific           3.791770            4.257173          0.465403 0.628992  0.523220                True
       valve      id_00 machine_type_pooled           3.572299            3.928373          0.356073 0.614034  0.518797                True
       valve      id_00    leave_one_id_out           3.850945            4.116601          0.265655 0.569580  0.519239                True
       valve      id_02         id_specific           3.968037            4.328257          0.360219 0.623167  0.499123                True
       valve      id_02 machine_type_pooled           3.588641            3.742033          0.153392 0.585833  0.493860                True
       valve      id_02    leave_one_id_out           3.818810            3.814435         -0.004375 0.527917  0.492544               False
       valve      id_04         id_specific           3.859247            4.366457          0.507210 0.671083  0.496053                True
       valve      id_04 machine_type_pooled           3.671919            4.037621          0.365702 0.645417  0.489912                True
       valve      id_04    leave_one_id_out           4.240634            4.258729          0.018095 0.511500  0.496053                True
       valve      id_06         id_specific           4.147425            4.124978         -0.022447 0.555583  0.484649               False
       valve      id_06 machine_type_pooled           3.945060            3.798241         -0.146819 0.522250  0.483772               False
       valve      id_06    leave_one_id_out           4.560605            4.101989         -0.458616 0.379167  0.486842               False
```

## Mismatch Penalty

```
machine_type policy  retention_ratio  id_specific_pauc  pooled_pauc  leave_one_id_out_pauc  pooled_minus_id_specific  leave_one_out_minus_id_specific
      ToyCar   full             1.00          0.838188     0.796931               0.728646                 -0.041256                        -0.109542
      ToyCar   hard             0.10          0.737246     0.707924               0.697300                 -0.029322                        -0.039945
      ToyCar   hard             0.25          0.817420     0.747754               0.729479                 -0.069666                        -0.087941
      ToyCar   hard             1.00          0.838188     0.796931               0.728646                 -0.041256                        -0.109542
      ToyCar hybrid             0.10          0.830086     0.792148               0.718936                 -0.037938                        -0.111150
      ToyCar hybrid             0.25          0.830727     0.802037               0.720152                 -0.028690                        -0.110575
      ToyCar hybrid             1.00          0.838188     0.796931               0.728646                 -0.041256                        -0.109542
      ToyCar medoid             0.10          0.825558     0.795695               0.708893                 -0.029864                        -0.116665
      ToyCar medoid             0.25          0.822546     0.796600               0.709956                 -0.025946                        -0.112590
      ToyCar medoid             1.00          0.838188     0.796931               0.728646                 -0.041256                        -0.109542
 ToyConveyor   full             1.00          0.625176     0.625176               0.514428                  0.000000                        -0.110749
 ToyConveyor   hard             0.10          0.548705     0.549565               0.511471                  0.000859                        -0.037234
 ToyConveyor   hard             0.25          0.604971     0.593911               0.516757                 -0.011059                        -0.088214
 ToyConveyor   hard             1.00          0.625176     0.625176               0.514428                  0.000000                        -0.110749
 ToyConveyor hybrid             0.10          0.608352     0.594397               0.509686                 -0.013955                        -0.098667
 ToyConveyor hybrid             0.25          0.631515     0.619902               0.512488                 -0.011613                        -0.119027
 ToyConveyor hybrid             1.00          0.625176     0.625176               0.514428                  0.000000                        -0.110749
 ToyConveyor medoid             0.10          0.600325     0.583766               0.510009                 -0.016559                        -0.090316
 ToyConveyor medoid             0.25          0.606554     0.588372               0.510108                 -0.018183                        -0.096447
 ToyConveyor medoid             1.00          0.625176     0.625176               0.514428                  0.000000                        -0.110749
         fan   full             1.00          0.590036     0.519545               0.509235                 -0.070491                        -0.080801
         fan   hard             0.10          0.604604     0.525399               0.526727                 -0.079205                        -0.077877
         fan   hard             0.25          0.612314     0.547282               0.521605                 -0.065032                        -0.090709
         fan   hard             1.00          0.590036     0.519545               0.509235                 -0.070491                        -0.080801
         fan hybrid             0.10          0.575987     0.518694               0.506140                 -0.057293                        -0.069848
         fan hybrid             0.25          0.589682     0.517738               0.508298                 -0.071944                        -0.081384
         fan hybrid             1.00          0.590036     0.519545               0.509235                 -0.070491                        -0.080801
         fan medoid             0.10          0.576956     0.510697               0.506326                 -0.066259                        -0.070630
         fan medoid             0.25          0.583243     0.512243               0.506119                 -0.071000                        -0.077123
         fan medoid             1.00          0.590036     0.519545               0.509235                 -0.070491                        -0.080801
        pump   full             1.00          0.710231     0.655918               0.530480                 -0.054313                        -0.179751
        pump   hard             0.10          0.634281     0.631980               0.509603                 -0.002301                        -0.124678
        pump   hard             0.25          0.689984     0.636596               0.529185                 -0.053388                        -0.160799
        pump   hard             1.00          0.710231     0.655918               0.530480                 -0.054313                        -0.179751
        pump hybrid             0.10          0.657304     0.596769               0.525232                 -0.060535                        -0.132072
        pump hybrid             0.25          0.706526     0.620526               0.526512                 -0.086001                        -0.180014
        pump hybrid             1.00          0.710231     0.655918               0.530480                 -0.054313                        -0.179751
        pump medoid             0.10          0.655838     0.587337               0.526445                 -0.068501                        -0.129393
        pump medoid             0.25          0.696668     0.611916               0.523759                 -0.084752                        -0.172909
        pump medoid             1.00          0.710231     0.655918               0.530480                 -0.054313                        -0.179751
      slider   full             1.00          0.646363     0.659077               0.605202                  0.012714                        -0.041162
      slider   hard             0.10          0.545424     0.566627               0.529827                  0.021203                        -0.015597
      slider   hard             0.25          0.603132     0.644244               0.600643                  0.041112                        -0.002489
      slider   hard             1.00          0.646363     0.659077               0.605202                  0.012714                        -0.041162
      slider hybrid             0.10          0.621501     0.627994               0.584639                  0.006493                        -0.036862
      slider hybrid             0.25          0.636187     0.638417               0.598524                  0.002230                        -0.037663
      slider hybrid             1.00          0.646363     0.659077               0.605202                  0.012714                        -0.041162
      slider medoid             0.10          0.624088     0.620269               0.583038                 -0.003819                        -0.041051
      slider medoid             0.25          0.625530     0.618815               0.593978                 -0.006714                        -0.031552
      slider medoid             1.00          0.646363     0.659077               0.605202                  0.012714                        -0.041162
       valve   full             1.00          0.500761     0.496585               0.498669                 -0.004176                        -0.002092
       valve   hard             0.10          0.507013     0.498870               0.500612                 -0.008143                        -0.006401
       valve   hard             0.25          0.499631     0.501237               0.512674                  0.001606                         0.013043
       valve   hard             1.00          0.500761     0.496585               0.498669                 -0.004176                        -0.002092
       valve hybrid             0.10          0.506382     0.494717               0.495596                 -0.011665                        -0.010786
       valve hybrid             0.25          0.500117     0.495029               0.496471                 -0.005088                        -0.003646
       valve hybrid             1.00          0.500761     0.496585               0.498669                 -0.004176                        -0.002092
       valve medoid             0.10          0.506613     0.492082               0.496025                 -0.014531                        -0.010588
       valve medoid             0.25          0.503757     0.495699               0.495810                 -0.008058                        -0.007946
       valve medoid             1.00          0.500761     0.496585               0.498669                 -0.004176                        -0.002092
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