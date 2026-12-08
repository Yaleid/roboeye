# human300 最终评估

人工标注 300 个片段。置信区间按场景整体抽样 (1000 次)。


## lighting

| system        | field    |   n |   n_scenes |   acc | acc_CI                                 |   kappa | kappa_CI                               |   bal_acc |   model_unclear | recall[normal]   | recall[too_dark]   |
|:--------------|:---------|----:|-----------:|------:|:---------------------------------------|--------:|:---------------------------------------|----------:|----------------:|:-----------------|:-------------------|
| 32B final     | lighting | 300 |        195 | 0.943 | (np.float64(0.913), np.float64(0.969)) |   0.557 | (np.float64(0.298), np.float64(0.747)) |     0.733 |           0.003 | 0.99 (275)       | 0.48 (25)          |
| 4B final      | lighting | 300 |        195 | 0.94  | (np.float64(0.908), np.float64(0.967)) |   0.52  | (np.float64(0.262), np.float64(0.701)) |     0.713 |           0     | 0.99 (275)       | 0.44 (25)          |
| 4B LoRA final | lighting | 300 |        195 | 0.957 | (np.float64(0.931), np.float64(0.979)) |   0.688 | (np.float64(0.49), np.float64(0.848))  |     0.813 |           0     | 0.99 (275)       | 0.64 (25)          |
| 32B v1 f4     | lighting | 299 |        195 | 0.95  | (np.float64(0.922), np.float64(0.974)) |   0.571 | (np.float64(0.285), np.float64(0.766)) |     0.718 |           0     | 1.00 (274)       | 0.44 (25)          |
| 8B v1 f4      | lighting | 300 |        195 | 0.923 | (np.float64(0.888), np.float64(0.956)) |   0.138 | (np.float64(0.0), np.float64(0.379))   |     0.54  |           0     | 1.00 (275)       | 0.08 (25)          |
| 4B v1 f4      | lighting | 300 |        195 | 0.943 | (np.float64(0.913), np.float64(0.972)) |   0.49  | (np.float64(0.205), np.float64(0.719)) |     0.678 |           0     | 1.00 (275)       | 0.36 (25)          |

## table_appearance

| system        | field            |   n |   n_scenes |   acc | acc_CI                                 |   kappa | kappa_CI                               |   bal_acc |   model_unclear | recall[plain_dark]   | recall[plain_light]   | recall[textured_or_patterned]   |
|:--------------|:-----------------|----:|-----------:|------:|:---------------------------------------|--------:|:---------------------------------------|----------:|----------------:|:---------------------|:----------------------|:--------------------------------|
| 32B final     | table_appearance | 299 |        195 | 0.796 | (np.float64(0.734), np.float64(0.848)) |   0.665 | (np.float64(0.565), np.float64(0.757)) |     0.795 |               0 | 0.81 (47)            | 0.81 (151)            | 0.76 (101)                      |
| 4B final      | table_appearance | 300 |        195 | 0.863 | (np.float64(0.818), np.float64(0.908)) |   0.775 | (np.float64(0.698), np.float64(0.844)) |     0.841 |               0 | 0.74 (47)            | 0.87 (152)            | 0.91 (101)                      |
| 4B LoRA final | table_appearance | 300 |        195 | 0.803 | (np.float64(0.748), np.float64(0.855)) |   0.679 | (np.float64(0.584), np.float64(0.76))  |     0.801 |               0 | 0.81 (47)            | 0.82 (152)            | 0.77 (101)                      |
| 32B v1 f4     | table_appearance | 299 |        195 | 0.796 | (np.float64(0.74), np.float64(0.849))  |   0.665 | (np.float64(0.566), np.float64(0.757)) |     0.795 |               0 | 0.81 (47)            | 0.81 (151)            | 0.76 (101)                      |
| 8B v1 f4      | table_appearance | 300 |        195 | 0.717 | (np.float64(0.648), np.float64(0.785)) |   0.533 | (np.float64(0.417), np.float64(0.64))  |     0.72  |               0 | 0.83 (47)            | 0.82 (152)            | 0.51 (101)                      |
| 4B v1 f4      | table_appearance | 300 |        195 | 0.863 | (np.float64(0.814), np.float64(0.906)) |   0.775 | (np.float64(0.699), np.float64(0.845)) |     0.841 |               0 | 0.74 (47)            | 0.87 (152)            | 0.91 (101)                      |

## distractors

| system        | field       |   n |   n_scenes |   acc | acc_CI                                 |   kappa | kappa_CI                               |   bal_acc |   model_unclear | recall[few]   | recall[many]   | recall[some]   |
|:--------------|:------------|----:|-----------:|------:|:---------------------------------------|--------:|:---------------------------------------|----------:|----------------:|:--------------|:---------------|:---------------|
| 32B final     | distractors | 294 |        194 | 0.687 | (np.float64(0.633), np.float64(0.741)) |   0.524 | (np.float64(0.437), np.float64(0.602)) |     0.689 |               0 | 0.74 (70)     | 0.71 (128)     | 0.61 (96)      |
| 4B final      | distractors | 295 |        194 | 0.502 | (np.float64(0.43), np.float64(0.572))  |   0.289 | (np.float64(0.2), np.float64(0.373))   |     0.557 |               0 | 0.96 (70)     | 0.38 (128)     | 0.33 (97)      |
| 4B LoRA final | distractors | 295 |        194 | 0.664 | (np.float64(0.606), np.float64(0.717)) |   0.485 | (np.float64(0.393), np.float64(0.57))  |     0.66  |               0 | 0.70 (70)     | 0.73 (128)     | 0.55 (97)      |
| 32B v1 f4     | distractors | 294 |        194 | 0.687 | (np.float64(0.634), np.float64(0.737)) |   0.524 | (np.float64(0.436), np.float64(0.605)) |     0.689 |               0 | 0.74 (70)     | 0.71 (128)     | 0.61 (96)      |
| 8B v1 f4      | distractors | 295 |        194 | 0.593 | (np.float64(0.532), np.float64(0.657)) |   0.401 | (np.float64(0.31), np.float64(0.486))  |     0.641 |               0 | 0.87 (70)     | 0.39 (128)     | 0.66 (97)      |
| 4B v1 f4      | distractors | 295 |        194 | 0.502 | (np.float64(0.436), np.float64(0.57))  |   0.289 | (np.float64(0.205), np.float64(0.373)) |     0.557 |               0 | 0.96 (70)     | 0.38 (128)     | 0.33 (97)      |

## target_placement

| system        | field            |   n |   n_scenes |   acc | acc_CI                                 |   kappa | kappa_CI                                |   bal_acc |   model_unclear | recall[elevated]   | recall[in_container]   | recall[on_surface]   |
|:--------------|:-----------------|----:|-----------:|------:|:---------------------------------------|--------:|:----------------------------------------|----------:|----------------:|:-------------------|:-----------------------|:---------------------|
| 32B final     | target_placement | 298 |        195 | 0.812 | (np.float64(0.758), np.float64(0.86))  |   0.26  | (np.float64(0.088), np.float64(0.415))  |     0.636 |           0.077 | 0.33 (6)           | 0.75 (12)              | 0.82 (280)           |
| 4B final      | target_placement | 299 |        195 | 0.843 | (np.float64(0.792), np.float64(0.892)) |   0.127 | (np.float64(-0.014), np.float64(0.277)) |     0.461 |           0.057 | 0.33 (6)           | 0.17 (12)              | 0.88 (281)           |
| 4B LoRA final | target_placement | 299 |        195 | 0.759 | (np.float64(0.707), np.float64(0.81))  |   0.207 | (np.float64(0.087), np.float64(0.312))  |     0.59  |           0.14  | 0.17 (6)           | 0.83 (12)              | 0.77 (281)           |
| 32B v1 f4     | target_placement | 298 |        195 | 0.812 | (np.float64(0.764), np.float64(0.861)) |   0.26  | (np.float64(0.085), np.float64(0.416))  |     0.636 |           0.077 | 0.33 (6)           | 0.75 (12)              | 0.82 (280)           |
| 8B v1 f4      | target_placement | 299 |        195 | 0.816 | (np.float64(0.765), np.float64(0.863)) |   0.179 | (np.float64(0.042), np.float64(0.322))  |     0.613 |           0.1   | 0.67 (6)           | 0.33 (12)              | 0.84 (281)           |
| 4B v1 f4      | target_placement | 299 |        195 | 0.843 | (np.float64(0.791), np.float64(0.89))  |   0.127 | (np.float64(-0.02), np.float64(0.279))  |     0.461 |           0.057 | 0.33 (6)           | 0.17 (12)              | 0.88 (281)           |

## 帧数补充验证 (准确率)

| model   | field            |     1 |     2 |     4 |     7 |
|:--------|:-----------------|------:|------:|------:|------:|
| 32B     | distractors      | 0.641 | 0.671 | 0.687 | 0.644 |
| 32B     | table_appearance | 0.803 | 0.783 | 0.796 | 0.787 |
| 32B     | target_placement | 0.144 | 0.716 | 0.812 | 0.816 |
| 4B      | distractors      | 0.444 | 0.473 | 0.502 | 0.529 |
| 4B      | table_appearance | 0.85  | 0.873 | 0.863 | 0.857 |
| 4B      | target_placement | 0.331 | 0.742 | 0.843 | 0.839 |
| 8B      | distractors      | 0.658 | 0.563 | 0.593 | 0.593 |
| 8B      | table_appearance | 0.72  | 0.715 | 0.717 | 0.73  |
| 8B      | target_placement | 0.087 | 0.717 | 0.816 | 0.826 |

## LoRA：按场景是否见过分开

| scene_in_train   | system        | field            |   n |   acc | acc_CI                                 |   kappa |
|:-----------------|:--------------|:-----------------|----:|------:|:---------------------------------------|--------:|
| True             | 32B final     | lighting         | 256 | 0.949 | (np.float64(0.921), np.float64(0.973)) |   0.556 |
| True             | 32B final     | table_appearance | 255 | 0.808 | (np.float64(0.742), np.float64(0.872)) |   0.677 |
| True             | 32B final     | distractors      | 252 | 0.694 | (np.float64(0.635), np.float64(0.749)) |   0.536 |
| True             | 32B final     | target_placement | 254 | 0.795 | (np.float64(0.738), np.float64(0.85))  |   0.236 |
| True             | 4B final      | lighting         | 256 | 0.949 | (np.float64(0.918), np.float64(0.974)) |   0.556 |
| True             | 4B final      | table_appearance | 256 | 0.879 | (np.float64(0.833), np.float64(0.923)) |   0.796 |
| True             | 4B final      | distractors      | 253 | 0.49  | (np.float64(0.417), np.float64(0.565)) |   0.272 |
| True             | 4B final      | target_placement | 255 | 0.835 | (np.float64(0.778), np.float64(0.89))  |   0.09  |
| True             | 4B LoRA final | lighting         | 256 | 0.957 | (np.float64(0.928), np.float64(0.982)) |   0.663 |
| True             | 4B LoRA final | table_appearance | 256 | 0.828 | (np.float64(0.768), np.float64(0.879)) |   0.71  |
| True             | 4B LoRA final | distractors      | 253 | 0.688 | (np.float64(0.63), np.float64(0.746))  |   0.522 |
| True             | 4B LoRA final | target_placement | 255 | 0.753 | (np.float64(0.698), np.float64(0.807)) |   0.224 |
| False            | 32B final     | lighting         |  44 | 0.909 | (np.float64(0.806), np.float64(0.981)) |   0.554 |
| False            | 32B final     | table_appearance |  44 | 0.727 | (np.float64(0.568), np.float64(0.867)) |   0.59  |
| False            | 32B final     | distractors      |  42 | 0.643 | (np.float64(0.477), np.float64(0.795)) |   0.447 |
| False            | 32B final     | target_placement |  44 | 0.909 | (np.float64(0.8), np.float64(0.98))    |   0.47  |
| False            | 4B final      | lighting         |  44 | 0.886 | (np.float64(0.781), np.float64(0.976)) |   0.382 |
| False            | 4B final      | table_appearance |  44 | 0.773 | (np.float64(0.632), np.float64(0.889)) |   0.656 |
| False            | 4B final      | distractors      |  42 | 0.571 | (np.float64(0.385), np.float64(0.738)) |   0.394 |
| False            | 4B final      | target_placement |  44 | 0.886 | (np.float64(0.795), np.float64(0.975)) |   0.341 |
| False            | 4B LoRA final | lighting         |  44 | 0.955 | (np.float64(0.875), np.float64(1.0))   |   0.774 |
| False            | 4B LoRA final | table_appearance |  44 | 0.659 | (np.float64(0.5), np.float64(0.807))   |   0.494 |
| False            | 4B LoRA final | distractors      |  42 | 0.524 | (np.float64(0.357), np.float64(0.683)) |   0.255 |
| False            | 4B LoRA final | target_placement |  44 | 0.795 | (np.float64(0.667), np.float64(0.902)) |   0.055 |

## 视角、远近：VLM 与元数据（全部 3250 个片段，场景 bootstrap）

| model   | field            |    n |   n_scenes |    rho | rho_CI_scene                            |
|:--------|:-----------------|-----:|-----------:|-------:|:----------------------------------------|
| 32B     | camera_elevation | 3240 |        432 |  0.066 | (np.float64(-0.099), np.float64(0.211)) |
| 32B     | target_reach     | 2711 |        412 |  0.065 | (np.float64(0.006), np.float64(0.12))   |
| 8B      | camera_elevation | 3247 |        432 | -0.026 | (np.float64(-0.089), np.float64(0.048)) |
| 8B      | target_reach     | 2696 |        414 |  0.004 | (np.float64(-0.038), np.float64(0.043)) |
| 4B      | camera_elevation | 3247 |        432 |  0.045 | (np.float64(-0.009), np.float64(0.088)) |
| 4B      | target_reach     | 2816 |        416 |  0.039 | (np.float64(-0.012), np.float64(0.089)) |

## 稳定性（重复运行一致率）

| run                                        |   n |   lighting |   table_appearance |   distractors |   target_placement |   camera_elevation |   target_reach |   outcome |
|:-------------------------------------------|----:|-----------:|-------------------:|--------------:|-------------------:|-------------------:|---------------:|----------:|
| Qwen3-VL-32B-Instruct-FP8__f4_rerun1.jsonl | 399 |      0.997 |              0.997 |         0.965 |              0.98  |                  1 |          0.957 |     0.972 |
| Qwen3-VL-4B-Instruct__f4_rerun1.jsonl      | 400 |      0.995 |              1     |         0.97  |              0.983 |                  1 |          0.975 |     0.955 |

## 人工标注分布

```
                       lighting  table_appearance  distractors  target_placement
normal                      275                 0            0                 0
too_dark                     25                 0            0                 0
plain_light                   0               152            0                 0
textured_or_patterned         0               101            0                 0
plain_dark                    0                47            0                 0
many                          0                 0          128                 0
some                          0                 0           97                 0
few                           0                 0           70                 0
unclear                       0                 0            5                 1
on_surface                    0                 0            0               281
in_container                  0                 0            0                12
elevated                      0                 0            0                 6
```
