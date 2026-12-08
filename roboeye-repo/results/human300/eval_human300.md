# human300 最终评估

人工标注 300 个片段。置信区间按场景整体抽样 (1000 次)。


## lighting

| system        | field    |   n |   n_scenes |   acc | acc_CI                                 |   kappa | kappa_CI                               |   bal_acc |   model_unclear | recall[normal]   | recall[too_dark]   |
|:--------------|:---------|----:|-----------:|------:|:---------------------------------------|--------:|:---------------------------------------|----------:|----------------:|:-----------------|:-------------------|
| 32B final     | lighting | 300 |        195 | 0.943 | (np.float64(0.913), np.float64(0.969)) |   0.557 | (np.float64(0.298), np.float64(0.747)) |     0.733 |           0.003 | 0.99 (275)       | 0.48 (25)          |
| 4B final      | lighting | 300 |        195 | 0.94  | (np.float64(0.908), np.float64(0.967)) |   0.52  | (np.float64(0.262), np.float64(0.701)) |     0.713 |           0     | 0.99 (275)       | 0.44 (25)          |
| 4B LoRA final | lighting | 300 |        195 | 0.953 | (np.float64(0.926), np.float64(0.979)) |   0.684 | (np.float64(0.481), np.float64(0.842)) |     0.829 |           0.003 | 0.98 (275)       | 0.68 (25)          |
| 32B v1 f4     | lighting | 299 |        195 | 0.95  | (np.float64(0.922), np.float64(0.974)) |   0.571 | (np.float64(0.285), np.float64(0.766)) |     0.718 |           0     | 1.00 (274)       | 0.44 (25)          |
| 8B v1 f4      | lighting | 300 |        195 | 0.923 | (np.float64(0.888), np.float64(0.956)) |   0.138 | (np.float64(0.0), np.float64(0.379))   |     0.54  |           0     | 1.00 (275)       | 0.08 (25)          |
| 4B v1 f4      | lighting | 300 |        195 | 0.943 | (np.float64(0.913), np.float64(0.972)) |   0.49  | (np.float64(0.205), np.float64(0.719)) |     0.678 |           0     | 1.00 (275)       | 0.36 (25)          |

## table_appearance

| system        | field            |   n |   n_scenes |   acc | acc_CI                                 |   kappa | kappa_CI                               |   bal_acc |   model_unclear | recall[plain_dark]   | recall[plain_light]   | recall[textured_or_patterned]   |
|:--------------|:-----------------|----:|-----------:|------:|:---------------------------------------|--------:|:---------------------------------------|----------:|----------------:|:---------------------|:----------------------|:--------------------------------|
| 32B final     | table_appearance | 299 |        195 | 0.796 | (np.float64(0.734), np.float64(0.848)) |   0.665 | (np.float64(0.565), np.float64(0.757)) |     0.795 |               0 | 0.81 (47)            | 0.81 (151)            | 0.76 (101)                      |
| 4B final      | table_appearance | 300 |        195 | 0.863 | (np.float64(0.818), np.float64(0.908)) |   0.775 | (np.float64(0.698), np.float64(0.844)) |     0.841 |               0 | 0.74 (47)            | 0.87 (152)            | 0.91 (101)                      |
| 4B LoRA final | table_appearance | 300 |        195 | 0.82  | (np.float64(0.766), np.float64(0.874)) |   0.707 | (np.float64(0.615), np.float64(0.784)) |     0.813 |               0 | 0.79 (47)            | 0.83 (152)            | 0.82 (101)                      |
| 32B v1 f4     | table_appearance | 299 |        195 | 0.796 | (np.float64(0.74), np.float64(0.849))  |   0.665 | (np.float64(0.566), np.float64(0.757)) |     0.795 |               0 | 0.81 (47)            | 0.81 (151)            | 0.76 (101)                      |
| 8B v1 f4      | table_appearance | 300 |        195 | 0.717 | (np.float64(0.648), np.float64(0.785)) |   0.533 | (np.float64(0.417), np.float64(0.64))  |     0.72  |               0 | 0.83 (47)            | 0.82 (152)            | 0.51 (101)                      |
| 4B v1 f4      | table_appearance | 300 |        195 | 0.863 | (np.float64(0.814), np.float64(0.906)) |   0.775 | (np.float64(0.699), np.float64(0.845)) |     0.841 |               0 | 0.74 (47)            | 0.87 (152)            | 0.91 (101)                      |

## distractors

| system        | field       |   n |   n_scenes |   acc | acc_CI                                 |   kappa | kappa_CI                               |   bal_acc |   model_unclear | recall[few]   | recall[many]   | recall[some]   |
|:--------------|:------------|----:|-----------:|------:|:---------------------------------------|--------:|:---------------------------------------|----------:|----------------:|:--------------|:---------------|:---------------|
| 32B final     | distractors | 294 |        194 | 0.687 | (np.float64(0.633), np.float64(0.741)) |   0.524 | (np.float64(0.437), np.float64(0.602)) |     0.689 |               0 | 0.74 (70)     | 0.71 (128)     | 0.61 (96)      |
| 4B final      | distractors | 295 |        194 | 0.502 | (np.float64(0.43), np.float64(0.572))  |   0.289 | (np.float64(0.2), np.float64(0.373))   |     0.557 |               0 | 0.96 (70)     | 0.38 (128)     | 0.33 (97)      |
| 4B LoRA final | distractors | 295 |        194 | 0.661 | (np.float64(0.603), np.float64(0.719)) |   0.48  | (np.float64(0.389), np.float64(0.574)) |     0.655 |               0 | 0.66 (70)     | 0.71 (128)     | 0.60 (97)      |
| 32B v1 f4     | distractors | 294 |        194 | 0.687 | (np.float64(0.634), np.float64(0.737)) |   0.524 | (np.float64(0.436), np.float64(0.605)) |     0.689 |               0 | 0.74 (70)     | 0.71 (128)     | 0.61 (96)      |
| 8B v1 f4      | distractors | 295 |        194 | 0.593 | (np.float64(0.532), np.float64(0.657)) |   0.401 | (np.float64(0.31), np.float64(0.486))  |     0.641 |               0 | 0.87 (70)     | 0.39 (128)     | 0.66 (97)      |
| 4B v1 f4      | distractors | 295 |        194 | 0.502 | (np.float64(0.436), np.float64(0.57))  |   0.289 | (np.float64(0.205), np.float64(0.373)) |     0.557 |               0 | 0.96 (70)     | 0.38 (128)     | 0.33 (97)      |

## target_placement

| system        | field            |   n |   n_scenes |   acc | acc_CI                                 |   kappa | kappa_CI                                |   bal_acc |   model_unclear | recall[elevated]   | recall[in_container]   | recall[on_surface]   |
|:--------------|:-----------------|----:|-----------:|------:|:---------------------------------------|--------:|:----------------------------------------|----------:|----------------:|:-------------------|:-----------------------|:---------------------|
| 32B final     | target_placement | 298 |        195 | 0.812 | (np.float64(0.758), np.float64(0.86))  |   0.26  | (np.float64(0.088), np.float64(0.415))  |     0.636 |           0.077 | 0.33 (6)           | 0.75 (12)              | 0.82 (280)           |
| 4B final      | target_placement | 299 |        195 | 0.843 | (np.float64(0.792), np.float64(0.892)) |   0.127 | (np.float64(-0.014), np.float64(0.277)) |     0.461 |           0.057 | 0.33 (6)           | 0.17 (12)              | 0.88 (281)           |
| 4B LoRA final | target_placement | 299 |        195 | 0.753 | (np.float64(0.694), np.float64(0.807)) |   0.177 | (np.float64(0.069), np.float64(0.287))  |     0.506 |           0.147 | 0.00 (6)           | 0.75 (12)              | 0.77 (281)           |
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
| True             | 32B final     | lighting         | 120 | 0.95  | (np.float64(0.907), np.float64(0.984)) |   0.477 |
| True             | 32B final     | table_appearance | 119 | 0.807 | (np.float64(0.712), np.float64(0.887)) |   0.67  |
| True             | 32B final     | distractors      | 117 | 0.735 | (np.float64(0.645), np.float64(0.814)) |   0.596 |
| True             | 32B final     | target_placement | 118 | 0.822 | (np.float64(0.743), np.float64(0.894)) |   0.349 |
| True             | 4B final      | lighting         | 120 | 0.958 | (np.float64(0.907), np.float64(0.992)) |   0.525 |
| True             | 4B final      | table_appearance | 120 | 0.9   | (np.float64(0.839), np.float64(0.954)) |   0.827 |
| True             | 4B final      | distractors      | 118 | 0.5   | (np.float64(0.383), np.float64(0.616)) |   0.285 |
| True             | 4B final      | target_placement | 119 | 0.849 | (np.float64(0.762), np.float64(0.92))  |   0.049 |
| True             | 4B LoRA final | lighting         | 120 | 0.983 | (np.float64(0.958), np.float64(1.0))   |   0.848 |
| True             | 4B LoRA final | table_appearance | 120 | 0.833 | (np.float64(0.745), np.float64(0.909)) |   0.717 |
| True             | 4B LoRA final | distractors      | 118 | 0.669 | (np.float64(0.571), np.float64(0.77))  |   0.495 |
| True             | 4B LoRA final | target_placement | 119 | 0.765 | (np.float64(0.678), np.float64(0.844)) |   0.242 |
| False            | 32B final     | lighting         | 180 | 0.939 | (np.float64(0.901), np.float64(0.971)) |   0.59  |
| False            | 32B final     | table_appearance | 180 | 0.789 | (np.float64(0.704), np.float64(0.86))  |   0.658 |
| False            | 32B final     | distractors      | 177 | 0.655 | (np.float64(0.58), np.float64(0.733))  |   0.476 |
| False            | 32B final     | target_placement | 180 | 0.806 | (np.float64(0.733), np.float64(0.868)) |   0.192 |
| False            | 4B final      | lighting         | 180 | 0.928 | (np.float64(0.885), np.float64(0.963)) |   0.515 |
| False            | 4B final      | table_appearance | 180 | 0.839 | (np.float64(0.773), np.float64(0.898)) |   0.739 |
| False            | 4B final      | distractors      | 177 | 0.503 | (np.float64(0.421), np.float64(0.583)) |   0.291 |
| False            | 4B final      | target_placement | 180 | 0.839 | (np.float64(0.768), np.float64(0.899)) |   0.171 |
| False            | 4B LoRA final | lighting         | 180 | 0.933 | (np.float64(0.888), np.float64(0.968)) |   0.612 |
| False            | 4B LoRA final | table_appearance | 180 | 0.811 | (np.float64(0.742), np.float64(0.875)) |   0.697 |
| False            | 4B LoRA final | distractors      | 177 | 0.655 | (np.float64(0.577), np.float64(0.724)) |   0.471 |
| False            | 4B LoRA final | target_placement | 180 | 0.744 | (np.float64(0.67), np.float64(0.812))  |   0.131 |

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
