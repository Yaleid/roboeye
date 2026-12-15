# 帧数实验评估 (prompt v1)

## 主表

| model                     |   frames |    n |   valid |   s/clip |   gpu_s/clip |   in_tok |   dark_share | c_p10 dark|normal   |   light_AUC | elev_rho               | reach_rho              |   elev_place n |   place_AUC(z) | outcome_bacc         |   outcome_unclear |
|:--------------------------|---------:|-----:|--------:|---------:|-------------:|---------:|-------------:|:--------------------|------------:|:-----------------------|:-----------------------|---------------:|---------------:|:---------------------|------------------:|
| Qwen3-VL-32B-Instruct-FP8 |        1 | 3250 |  0.9978 |    0.598 |        1.196 |     1054 |        0.026 | 3.2 | 24.2          |       0.909 | 0.070 [0.02, 0.116]    | 0.055 [-0.041, 0.142]  |              5 |          0.633 | 0.500 [nan, nan]     |             0.998 |
| Qwen3-VL-32B-Instruct-FP8 |        2 | 3250 |  0.9966 |    0.656 |        1.313 |     1306 |        0.025 | 3.0 | 24.2          |       0.927 | 0.069 [0.015, 0.114]   | 0.027 [-0.013, 0.067]  |             64 |          0.862 | 0.503 [0.5, 0.508]   |             0.18  |
| Qwen3-VL-32B-Instruct-FP8 |        4 | 3250 |  0.9969 |    0.766 |        1.532 |     1750 |        0.022 | 3.0 | 24.2          |       0.926 | 0.066 [0.017, 0.114]   | 0.065 [0.023, 0.1]     |             67 |          0.865 | 0.507 [0.5, 0.518]   |             0.102 |
| Qwen3-VL-32B-Instruct-FP8 |        7 | 3250 |  0.9982 |    0.958 |        1.917 |     2416 |        0.023 | 3.2 | 24.2          |       0.93  | 0.057 [0.007, 0.104]   | 0.061 [0.025, 0.098]   |             87 |          0.87  | 0.512 [0.501, 0.525] |             0.106 |
| Qwen3-VL-4B-Instruct      |        1 | 3250 |  0.9994 |    0.155 |        0.155 |     1054 |        0.042 | 4.8 | 24.5          |       0.884 | 0.112 [0.076, 0.143]   | 0.058 [0.01, 0.107]    |             12 |          0.968 | nan [nan, nan]       |             0.998 |
| Qwen3-VL-4B-Instruct      |        2 | 3250 |  0.9988 |    0.182 |        0.182 |     1306 |        0.032 | 4.2 | 24.2          |       0.912 | 0.041 [-0.002, 0.078]  | 0.017 [-0.019, 0.054]  |             46 |          0.886 | 0.493 [0.481, 0.509] |             0.568 |
| Qwen3-VL-4B-Instruct      |        4 | 3250 |  0.9991 |    0.231 |        0.231 |     1750 |        0.028 | 4.1 | 24.2          |       0.912 | 0.045 [0.002, 0.085]   | 0.039 [0.004, 0.075]   |             50 |          0.897 | 0.524 [0.491, 0.56]  |             0.429 |
| Qwen3-VL-4B-Instruct      |        7 | 3250 |  0.9988 |    0.311 |        0.311 |     2416 |        0.024 | 3.6 | 24.2          |       0.925 | 0.058 [0.012, 0.093]   | 0.067 [0.034, 0.098]   |             59 |          0.912 | 0.508 [0.477, 0.547] |             0.361 |
| Qwen3-VL-8B-Instruct      |        1 | 3250 |  0.9994 |    0.245 |        0.245 |     1054 |        0.009 | 2.0 | 24.0          |       0.956 | 0.008 [-0.036, 0.058]  | 0.033 [-0.08, 0.132]   |              3 |        nan     | nan [nan, nan]       |             1     |
| Qwen3-VL-8B-Instruct      |        2 | 3250 |  0.9982 |    0.29  |        0.29  |     1306 |        0.007 | 2.0 | 24.0          |       0.964 | 0.007 [-0.041, 0.051]  | -0.029 [-0.066, 0.015] |             35 |          0.807 | 0.497 [0.47, 0.526]  |             0.375 |
| Qwen3-VL-8B-Instruct      |        4 | 3250 |  0.9991 |    0.373 |        0.373 |     1750 |        0.006 | 2.0 | 24.0          |       0.961 | -0.026 [-0.075, 0.024] | 0.004 [-0.036, 0.042]  |             59 |          0.888 | 0.537 [0.502, 0.567] |             0.151 |
| Qwen3-VL-8B-Instruct      |        7 | 3250 |  0.9991 |    0.508 |        0.508 |     2416 |        0.007 | 2.0 | 24.0          |       0.967 | -0.037 [-0.071, 0.008] | 0.037 [-0.005, 0.075]  |             67 |          0.875 | 0.579 [0.545, 0.619] |             0.11  |


## 客观指标尾部: 召回 / 精确

| model                     |   frames |   dark5% recall |   dark5% prec |   dark5% n_said |   high5% recall |   high5% prec |   high5% n_said |   low5% recall |   low5% prec |   low5% n_said |   far10% recall |   far10% prec |   far10% n_said |
|:--------------------------|---------:|----------------:|--------------:|----------------:|----------------:|--------------:|----------------:|---------------:|-------------:|---------------:|----------------:|--------------:|----------------:|
| Qwen3-VL-32B-Instruct-FP8 |        1 |           0.209 |         0.482 |              83 |           0.035 |         0.056 |             108 |          0     |      nan     |              0 |           0     |       nan     |               0 |
| Qwen3-VL-32B-Instruct-FP8 |        2 |           0.215 |         0.512 |              80 |           0.024 |         0.043 |              94 |          0     |      nan     |              0 |           0.003 |         0.111 |               9 |
| Qwen3-VL-32B-Instruct-FP8 |        4 |           0.189 |         0.514 |              70 |           0.047 |         0.083 |              96 |          0     |      nan     |              0 |           0.003 |         0.167 |               6 |
| Qwen3-VL-32B-Instruct-FP8 |        7 |           0.188 |         0.493 |              73 |           0.047 |         0.082 |              97 |          0     |      nan     |              0 |           0.003 |         0.2   |               5 |
| Qwen3-VL-4B-Instruct      |        1 |           0.262 |         0.365 |             137 |           0.035 |         0.545 |              11 |          0.012 |        0.056 |             36 |           0     |       nan     |               0 |
| Qwen3-VL-4B-Instruct      |        2 |           0.236 |         0.429 |             105 |           0.012 |         0.5   |               4 |          0     |        0     |              7 |           0     |       nan     |               0 |
| Qwen3-VL-4B-Instruct      |        4 |           0.199 |         0.422 |              90 |           0.024 |         0.667 |               6 |          0     |        0     |              4 |           0     |       nan     |               0 |
| Qwen3-VL-4B-Instruct      |        7 |           0.188 |         0.462 |              78 |           0.029 |         0.833 |               6 |          0     |        0     |              2 |           0     |       nan     |               0 |
| Qwen3-VL-8B-Instruct      |        1 |           0.089 |         0.567 |              30 |           0.041 |         0.241 |              29 |          0     |        0     |              3 |           0     |       nan     |               0 |
| Qwen3-VL-8B-Instruct      |        2 |           0.084 |         0.667 |              24 |           0.024 |         0.235 |              17 |          0     |        0     |              2 |           0     |       nan     |               0 |
| Qwen3-VL-8B-Instruct      |        4 |           0.068 |         0.619 |              21 |           0.018 |         0.188 |              16 |          0     |      nan     |              0 |           0     |         0     |               1 |
| Qwen3-VL-8B-Instruct      |        7 |           0.079 |         0.682 |              22 |           0     |         0     |               5 |          0     |      nan     |              0 |           0     |       nan     |               0 |


## 各字段 unclear 比例

|                                  |   camera_elevation |   distractors |   lighting |   outcome |   scene_type |   table_appearance |   target_placement |   target_reach |
|:---------------------------------|-------------------:|--------------:|-----------:|----------:|-------------:|-------------------:|-------------------:|---------------:|
| ('Qwen3-VL-32B-Instruct-FP8', 1) |                  0 |         0.002 |          0 |     0.998 |            0 |              0.005 |              0.833 |          0.874 |
| ('Qwen3-VL-32B-Instruct-FP8', 2) |                  0 |         0     |          0 |     0.18  |            0 |              0.001 |              0.132 |          0.136 |
| ('Qwen3-VL-32B-Instruct-FP8', 4) |                  0 |         0     |          0 |     0.102 |            0 |              0.001 |              0.071 |          0.071 |
| ('Qwen3-VL-32B-Instruct-FP8', 7) |                  0 |         0     |          0 |     0.106 |            0 |              0.001 |              0.059 |          0.059 |
| ('Qwen3-VL-4B-Instruct', 1)      |                  0 |         0     |          0 |     0.998 |            0 |              0.002 |              0.593 |          0.59  |
| ('Qwen3-VL-4B-Instruct', 2)      |                  0 |         0     |          0 |     0.568 |            0 |              0.002 |              0.121 |          0.116 |
| ('Qwen3-VL-4B-Instruct', 4)      |                  0 |         0     |          0 |     0.429 |            0 |              0.001 |              0.045 |          0.033 |
| ('Qwen3-VL-4B-Instruct', 7)      |                  0 |         0     |          0 |     0.361 |            0 |              0.002 |              0.031 |          0.024 |
| ('Qwen3-VL-8B-Instruct', 1)      |                  0 |         0.002 |          0 |     1     |            0 |              0     |              0.911 |          0.912 |
| ('Qwen3-VL-8B-Instruct', 2)      |                  0 |         0     |          0 |     0.375 |            0 |              0     |              0.181 |          0.18  |
| ('Qwen3-VL-8B-Instruct', 4)      |                  0 |         0     |          0 |     0.151 |            0 |              0     |              0.075 |          0.075 |
| ('Qwen3-VL-8B-Instruct', 7)      |                  0 |         0     |          0 |     0.11  |            0 |              0     |              0.066 |          0.064 |


## 静态字段与 4 帧结果的一致率 (同一模型)

| model                     |   frames |   lighting |   camera_elevation |   table_appearance |   scene_type |
|:--------------------------|---------:|-----------:|-------------------:|-------------------:|-------------:|
| Qwen3-VL-32B-Instruct-FP8 |        1 |      0.984 |              0.982 |              0.944 |        0.966 |
| Qwen3-VL-32B-Instruct-FP8 |        2 |      0.986 |              0.986 |              0.971 |        0.976 |
| Qwen3-VL-32B-Instruct-FP8 |        7 |      0.99  |              0.994 |              0.975 |        0.983 |
| Qwen3-VL-4B-Instruct      |        1 |      0.972 |              0.985 |              0.935 |        0.967 |
| Qwen3-VL-4B-Instruct      |        2 |      0.985 |              0.996 |              0.97  |        0.978 |
| Qwen3-VL-4B-Instruct      |        7 |      0.992 |              0.997 |              0.982 |        0.985 |
| Qwen3-VL-8B-Instruct      |        1 |      0.989 |              0.993 |              0.911 |        0.967 |
| Qwen3-VL-8B-Instruct      |        2 |      0.994 |              0.994 |              0.949 |        0.974 |
| Qwen3-VL-8B-Instruct      |        7 |      0.996 |              0.995 |              0.967 |        0.986 |


## 各字段分布 (max_share > 0.9 = 没有区分度)

| model                     |   frames | field            | dist                                                                        |   max_share |
|:--------------------------|---------:|:-----------------|:----------------------------------------------------------------------------|------------:|
| Qwen3-VL-32B-Instruct-FP8 |        1 | scene_type       | office_or_lab 0.73, kitchen 0.22, home_other 0.05                           |       0.729 |
| Qwen3-VL-32B-Instruct-FP8 |        1 | lighting         | normal 0.96, too_dark 0.03, too_bright_or_glare 0.01                        |       0.96  |
| Qwen3-VL-32B-Instruct-FP8 |        1 | camera_elevation | oblique 0.97, high_overhead 0.03                                            |       0.967 |
| Qwen3-VL-32B-Instruct-FP8 |        1 | table_appearance | plain_light 0.43, textured_or_patterned 0.36, plain_dark 0.20, unclear 0.00 |       0.434 |
| Qwen3-VL-32B-Instruct-FP8 |        1 | target_reach     | unclear 0.87, near_robot 0.08, middle 0.04                                  |       0.874 |
| Qwen3-VL-32B-Instruct-FP8 |        1 | target_placement | unclear 0.83, on_surface 0.15, in_container 0.02, elevated 0.00             |       0.833 |
| Qwen3-VL-32B-Instruct-FP8 |        1 | distractors      | many 0.54, some 0.30, few 0.16, unclear 0.00                                |       0.537 |
| Qwen3-VL-32B-Instruct-FP8 |        1 | outcome          | unclear 1.00, success 0.00                                                  |       0.998 |
| Qwen3-VL-32B-Instruct-FP8 |        2 | scene_type       | office_or_lab 0.71, kitchen 0.24, home_other 0.05                           |       0.705 |
| Qwen3-VL-32B-Instruct-FP8 |        2 | lighting         | normal 0.96, too_dark 0.02, too_bright_or_glare 0.02                        |       0.957 |
| Qwen3-VL-32B-Instruct-FP8 |        2 | camera_elevation | oblique 0.97, high_overhead 0.03                                            |       0.971 |
| Qwen3-VL-32B-Instruct-FP8 |        2 | table_appearance | plain_light 0.45, textured_or_patterned 0.35, plain_dark 0.19, unclear 0.00 |       0.454 |
| Qwen3-VL-32B-Instruct-FP8 |        2 | target_reach     | middle 0.44, near_robot 0.42, unclear 0.14, far_reach 0.00                  |       0.443 |
| Qwen3-VL-32B-Instruct-FP8 |        2 | target_placement | on_surface 0.77, unclear 0.13, in_container 0.08, elevated 0.02             |       0.772 |
| Qwen3-VL-32B-Instruct-FP8 |        2 | distractors      | many 0.37, some 0.36, few 0.26                                              |       0.374 |
| Qwen3-VL-32B-Instruct-FP8 |        2 | outcome          | success 0.82, unclear 0.18, failure 0.00                                    |       0.82  |
| Qwen3-VL-32B-Instruct-FP8 |        4 | scene_type       | office_or_lab 0.71, kitchen 0.24, home_other 0.05                           |       0.71  |
| Qwen3-VL-32B-Instruct-FP8 |        4 | lighting         | normal 0.96, too_dark 0.02, too_bright_or_glare 0.01                        |       0.964 |
| Qwen3-VL-32B-Instruct-FP8 |        4 | camera_elevation | oblique 0.97, high_overhead 0.03                                            |       0.97  |
| Qwen3-VL-32B-Instruct-FP8 |        4 | table_appearance | plain_light 0.45, textured_or_patterned 0.36, plain_dark 0.19, unclear 0.00 |       0.449 |
| Qwen3-VL-32B-Instruct-FP8 |        4 | target_reach     | middle 0.49, near_robot 0.44, unclear 0.07, far_reach 0.00                  |       0.485 |
| Qwen3-VL-32B-Instruct-FP8 |        4 | target_placement | on_surface 0.81, in_container 0.10, unclear 0.07, elevated 0.02             |       0.806 |
| Qwen3-VL-32B-Instruct-FP8 |        4 | distractors      | some 0.39, many 0.33, few 0.28                                              |       0.388 |
| Qwen3-VL-32B-Instruct-FP8 |        4 | outcome          | success 0.90, unclear 0.10, failure 0.00                                    |       0.897 |
| Qwen3-VL-32B-Instruct-FP8 |        7 | scene_type       | office_or_lab 0.71, kitchen 0.24, home_other 0.05                           |       0.708 |
| Qwen3-VL-32B-Instruct-FP8 |        7 | lighting         | normal 0.96, too_dark 0.02, too_bright_or_glare 0.01                        |       0.964 |
| Qwen3-VL-32B-Instruct-FP8 |        7 | camera_elevation | oblique 0.97, high_overhead 0.03                                            |       0.97  |
| Qwen3-VL-32B-Instruct-FP8 |        7 | table_appearance | plain_light 0.45, textured_or_patterned 0.36, plain_dark 0.19, unclear 0.00 |       0.453 |
| Qwen3-VL-32B-Instruct-FP8 |        7 | target_reach     | middle 0.50, near_robot 0.44, unclear 0.06, far_reach 0.00                  |       0.5   |
| Qwen3-VL-32B-Instruct-FP8 |        7 | target_placement | on_surface 0.80, in_container 0.11, unclear 0.06, elevated 0.03             |       0.801 |
| Qwen3-VL-32B-Instruct-FP8 |        7 | distractors      | some 0.40, many 0.32, few 0.29                                              |       0.397 |
| Qwen3-VL-32B-Instruct-FP8 |        7 | outcome          | success 0.89, unclear 0.11, failure 0.01                                    |       0.887 |
| Qwen3-VL-4B-Instruct      |        1 | scene_type       | office_or_lab 0.72, kitchen 0.20, home_other 0.07, other 0.00               |       0.724 |
| Qwen3-VL-4B-Instruct      |        1 | lighting         | normal 0.93, too_dark 0.04, too_bright_or_glare 0.03                        |       0.931 |
| Qwen3-VL-4B-Instruct      |        1 | camera_elevation | oblique 0.99, low_level 0.01, high_overhead 0.00                            |       0.986 |
| Qwen3-VL-4B-Instruct      |        1 | table_appearance | plain_light 0.45, textured_or_patterned 0.37, plain_dark 0.18, unclear 0.00 |       0.452 |
| Qwen3-VL-4B-Instruct      |        1 | target_reach     | unclear 0.59, near_robot 0.38, middle 0.03                                  |       0.59  |
| Qwen3-VL-4B-Instruct      |        1 | target_placement | unclear 0.59, on_surface 0.38, in_container 0.02, elevated 0.00             |       0.593 |
| Qwen3-VL-4B-Instruct      |        1 | distractors      | few 0.66, many 0.21, some 0.12                                              |       0.663 |
| Qwen3-VL-4B-Instruct      |        1 | outcome          | unclear 1.00, success 0.00                                                  |       0.998 |
| Qwen3-VL-4B-Instruct      |        2 | scene_type       | office_or_lab 0.74, kitchen 0.19, home_other 0.07                           |       0.738 |
| Qwen3-VL-4B-Instruct      |        2 | lighting         | normal 0.95, too_dark 0.03, too_bright_or_glare 0.02                        |       0.946 |
| Qwen3-VL-4B-Instruct      |        2 | camera_elevation | oblique 1.00, low_level 0.00, high_overhead 0.00                            |       0.997 |
| Qwen3-VL-4B-Instruct      |        2 | table_appearance | plain_light 0.44, textured_or_patterned 0.41, plain_dark 0.16, unclear 0.00 |       0.436 |
| Qwen3-VL-4B-Instruct      |        2 | target_reach     | near_robot 0.80, unclear 0.12, middle 0.08                                  |       0.802 |
| Qwen3-VL-4B-Instruct      |        2 | target_placement | on_surface 0.83, unclear 0.12, in_container 0.04, elevated 0.01             |       0.829 |
| Qwen3-VL-4B-Instruct      |        2 | distractors      | few 0.65, many 0.18, some 0.17                                              |       0.651 |
| Qwen3-VL-4B-Instruct      |        2 | outcome          | unclear 0.57, success 0.42, failure 0.01                                    |       0.568 |
| Qwen3-VL-4B-Instruct      |        4 | scene_type       | office_or_lab 0.74, kitchen 0.19, home_other 0.07                           |       0.736 |
| Qwen3-VL-4B-Instruct      |        4 | lighting         | normal 0.96, too_dark 0.03, too_bright_or_glare 0.02                        |       0.956 |
| Qwen3-VL-4B-Instruct      |        4 | camera_elevation | oblique 1.00, high_overhead 0.00, low_level 0.00                            |       0.997 |
| Qwen3-VL-4B-Instruct      |        4 | table_appearance | plain_light 0.42, textured_or_patterned 0.42, plain_dark 0.15, unclear 0.00 |       0.424 |
| Qwen3-VL-4B-Instruct      |        4 | target_reach     | near_robot 0.87, middle 0.10, unclear 0.03                                  |       0.868 |
| Qwen3-VL-4B-Instruct      |        4 | target_placement | on_surface 0.89, in_container 0.05, unclear 0.04, elevated 0.02             |       0.892 |
| Qwen3-VL-4B-Instruct      |        4 | distractors      | few 0.57, some 0.26, many 0.17                                              |       0.569 |
| Qwen3-VL-4B-Instruct      |        4 | outcome          | success 0.49, unclear 0.43, failure 0.08                                    |       0.495 |
| Qwen3-VL-4B-Instruct      |        7 | scene_type       | office_or_lab 0.74, kitchen 0.19, home_other 0.07                           |       0.736 |
| Qwen3-VL-4B-Instruct      |        7 | lighting         | normal 0.96, too_dark 0.02, too_bright_or_glare 0.01                        |       0.963 |
| Qwen3-VL-4B-Instruct      |        7 | camera_elevation | oblique 1.00, high_overhead 0.00, low_level 0.00                            |       0.998 |
| Qwen3-VL-4B-Instruct      |        7 | table_appearance | plain_light 0.43, textured_or_patterned 0.42, plain_dark 0.15, unclear 0.00 |       0.429 |
| Qwen3-VL-4B-Instruct      |        7 | target_reach     | near_robot 0.88, middle 0.10, unclear 0.02                                  |       0.88  |
| Qwen3-VL-4B-Instruct      |        7 | target_placement | on_surface 0.90, in_container 0.05, unclear 0.03, elevated 0.02             |       0.896 |
| Qwen3-VL-4B-Instruct      |        7 | distractors      | few 0.54, some 0.26, many 0.20                                              |       0.543 |
| Qwen3-VL-4B-Instruct      |        7 | outcome          | success 0.52, unclear 0.36, failure 0.12                                    |       0.523 |
| Qwen3-VL-8B-Instruct      |        1 | scene_type       | office_or_lab 0.77, kitchen 0.15, home_other 0.08                           |       0.771 |
| Qwen3-VL-8B-Instruct      |        1 | lighting         | normal 0.98, too_bright_or_glare 0.01, too_dark 0.01                        |       0.978 |
| Qwen3-VL-8B-Instruct      |        1 | camera_elevation | oblique 0.99, high_overhead 0.01, low_level 0.00                            |       0.99  |
| Qwen3-VL-8B-Instruct      |        1 | table_appearance | plain_light 0.51, textured_or_patterned 0.25, plain_dark 0.24               |       0.506 |
| Qwen3-VL-8B-Instruct      |        1 | target_reach     | unclear 0.91, near_robot 0.06, middle 0.02                                  |       0.912 |
| Qwen3-VL-8B-Instruct      |        1 | target_placement | unclear 0.91, on_surface 0.08, in_container 0.00, elevated 0.00             |       0.911 |
| Qwen3-VL-8B-Instruct      |        1 | distractors      | few 0.40, many 0.31, some 0.29, unclear 0.00                                |       0.397 |
| Qwen3-VL-8B-Instruct      |        1 | outcome          | unclear 1.00                                                                |       1     |
| Qwen3-VL-8B-Instruct      |        2 | scene_type       | office_or_lab 0.77, kitchen 0.15, home_other 0.08                           |       0.771 |
| Qwen3-VL-8B-Instruct      |        2 | lighting         | normal 0.98, too_bright_or_glare 0.01, too_dark 0.01                        |       0.984 |
| Qwen3-VL-8B-Instruct      |        2 | camera_elevation | oblique 0.99, high_overhead 0.01, low_level 0.00                            |       0.994 |
| Qwen3-VL-8B-Instruct      |        2 | table_appearance | plain_light 0.52, textured_or_patterned 0.25, plain_dark 0.23               |       0.522 |
| Qwen3-VL-8B-Instruct      |        2 | target_reach     | near_robot 0.77, unclear 0.18, middle 0.05                                  |       0.768 |
| Qwen3-VL-8B-Instruct      |        2 | target_placement | on_surface 0.75, unclear 0.18, in_container 0.06, elevated 0.01             |       0.746 |
| Qwen3-VL-8B-Instruct      |        2 | distractors      | few 0.42, some 0.38, many 0.21                                              |       0.417 |
| Qwen3-VL-8B-Instruct      |        2 | outcome          | success 0.54, unclear 0.38, failure 0.08                                    |       0.541 |
| Qwen3-VL-8B-Instruct      |        4 | scene_type       | office_or_lab 0.75, kitchen 0.17, home_other 0.08                           |       0.755 |
| Qwen3-VL-8B-Instruct      |        4 | lighting         | normal 0.99, too_dark 0.01, too_bright_or_glare 0.01                        |       0.988 |
| Qwen3-VL-8B-Instruct      |        4 | camera_elevation | oblique 1.00, high_overhead 0.00                                            |       0.995 |
| Qwen3-VL-8B-Instruct      |        4 | table_appearance | plain_light 0.53, textured_or_patterned 0.25, plain_dark 0.22               |       0.531 |
| Qwen3-VL-8B-Instruct      |        4 | target_reach     | near_robot 0.84, middle 0.08, unclear 0.08, far_reach 0.00                  |       0.843 |
| Qwen3-VL-8B-Instruct      |        4 | target_placement | on_surface 0.84, unclear 0.08, in_container 0.07, elevated 0.02             |       0.84  |
| Qwen3-VL-8B-Instruct      |        4 | distractors      | some 0.46, few 0.36, many 0.18                                              |       0.463 |
| Qwen3-VL-8B-Instruct      |        4 | outcome          | success 0.69, failure 0.16, unclear 0.15                                    |       0.694 |
| Qwen3-VL-8B-Instruct      |        7 | scene_type       | office_or_lab 0.75, kitchen 0.17, home_other 0.08                           |       0.748 |
| Qwen3-VL-8B-Instruct      |        7 | lighting         | normal 0.99, too_dark 0.01, too_bright_or_glare 0.00                        |       0.989 |
| Qwen3-VL-8B-Instruct      |        7 | camera_elevation | oblique 1.00, high_overhead 0.00                                            |       0.998 |
| Qwen3-VL-8B-Instruct      |        7 | table_appearance | plain_light 0.54, textured_or_patterned 0.25, plain_dark 0.21               |       0.538 |
| Qwen3-VL-8B-Instruct      |        7 | target_reach     | near_robot 0.86, middle 0.08, unclear 0.06                                  |       0.859 |
| Qwen3-VL-8B-Instruct      |        7 | target_placement | on_surface 0.84, in_container 0.07, unclear 0.07, elevated 0.02             |       0.84  |
| Qwen3-VL-8B-Instruct      |        7 | distractors      | some 0.49, few 0.34, many 0.17                                              |       0.485 |
| Qwen3-VL-8B-Instruct      |        7 | outcome          | success 0.71, failure 0.18, unclear 0.11                                    |       0.709 |
