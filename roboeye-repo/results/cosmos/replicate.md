original: 片段 3000, 任务大类 17, 标签列 ['clip_centered', 'clip_raw', 'lora_4b', 'objective', 'vlm_32b', 'vlm_4b']
new: 片段 3000, 任务大类 16, 标签列 ['clip_centered', 'clip_raw', 'lora_4b', 'vlm_32b']

## 1. 与 32B 的一致率 (kappa / 准确率)
                                  acc           kappa         
batch                             new original    new original
method        field                                           
clip_centered distractors       0.386    0.420  0.115    0.137
              lighting          0.599    0.562  0.132    0.090
              table_appearance  0.322    0.419 -0.015    0.129
clip_raw      distractors       0.325    0.395  0.110    0.143
              lighting          0.927    0.946  0.363    0.268
              table_appearance  0.434    0.428  0.016    0.083
lora_4b       distractors       0.734    0.761  0.576    0.637
              lighting          0.947    0.977  0.673    0.777
              table_appearance  0.871    0.931  0.794    0.891
vlm_4b        distractors         NaN    0.552    NaN    0.344
              lighting            NaN    0.972    NaN    0.655
              table_appearance    NaN    0.862    NaN    0.781

## 2. 32B 标签的分布 (占比)
lighting:
                   original    new
vlm_32b__lighting                 
normal                0.952  0.928
too_dark              0.048  0.072
table_appearance:
                           original    new
vlm_32b__table_appearance                 
plain_dark                    0.196  0.272
plain_light                   0.453  0.482
textured_or_patterned         0.351  0.246
distractors:
                      original    new
vlm_32b__distractors                 
some                     0.391  0.434
many                     0.330  0.379
few                      0.280  0.187

## 3. 缺口矩阵: 各方法报出的候选缺口, 以及和 32B 的重合度
original | vlm_32b: 4 个缺口; 与 32B 重合 4 个 (Jaccard 1.00): [('distractors', 'few', 'stack'), ('distractors', 'many', 'hang'), ('table_appearance', 'textured_or_patterned', 'close'), ('table_appearance', 'textured_or_patterned', 'press')]
original | lora_4b: 3 个缺口; 与 32B 重合 3 个 (Jaccard 0.75): [('distractors', 'few', 'stack'), ('distractors', 'many', 'hang'), ('table_appearance', 'textured_or_patterned', 'close')]
original | clip_centered: 3 个缺口; 与 32B 重合 0 个 (Jaccard 0.00): [('distractors', 'some', 'pull'), ('table_appearance', 'plain_dark', 'hang'), ('table_appearance', 'textured_or_patterned', 'pull')]
new | vlm_32b: 0 个缺口; 与 32B 重合 0 个 (Jaccard nan): []
new | lora_4b: 1 个缺口; 与 32B 重合 0 个 (Jaccard 0.00): [('lighting', 'too_dark', 'use')]
new | clip_centered: 0 个缺口; 与 32B 重合 0 个 (Jaccard nan): []

## 4. 删除实验 (参照 32B, 删除 100%)
                                     mean           size         
batch                                 new original   new original
condition        thr  method                                     
distractors      0.25 clip_centered  0.15     0.10  20.0     20.0
                      clip_raw       0.15     0.05  20.0     20.0
                      instruction    0.10     0.05  20.0     20.0
                      lora_4b        0.20     0.25  20.0     20.0
                      vlm_4b          NaN     0.20   NaN     20.0
                 0.40 clip_centered  0.30     0.10  20.0     20.0
                      clip_raw       0.25     0.10  20.0     20.0
                      instruction    0.20     0.10  20.0     20.0
                      lora_4b        0.45     0.65  20.0     20.0
                      vlm_4b          NaN     0.35   NaN     20.0
lighting         0.25 clip_centered  0.00     0.00   7.0      3.0
                      clip_raw       0.00     0.00   7.0      3.0
                      instruction    0.00     0.00   7.0      3.0
                      lora_4b        0.00     0.00   7.0      3.0
                      vlm_4b          NaN     0.00   NaN      3.0
                 0.40 clip_centered  0.00     0.00   7.0      3.0
                      clip_raw       0.00     0.00   7.0      3.0
                      instruction    0.00     0.00   7.0      3.0
                      lora_4b        0.00     0.00   7.0      3.0
                      vlm_4b          NaN     0.33   NaN      3.0
table_appearance 0.25 clip_centered  0.00     0.05  20.0     19.0
                      clip_raw       0.00     0.00  20.0     19.0
                      instruction    0.00     0.00  20.0     19.0
                      lora_4b        0.65     0.79  20.0     19.0
                      vlm_4b          NaN     0.63   NaN     19.0
                 0.40 clip_centered  0.00     0.11  20.0     19.0
                      clip_raw       0.00     0.00  20.0     19.0
                      instruction    0.10     0.05  20.0     19.0
                      lora_4b        0.90     0.84  20.0     19.0
                      vlm_4b          NaN     0.79   NaN     19.0

## 5. 原数据的内容类缺口, 在新地点上的情况 (32B 标签)
       condition                 level  task 原: 实际/期望 新: 实际/期望  新: ratio  新地点也是缺口
table_appearance textured_or_patterned close  4/23.18 19/23.39     0.812    False
table_appearance textured_or_patterned press  5/28.45 16/19.94     0.802    False
     distractors                  many  hang   1/5.94 23/15.94     1.443    False
     distractors                   few stack   1/9.79   3/2.42     1.237    False
