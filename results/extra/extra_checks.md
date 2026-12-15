# 补充检查

## 1. 光照: 同样误报率下的比较 (human300)
CLIP AUC = 0.924, 场景 bootstrap 95% 区间 (0.865, 0.967); n=300, 太暗 25
    VLM  VLM 召回  VLM 误报率  CLIP 同误报下召回  CLIP 误报率  VLM kappa  CLIP kappa
vlm_32b    0.48    0.011         0.28     0.011      0.573       0.370
 vlm_4b    0.44    0.015         0.44     0.015      0.520       0.520
lora_4b    0.68    0.018         0.44     0.018      0.700       0.504
(CLIP 的阈值是在这 300 个上直接选的, 对 CLIP 有利, 是它的上限)

## 2. 光照: VLM + CLIP 混合 (按场景分两半, 一半选参数一半测, 重复 50 次)
   base      rule  kappa  kappa_lo  kappa_hi  recall   fpr  vlm_share
lora_4b CLIP only  0.479     0.355     0.563    0.54 0.036      0.000
lora_4b        OR  0.650     0.562     0.692    0.68 0.033      1.000
lora_4b    SCREEN  0.640     0.591     0.657    0.60 0.015      0.197
lora_4b  VLM only  0.700     0.700     0.700    0.68 0.018      1.000
vlm_32b CLIP only  0.479     0.355     0.563    0.54 0.036      0.000
vlm_32b        OR  0.535     0.460     0.593    0.60 0.038      1.000
vlm_32b    SCREEN  0.571     0.532     0.571    0.44 0.004      0.195
vlm_32b  VLM only  0.573     0.573     0.573    0.48 0.011      1.000
(vlm_share = 需要 VLM 判光照的片段比例; SCREEN 的意义是省掉这部分调用)

## 3. 反向参照的删除实验 (删除 100%; thr = 0.25 / 0.4)
reference                            ref_clip_centered  ref_lora_4b  ref_vlm_32b
condition        thr  method                                                    
distractors      0.25 clip_centered                NaN         0.10         0.10
                      clip_raw                    0.20         0.10         0.05
                      instruction                 0.10         0.00         0.05
                      lora_4b                     0.10          NaN         0.25
                      vlm_32b                     0.10         0.15          NaN
                      vlm_4b                      0.00         0.40         0.20
                 0.40 clip_centered                NaN         0.15         0.10
                      clip_raw                    0.20         0.15         0.10
                      instruction                 0.10         0.05         0.10
                      lora_4b                     0.25          NaN         0.65
                      vlm_32b                     0.15         0.50          NaN
                      vlm_4b                      0.00         0.45         0.35
table_appearance 0.25 clip_centered                NaN         0.05         0.05
                      clip_raw                    0.25         0.00         0.00
                      instruction                 0.00         0.05         0.00
                      lora_4b                     0.05          NaN         0.79
                      vlm_32b                     0.10         0.75          NaN
                      vlm_4b                      0.00         0.65         0.63
                 0.40 clip_centered                NaN         0.10         0.11
                      clip_raw                    0.50         0.00         0.00
                      instruction                 0.10         0.10         0.05
                      lora_4b                     0.15          NaN         0.84
                      vlm_32b                     0.10         0.85          NaN
                      vlm_4b                      0.05         0.75         0.79
(每一列: 用这个方法的标签当参照制造缺口; 每个格子: 行里的方法能找回的比例)

## 4. 正式缺口: p 值 (BH 校正) + 按地点分层的期望
       condition                 level  task  observed  expected       p     q  E_site  ratio_site 地点解释得了吗                                                        任务的地点构成
table_appearance textured_or_patterned press         5     28.45 8.1e-10 0.000   19.92       0.251       是            403 Fairmont 30, TRI 25, KAIST 14, BAIR 10, Gates 2
table_appearance textured_or_patterned close         4     23.18 2.8e-08 0.000    9.59       0.417       是                     KAIST 23, TRI 22, Gates 14, 403 Fairmont 7
       elevation                  high  open         1     11.45 7.6e-05 0.002   13.74       0.073       否 Gates 35, TRI 29, 403 Fairmont 19, KAIST 17, Autolab 5, BAIR 2
     distractors                   few stack         1      9.79 1.5e-04 0.003    9.28       0.108       否                      BAIR 16, 403 Fairmont 8, TRI 8, Autolab 3
       elevation                  high  turn         3     12.95 6.9e-04 0.010   10.41       0.288       是             KAIST 67, 403 Fairmont 28, Gates 14, BAIR 6, TRI 6
     distractors                  many  hang         1      5.94 7.3e-03 0.061    3.23       0.309       是                   KAIST 13, 403 Fairmont 2, Autolab 2, Gates 1
           reach                   far press         2      8.44 7.3e-03 0.061    9.30       0.215       否            403 Fairmont 30, TRI 25, KAIST 14, BAIR 10, Gates 2
(共检验 167 个期望 >= 5 的格子; q < 0.05 表示校正多重比较后仍显著)
缺口示例图: /scratch/ym3633/roboeye/results/extra/gap_*.jpg
