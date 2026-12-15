# 错误分析 (human300)


## lighting  (n=299, 32B 错 16 个, 错误率 5.4%)

混淆表 (行 = 人工, 列 = 32B):
```
32B     dark  normal
人工                  
dark      12      13
normal     3     271
```
最常见的错误: 人工 dark -> 32B normal: 13; 人工 normal -> 32B dark: 3
按地点:
```
               n   错误率
site                  
403 Fairmont  49  0.22
Autolab       50  0.04
BAIR          50  0.02
KAIST         50  0.02
TRI           50  0.02
Gates         50  0.00
```
32B 和 LoRA 给出同一个错误答案的: 9 个 (可能是人工标注有争议, 值得回看): [36597, 63220, 55858, 35412, 18604, 40507, 60380, 8975, 51722]

## table_appearance  (n=299, 32B 错 61 个, 错误率 20.4%)

混淆表 (行 = 人工, 列 = 32B):
```
32B          plain-dark  plain-light  textured
人工                                            
plain-dark           38            1         8
plain-light           7          123        21
textured              2           22        77
```
最常见的错误: 人工 textured -> 32B plain-light: 22; 人工 plain-light -> 32B textured: 21; 人工 plain-dark -> 32B textured: 8; 人工 plain-light -> 32B plain-dark: 7
按地点:
```
               n   错误率
site                  
Gates         50  0.32
BAIR          49  0.29
Autolab       50  0.24
403 Fairmont  50  0.24
KAIST         50  0.08
TRI           50  0.06
```
32B 和 LoRA 给出同一个错误答案的: 43 个 (可能是人工标注有争议, 值得回看): [45887, 10346, 49659, 65032, 55157, 61097, 9015, 2149, 39222, 59981, 15278, 30135, 57360, 13427, 66177]

## distractors  (n=294, 32B 错 92 个, 错误率 31.3%)

混淆表 (行 = 人工, 列 = 32B):
```
32B   few  many  some
人工                   
few    52     4    14
many    3    91    34
some   24    13    59
```
最常见的错误: 人工 many -> 32B some: 34; 人工 some -> 32B few: 24; 人工 few -> 32B some: 14; 人工 some -> 32B many: 13
按地点:
```
               n   错误率
site                  
KAIST         48  0.42
BAIR          49  0.41
403 Fairmont  49  0.39
TRI           49  0.27
Autolab       50  0.22
Gates         49  0.18
```
32B 和 LoRA 给出同一个错误答案的: 62 个 (可能是人工标注有争议, 值得回看): [42296, 62682, 18145, 21888, 71980, 48029, 36716, 55157, 28452, 50927, 39222, 8166, 14516, 22395, 32876]
