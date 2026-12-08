lighting (vlm_32b): {'normal': 2752, 'too_dark': 215}
table_appearance (vlm_32b): {'plain_light': 1431, 'plain_dark': 807, 'textured_or_patterned': 731}
distractors (vlm_32b): {'some': 1296, 'many': 1133, 'few': 557}
elevation (objective): {'typical': 2369, 'low': 431, 'high': 158}
reach (objective): {'middle': 1928, 'far': 412, 'near': 246}

## 新地点的候选缺口 (共检验 182 个期望 >= 5 的格子)
condition level task  task_n  observed  expected        q  ratio_site
elevation  high fold      96         0      5.13 0.066879         0.0

## 原数据的 7 个正式缺口, 在新地点上
                                              缺口    原归类 新地点 实际/期望  ratio      q  新地点也是缺口
                         open x high (elevation)    真缺口    5/7.69  0.650 0.6942    False
                       stack x few (distractors) 任务本身决定    3/2.42  1.237    NaN    False
press x textured_or_patterned (table_appearance)   地点造成  16/19.94  0.802 0.6473    False
close x textured_or_patterned (table_appearance)   地点造成  19/23.39  0.812 0.6345    False
                         turn x high (elevation)   地点造成    2/6.36  0.315 0.2414    False
                       hang x many (distractors)   证据不够  23/15.94  1.443 1.0000    False
                             press x far (reach)   证据不够   4/12.11  0.330 0.0636    False
