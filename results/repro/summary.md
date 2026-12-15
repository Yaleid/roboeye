# RoboEye: CPU reproduction of the gap analysis

Data: `/home/claude/roboeye/demo/data` (6000 clips). Rule: threshold 0.25, expected >= 5.0, BH alpha 0.05.

## 1. Candidate gaps, original 6 sites, VLM 32B labels

| task   | condition        | level                 |   observed |   expected |      q |   ratio_site | category              |
|:-------|:-----------------|:----------------------|-----------:|-----------:|-------:|-------------:|:----------------------|
| open   | elevation        | high                  |          1 |       11.4 | 0.0018 |         0.07 | not_explained_by_site |
| stack  | distractors      | few                   |          1 |        9.8 | 0.0032 |         0.11 | implied_by_task       |
| hang   | distractors      | many                  |          1 |        5.9 | 0.0613 |         0.31 | not_enough_evidence   |
| close  | table_appearance | textured_or_patterned |          4 |       23.2 | 0      |         0.42 | site_caused           |
| press  | table_appearance | textured_or_patterned |          5 |       28.4 | 0      |         0.25 | site_caused           |
| turn   | elevation        | high                  |          3 |       12.9 | 0.0097 |         0.29 | site_caused           |
| press  | reach            | far                   |          2 |        8.4 | 0.0613 |         0.21 | not_enough_evidence   |

## 2. Does the labeler change the gap list? (content conditions, original sites)

| Labeler | Content gaps | Shared with VLM 32B |
| --- | --- | --- |
| vlm_32b | 4 | 4 |
| lora_4b | 3 | 3 |
| clip_centered | 3 | 0 |

## 3. Original gaps at the 6 new sites (VLM 32B / metadata)

| task   | condition        | level                 |   ratio_original |   ratio_new | testable_new   | gap_new   |
|:-------|:-----------------|:----------------------|-----------------:|------------:|:---------------|:----------|
| stack  | distractors      | few                   |             0.1  |        1.24 | False          | False     |
| hang   | distractors      | many                  |             0.17 |        1.44 | True           | False     |
| open   | elevation        | high                  |             0.09 |        0.65 | True           | False     |
| turn   | elevation        | high                  |             0.23 |        0.31 | True           | False     |
| press  | reach            | far                   |             0.24 |        0.33 | True           | False     |
| close  | table_appearance | textured_or_patterned |             0.17 |        0.81 | True           | False     |
| press  | table_appearance | textured_or_patterned |             0.18 |        0.8  | True           | False     |

## 4. Merging the two datasets

- Gaps in A: 7; in B: 1; in both: 0
- Gaps of A filled after merging: 7 of 7
- Gaps in the merged data: 6: other x elevation=high, pour x elevation=high, press x elevation=high, pull x elevation=high, push x elevation=high, use x elevation=high

## 5. Agreement with human labels (clips present in the bundle; approximate)

| Condition | Labeler | n | kappa |
| --- | --- | --- | --- |
| lighting | vlm_32b | 259 | 0.60 |
| lighting | lora_4b | 260 | 0.68 |
| lighting | clip_centered | 260 | 0.23 |
| table_appearance | vlm_32b | 259 | 0.67 |
| table_appearance | lora_4b | 260 | 0.71 |
| table_appearance | clip_centered | 260 | 0.18 |
| distractors | vlm_32b | 256 | 0.48 |
| distractors | lora_4b | 257 | 0.45 |
| distractors | clip_centered | 257 | 0.14 |

Official values (all 300 clips, scene-bootstrap 95% CI): `results/human300/eval_human300.md`, also shown in the demo's Tool reliability tab. The bundle holds only clips with a parsed task, so n is smaller here and kappas differ slightly; the ranking (VLM >> CLIP on table and clutter) is the same.
