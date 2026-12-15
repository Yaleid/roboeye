# RoboEye 12/9 presentation：大纲和讲稿

- 按 12/8 新框架：10 页 + demo 页；slides 约 9.5 分钟，demo 约 4.5 分钟；讲稿里每页标了建议用时
- 数字来自 `docs/archive/results_summary_zh.md`（含 12/8 新增的 2b、3、9 节）和 `results/errors/errors.md`；图用 `results/figures_pre/` 的 12/8 版本
- `RoboEye_slides_1209.pptx` 每页是一张图片，讲稿在备注里
- 第 7 页的示例图是占位，等网站缺口矩阵截图（Yifei）

| # | 标题 | 用到的图 |
|---|---|---|
| 1 | RoboEye: finding the conditions a robot dataset never recorded | — |
| 2 | Robot datasets log the task, not the conditions | gap_elevation_high_open |
| 3 | Label every clip, count task × condition, explain the gaps | frames_preview (top 2 rows) |
| 4 | Pick the tool by the kind of condition | — |
| 5 | Content: VLM wins. Geometry: use metadata. | figA、杂物混淆矩阵（slide 上直接画的） |
| 6 | Tool choice decides which gaps you can find | figB |
| 7 | Seven candidate gaps, three explanations | gap_elevation_high_open, gap_table_appearance_textured_or_patterned_press |
| 8 | No original gap remains at the 6 new sites | figC (12/8) |
| 9 | A LoRA 4B matches 32B at a seventh of the cost | figD (12/8) |
| 10 | The right tool depends on the condition | — |
| 11 | RoboEye explorer | — |

## 讲稿（speaker notes）

### 1. RoboEye: finding the conditions a robot dataset never recorded

15 s. Introduce ourselves. One line: which tool you use to label conditions decides which gaps you can find.

### 2. Robot datasets log the task, not the conditions

45 s. An instruction says what was done, not the lighting, table, clutter or where the camera was. So a task can look well covered while some conditions are almost missing. Example from our DROID subset: “open” × high viewpoint has 1 clip, 11.5 expected. Say “in our subset”, not “nobody does this”.

### 3. Label every clip, count task × condition, explain the gaps

1 min. Three steps: give every clip condition labels; count each task × condition cell and flag cells far below expectation; explain why. The key is step 1: which tool. Main question: can VLM labels find condition gaps more reliably than CLIP? RQ(a), cheaper labeling, comes on slide 9. Data: 3,250 clips (3,000 with instructions), 6 sites, 432 scenes, frames at 5/35/65/95%; human300 blind labels; 3,000 clips from 6 new sites for replication.

### 4. Pick the tool by the kind of condition

45 s. Content needs scene understanding → VLM on 4 frames. Lighting is a separate VLM call. Geometry comes from camera extrinsics and robot state (next slide shows why). CLIP baseline (Lingwei): average CLIP embedding of 4 frames, 17 condition prompts × 3 phrasings, raw and mean-centered, fixed before seeing results.

### 5. Content: VLM wins. Geometry: use metadata.

1 min 15 s. Left: kappa vs. one blind annotator. Table: 32B 0.67, LoRA 0.71, CLIP 0.17. Clutter: 0.52 / 0.48 / 0.14. CLIP is near chance on content (balanced accuracy 0.41–0.45 vs 0.33), and CLIP-paper-style prompts don’t fix it. Lighting at the same false-alarm rate: 32B catches 48% of dark clips, CLIP 28%. Right: 32B errors on clutter are mostly adjacent levels (many → some 34, some → few 24); many vs few swapped only 7 times, so not random. Bottom: geometry. 32B’s viewpoint answers correlate 0.07 with camera pitch; one phrasing gave 100% “oblique”, another 100% “top-down”. CLIP with new prompts reaches 0.37 but depends on wording. So geometry comes from metadata.

### 6. Tool choice decides which gaps you can find

1 min. Delete every clip of one task × condition cell (32B labels as reference), let each method relabel and run the gap rule; same cells for all methods, four thresholds. VLMs find the hole; CLIP does not at any threshold. Reversed: holes made with CLIP labels aren’t found by VLMs either. So the two tools see different gaps, and human300 (previous slide) says the VLM is the one that’s right. Caveat: 32B reference favors LoRA, its student.

### 7. Seven candidate gaps, three explanations

1 min 30 s. Rule: expected ≥ 5 and observed / expected < 0.25, BH correction over 167 cells, then recompute expectation within each site. open × high stays at 0.07 within sites, so no single site explains it: all 6 original sites rarely film opening from high. stack needs several objects, so little clutter is implied. press/close × patterned: the sites that did these tasks mostly have plain tables. Last column previews the next slide. [Yifei: website gap-matrix screenshot can replace the example strips.]

### 8. No original gap remains at the 6 new sites

1 min. New sites from Cosmos3-DROID; viewpoint and reach added from lerobot/droid_1.0.1 metadata (2,996 of 3,040 matched). None of the 7 original gaps reappears, including open × high (5 / 7.7). So a gap is specific to the data collected; collecting at other sites fills it. Table: LoRA never saw these sites and still tracks 32B; CLIP stays near zero (−0.02 to 0.14). Only new-site candidate: fold × high viewpoint, 0 / 5.1, q = 0.067, not significant.

### 9. A LoRA 4B matches 32B at a seventh of the cost

1 min. Student trained on 32B labels for ~2,900 clips (rank 16, 1 epoch, 58 min on one A100). Clutter kappa 0.29 (plain 4B) → 0.48, near 32B’s 0.52. Second seed: kappa within 0.03. With half the human300 scenes hidden in training, accuracy on those 180 clips is unchanged. Cost 0.107 vs 0.016 GPU hours per video hour. CLIP prefilter: CLIP picks the darkest 20%, VLM judges only those, lighting kappa barely drops (preliminary, 25 dark clips).

### 10. The right tool depends on the condition

1 min. Main question answered by condition type. Limitations: one annotator, no inter-annotator agreement; DROID only, site and collector confounded; 25 dark clips in human300; removal uses 32B as reference, which favors LoRA; gaps hold for this dataset, not all robot data.

### 11. RoboEye explorer

4 min 30 s (website v2). 1) Overview, 30 s: two datasets, 3,000 clips each. 2) Gaps, 1 min: original data, gap matrix, point to open × high viewpoint. 3) Gap detail, 1 min: open × high, cause, per-site counts, example frames. 4) Dataset comparison, 1 min 15 s: original vs new sites; merged shows open × high filled. Optional if time: tool reliability (30 s), clip browser (15 s). Backup video if the site fails.
