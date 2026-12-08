# RoboEye 12/9 presentation：大纲和讲稿

- 在线 deck（可编辑、可导出 PPTX/PDF；目前只有 Lingwei 能打开，要给 Yifei 看需要在页面里分享）：https://claude.ai/artifact/7mxeNEUJ6RuVdHVqFWk5pB
- `RoboEye_slides_1209.pdf`：12/8 草稿的 PDF 快照（本地渲染，排版可能和在线版本略有差别）
- `RoboEye_slides_1209.pptx`：同一版的 PowerPoint，每页是一张图片，讲稿在备注里；要能编辑文字的版本，请从在线 deck 导出
- 时长：15 分钟，其中 demo 约 2.5 分钟；讲稿里每页标了建议用时
- 数字全部来自 `docs/results_summary.md` 和 `results/human300/eval_human300.md`；图用的是 `results/figures_pre/`（12/7 版本），figC、figD 如果 12/8 更新，需要替换

| # | 标题 | 用到的图 / 来源 |
|---|---|---|
| 1 | RoboEye | — |
| 2 | Robot datasets log the task, not the conditions | — |
| 3 | Can VLM labels find condition gaps more reliably than CLIP? | — |
| 4 | 3,250 DROID clips from 6 sites, 4 frames each | frames_preview (top 2 rows) |
| 5 | Pick the tool by the kind of condition | — |
| 6 | VLMs label content well; CLIP is near chance | figA |
| 7 | Images can’t measure viewpoint or distance | — |
| 8 | A LoRA 4B matches 32B at a seventh of the cost | figD |
| 9 | 12 task families × 5 conditions | heatmap_vlm_32b |
| 10 | Seven candidates, three explanations | — |
| 11 | Nobody films “open” from a high viewpoint | gap_elevation_high_open |
| 12 | Delete a cell, then see who finds the hole | figB |
| 13 | Site-caused gaps vanish at new sites | figC |
| 14 | 32B-level labels at 1/7 the GPU time | — |
| 15 | The right tool depends on the condition | — |
| 16 | What we can’t claim yet | — |
| 17 | RoboEye explorer | — |

## 讲稿（speaker notes）

### 1. RoboEye

~20 s. Introduce ourselves. One-line pitch: robot datasets tell you which tasks were done, not under what conditions. We label conditions automatically and find task × condition cells that are nearly empty.

### 2. Robot datasets log the task, not the conditions

~45 s. Motivate with the concrete example we found: “open” tasks are common, high viewpoints are common, but the combination has 1 clip against 11.5 expected. Nobody can see this from the task list alone. Our goal: find such task × condition gaps automatically.

### 3. Can VLM labels find condition gaps more reliably than CLIP?

~45 s. Main question: VLM vs CLIP for condition-level gaps. RQ(a): distillation to 4B. Three-step pipeline; step 1 is where the tool choice matters, step 3 is what makes a gap actionable.

### 4. 3,250 DROID clips from 6 sites, 4 frames each

~40 s. Frames at 5/35/65/95% of each clip (4 frames chosen by ablation). human300 covers 195 scenes and 4 fields. The original source went offline, so the replication set comes from nvidia/Cosmos3-DROID at the same 640×360 resolution.

### 5. Pick the tool by the kind of condition

~45 s. Key design choice: different tools for different condition types. Content needs scene understanding, so VLM. Lighting is a separate VLM call that writes an observation first. Geometry comes from metadata (next slides show why). CLIP baseline is Lingwei's implementation: average CLIP embedding of the 4 frames, 17 condition descriptions × 3 phrasings; both scoring rules fixed before looking at results.

### 6. VLMs label content well; CLIP is near chance

~60 s. We report kappa and balanced accuracy because classes are imbalanced. Content: VLM confidence intervals don’t overlap CLIP’s. Lighting: compare at equal false-alarm rate; CLIP’s threshold was tuned on these same 300 clips, so it is CLIP’s best case. 8B was weaker (lighting kappa 0.14). Placement was dropped as a main field: 94% of clips are “flat on surface” and kappa ≤ 0.26.

### 7. Images can’t measure viewpoint or distance

~35 s. All image methods have near-zero correlation with the objective geometry. Answers flip wholesale when the question is reworded. Surprise: CLIP with CLIP-paper-style prompts has a moderate 0.37 correlation with pitch, but it depends heavily on wording; reach stays at 0. In the removal experiment, every image method finds ≈0% of geometry gaps.

### 8. A LoRA 4B matches 32B at a seventh of the cost

~50 s. Student trained on 32B labels for ~2,900 clips, split by scene, human300 excluded, dark clips oversampled 3×. Rank 16, 33M trainable params. Agreement with 32B on human300: clutter 0.54 → 0.79. Hidden-scene version shows it generalizes to unseen scenes. Cost: 0.107 vs 0.016 GPU hours per hour of video, about 6.7× cheaper.

### 9. 12 task families × 5 conditions

~45 s. Tasks: Lingwei’s spaCy parsing (680 fine tasks) merged into 17 families following DROID’s verb merging; merge table fixed before seeing results; 12 families have ≥30 clips (2,931 clips). Content and lighting from 32B labels, geometry from metadata. Then BH correction over 167 testable cells and a site-stratified expectation to see whether the collection site explains the gap. Lighting yields no testable gaps: only 5% of clips are dark.

### 10. Seven candidates, three explanations

~60 s. Real gap: stays empty even within each site. Stacking needs several objects, so “little clutter” is implied by the task. Site-caused: the sites that did “press” mostly have plain tables. Site-caused is still a gap for a user of the dataset, but the analysis says how to fill it: collect “press” at a site with patterned tables. turn × high: KAIST has 67 of the turn clips.

### 11. Nobody films “open” from a high viewpoint

~45 s. This is the strongest finding: it survives multiple-comparison correction and is not explained by site. Top row of the image is the one high-viewpoint clip; bottom row shows other “open” clips. It is a geometry condition, so it was found with metadata, not with VLM or CLIP. Next step: pull metadata for the new sites from lerobot/droid_1.0.1 to test it there.

### 12. Delete a cell, then see who finds the hole

~50 s. We remove all clips of one task × condition cell, using 32B labels as reference, then each method re-labels and runs the gap rule. Same cells for every method, four thresholds. Conclusion holds at every threshold. Geometry: every image method ≈ 0%, which again supports metadata. Lighting has only 3 testable cells. Takeaway: removal shows the tools see different gaps; human300 tells us which tool is right.

### 13. Site-caused gaps vanish at new sites

~50 s. Original source went offline; we mapped Cosmos3-DROID back to DROID to get sites. LoRA drops about 0.06–0.10 kappa but stays close to 32B. Site-caused gaps close at new sites (close × patterned 4/23.2 → 19/23.4; press × patterned 5/28.5 → 16/19.9), confirming the site analysis and the advice to collect at other sites. 32B finds no content gaps at the new sites: their conditions are more balanced, so pooling sites reduces gaps.

### 14. 32B-level labels at 1/7 the GPU time

~40 s. RQ(a) answer: LoRA 4B gives 32B-level labels at about 1/7 the GPU time. CLIP is cheapest but can’t label content. A small efficiency win: use CLIP only to rank clips by darkness and send the top 20% to the VLM; accuracy barely drops for 32B and it saves 80% of lighting calls. “VLM or CLIP” union did not help.

### 15. The right tool depends on the condition

~40 s. Answer to the main question: yes for content conditions, VLM labels find gaps CLIP can’t; for geometry, neither does, so use metadata. RQ(a): yes, LoRA 4B matches 32B at ~1/7 the cost and holds at unseen scenes and new sites.

### 16. What we can’t claim yet

~30 s. Be upfront. Placement options didn’t fit open/drawer tasks and 94% of clips were “on surface”, so it was demoted. New-site task families use only the first word of the instruction (no spaCy on the cluster), vs. 82% parsed at original sites.

### 17. RoboEye explorer

~2.5 min demo (graded separately). Switch to the Streamlit app (11_demo/app.py). Suggested path: 1) gap matrix, click open × high viewpoint; 2) gap detail with example clips; 3) coverage map showing new sites filling the patterned-table gaps. End on this slide for questions.
