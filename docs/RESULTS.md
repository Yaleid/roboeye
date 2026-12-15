# Results

Every number below comes from a file in `results/` (named in each section). On a CPU, `python experiments/reproduce.py`
regenerates the gap results (§3-5) and `python experiments/eval_human_labels.py` the main-prompt accuracy, the
frame ablation and the stability check (§1). The cluster's own analysis scripts also rerun on a CPU with
byte-identical outputs ([REPRODUCE.md](REPRODUCE.md#rerun-the-cluster-analysis-scripts-on-a-cpu)). A longer working version, in Chinese, is in
`docs/archive/results_summary_zh.md`.

**Setup.** DROID subset: 3,250 clips (3,000 with task instructions + 250 failures) from 6 sites, 432 scenes,
15.1 h of video; replication set of 3,000 clips from 6 other sites (via Cosmos3-DROID). 4 frames per clip at
5/35/65/95%. Models: Qwen3-VL-32B-Instruct-FP8 (reference), Qwen3-VL-8B and 4B, a LoRA-distilled 4B, CLIP
ViT-L-14 (baseline, implemented by Lingwei). Human labels: 300 clips (195 scenes), 4 fields, blind, one annotator,
no overlap with prompt development or LoRA training data.

## 1. Are the labels accurate? (human300)

Kappa vs the human labels; 95% CIs resample whole scenes. Files: `results/human300/eval_human300.md`,
`results/clip/eval_clip.md`, figure `results/figures_pre/figA_accuracy_human300.png`.

| Condition | 32B | 4B (zero-shot) | 4B LoRA | 8B | CLIP (best variant) |
| --- | --- | --- | --- | --- | --- |
| Table appearance kappa (accuracy) | 0.67 (0.80) | 0.78 (0.86) | 0.71 (0.82) | 0.53 (0.72) | 0.17 (0.44) |
| Clutter kappa (accuracy) | 0.52 (0.69) | 0.29 (0.50) | 0.48 (0.66) | 0.40 (0.59) | 0.14 (0.42) |
| Lighting kappa / share of dark clips caught | 0.56 / 48% | 0.52 / 44% | 0.68 / 68% | 0.14 / 8% | see below |

- **Content:** VLMs are far better than CLIP; their CIs do not overlap with CLIP's. CLIP's balanced accuracy on
  table and clutter (0.41-0.45) is close to chance (0.33).
- **Lighting:** CLIP can rank brightness (AUC 0.92) but, at the same false-alarm rate as the VLM, catches fewer dark
  clips: 32B 48% vs CLIP 28%, LoRA 68% vs CLIP 44% (`results/extra/1_light_same_fpr.csv`). Only 25 dark clips, so
  this is weaker evidence. Used to *count* cells, CLIP-centered calls 48% of clips dark (32B: 5%).
- **Geometry:** every image method fails. Spearman with the camera pitch / reach from metadata: 32B 0.066 / 0.065,
  CLIP 0.047 / 0.043; rewording the question flipped 100% of answers on the dev set. **We use metadata.**
- **Bigger is not always better:** zero-shot 4B is best on tables but weak on clutter; 8B is worst on lighting.
  Every model must be checked against human labels before its gaps are trusted.
- **Not a prompt problem for CLIP:** CLIP-paper-style prompts (short class names × 6 templates) give table kappa
  0.08 / 0.20 and clutter −0.01 / 0.14 (raw / centered) (`results/clip/eval_clip_alt.txt`).
- **Stability:** rerunning the same inputs (~400 clips), 32B agrees with itself 99.7% (lighting, table), 96.5% (clutter).

### Ablations

| Ablation | Result | File |
| --- | --- | --- |
| Frames per clip (32B accuracy, 1 / 2 / 4 / 7 frames) | placement 0.14 / 0.72 / 0.81 / 0.82; clutter 0.64 / 0.67 / 0.69 / 0.64 → **4 frames** | `results/labels/v1/`, `docs/archive/exp_frames_fields.md` |
| Lighting prompt (dark-clip recall, dev set) | long prompt 0.42 → asked separately 0.67 → describe first 0.83 | `results/variants/`, `results/verify/` |
| Viewpoint / reach prompt variants (5 + 4 variants) | none reaches usable agreement; answers flip with wording | `results/variants/` |
| Brightness metric instead of a model | about half of the "darkest" clips are dark tables in normal light | `results/verify/` |
| Model size (4B / 8B / 32B) | not monotonic (table above) | `results/human300/` |
| CLIP prefilter for lighting (CLIP picks 20%, VLM judges them) | kappa 0.573 → 0.571 (32B), 80% fewer lighting calls; preliminary (25 dark clips) | `results/extra/2_light_hybrid.csv` |

## 2. Failure cases and error analysis (32B vs human)

Files: `results/errors/errors.md`, `errors.csv`, images `errors_*.jpg`, `success_*.jpg`, `vlm_vs_clip_*.jpg`.

- **Lighting** (5.4% errors): mostly misses (13 human-dark clips called normal, 3 the other way), almost all at
  403 Fairmont, the site with most dark clips.
- **Table appearance** (20.4%): confusion between *patterned* and *plain light* (22 + 21), e.g. light wood grain,
  where a person also hesitates. *Plain dark* is recognized. Error rate by site: Gates 0.32, BAIR 0.29, TRI 0.06.
- **Clutter** (31.3%): almost all adjacent levels (many → some 34, some → few 24); many ↔ few only 3 + 4.
- **Possible label noise:** 32B and LoRA give the *same* "wrong" answer on 9 lighting, 43 table and 62 clutter clips,
  which suggests part of the disagreement is in the single human annotator's labels.
- **Simple metric failure:** a dark table in normal light is called "dark" by a brightness threshold (case image in
  the slides).
- **Dropped field:** target placement (kappa ≤ 0.26; 94% "flat on surface"; options do not fit open/drawer tasks).

## 3. Does the labeler change the gaps found? (removal test)

All clips of one task × condition cell are removed (a gap we know exists); each method then looks for it with its
own labels. Same cells for all methods; thresholds 0.10-0.50. Files: `results/removal_v2/summary.csv`,
`results/extra/3_removal_reversed.csv`, figure `results/figures_pre/figB_removal_experiment.png`.

| Condition (reference: 32B labels, threshold 0.25) | LoRA | 4B zero-shot | CLIP | Instructions only |
| --- | --- | --- | --- | --- |
| Table appearance (19 trials) | **79%** | 63% | 0-5% | 0% |
| Clutter (20 trials) | **30%** | 25% | 5-10% | 5% |

- Across thresholds LoRA finds 42 → 89% (table) and 10 → 80% (clutter); CLIP never exceeds 11% / 15%.
- Reversed reference (gaps made with CLIP labels): the VLMs do not find them either (0-15%). So the test shows the
  tools see *different* gaps; **which tool is right is answered by §1 (human labels)**.
- On the real data, VLM-32B labels give 4 content gaps and CLIP labels give 3, with **0 in common**
  (`results/repro/summary.md` §2).

## 4. Gaps in the original 6 sites

Rule in [ARCHITECTURE.md](ARCHITECTURE.md#the-gap-rule). 17 task families (12 with ≥ 30 clips), 167 testable cells.
Files: `results/gaps/gaps_vlm_32b.csv`, `results/extra/4_gaps_tested.csv`, `results/repro/summary.md`.

| Gap | Observed / expected | q (BH) | Site-adjusted ratio | Verdict |
| --- | --- | --- | --- | --- |
| open × high viewpoint | 1 / 11.4 | 0.002 | 0.07 | **not explained by site** (every site rarely films opening from high up) |
| stack × little clutter | 1 / 9.8 | 0.003 | 0.11 | implied by task (stacking needs several objects) |
| press × patterned table | 5 / 28.4 | < 0.001 | 0.25 | site-caused (press sites have plain tables; BAIR is 82% patterned) |
| close × patterned table | 4 / 23.2 | < 0.001 | 0.42 | site-caused |
| turn × high viewpoint | 3 / 12.9 | 0.010 | 0.29 | site-caused (KAIST has 67 of 121 turn clips) |
| hang × heavy clutter | 1 / 5.9 | 0.061 | 0.31 | not enough evidence |
| press × far reach | 2 / 8.4 | 0.061 | 0.21 | not enough evidence |

- No lighting gaps can be tested: 32B flags 145 dark clips (5%), so outside pick-place no task expects ≥ 5 dark clips.
  89% of dark clips come from one site (403 Fairmont).
- Conditions follow the site: TRI tables are 93% plain light, BAIR 82% patterned.

## 5. Replication at 6 new sites and merging

Files: `results/cosmos/5_gaps_new.md`, `results/cosmos/replicate.md`, `results/repro/replication_new_sites.csv`,
figure `results/figures_pre/figC_gap_replication.png`.

- **None of the 7 gaps is a gap at the new sites.** *open × high*: 5 / 7.7 (ratio 0.65); *press × patterned*:
  16 / 19.9; *close × patterned*: 19 / 23.4; *stack × little clutter* cannot be tested there (expected 2.4).
- So a gap describes **this sample's** coverage, and adding data from other sites fills it, as the site-adjusted
  check predicted for the site-caused gaps.
- B alone has 1 candidate gap (fold × high, 0 / 5.1, q = 0.067). Merging A + B fills all 7 of A's gaps; the merged data
  has 6 thin cells, **all high viewpoint** (other, pour, press, pull, push, use), which is the next collection target.
- LoRA agreement with 32B on the new sites (it was trained only on the original sites): table 0.89 → 0.79,
  clutter 0.64 → 0.58, lighting 0.78 → 0.67. CLIP stays near 0 (−0.02 to 0.13).

## 6. RQ (a): distilled 4B

Files: `results/human300/eval_human300.md`, `eval_human300_seed2.md`, `results/eval_h300_lora_v1h.txt`,
`results/lora/`, figure `results/figures_pre/figD_lora_vs_32b.png`.

- **Training:** 32B labels on ~2,900 clips (scene-split, human300 excluded, dark clips oversampled 3×); LoRA rank 16
  (33M trainable parameters, 0.74%), 1 epoch, 662 steps, 58 min on one A100, peak 22.5 GB; eval loss 0.185 → 0.141.
- **Accuracy vs humans:** table 0.71, clutter 0.48, lighting 0.68 (32B: 0.67 / 0.52 / 0.56).
- **Cost:** 0.016 GPU-h per hour of video vs 0.107 for 32B, **6.7× cheaper**; labeling all ~350 h of DROID ≈ 5.6 GPU-h
  (estimate from measured speed).
- **Robustness:** second seed: 0.68 / 0.49 / 0.69 (max difference 0.03). Half of the human300 scenes hidden from
  training: on those 180 clips 0.94 / 0.80 / 0.64 vs 32B 0.94 / 0.79 / 0.66. New sites: see §5.
- **Caveat:** the student learns from 32B, so 32B is its ceiling. On a small set of 44 unseen-scene clips the second
  seed is weaker than 32B (table 0.49 vs 0.59); the 180-clip test is the stronger evidence.

## Hypotheses: tested vs assumed

| Statement | Status |
| --- | --- |
| VLM condition labels are more accurate than CLIP for content conditions | **tested** (§1, CIs do not overlap) |
| The labeling tool changes which gaps are found | **tested** (§3, 0 overlap; removal test) |
| VLMs cannot judge viewpoint and reach | **tested** (§1) |
| A distilled 4B matches 32B at lower cost | **tested** (§6) |
| Gaps are explained (or not) by the collection site | **tested** (§4-5: site-caused gaps vanish at new sites) |
| Filling a gap improves a robot policy | **assumed, not tested** |
| The single annotator's labels are correct | **assumed**; partly checked by model agreement (§2) |
| Results transfer to datasets other than DROID | **not tested** |

## Limitations

- One human annotator; no inter-annotator agreement.
- DROID only; site and collector are confounded (4 of the 6 new sites have one collector each).
- Few dark clips (25 human-labeled, 145 flagged by 32B): lighting conclusions are weak and lighting gaps untestable.
- The removal test's reference is 32B, which favors LoRA; human labels decide which labeler is right.
- Gaps hold for this sample, not for all robot data (§5); policy impact was not tested.
- The original video source went offline; new clips come from Cosmos3-DROID (see REPRODUCE.md).
- Not done from the proposal: taxonomy induction with an LLM, natural-language queries over the gap matrix, and a
  full CLIP–VLM hybrid study (only the lighting prefilter above). We chose depth on the main question instead.
