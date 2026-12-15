# Human-label evaluation (CPU reproduction)

300 human-labeled clips; 95% CIs resample whole scenes (1000 draws). Definitions as in `scripts/eval_human300.py`.

## A. Agreement with human labels (main prompt)

| System | Field | n | Accuracy | Kappa | Kappa 95% CI |
| --- | --- | --- | --- | --- | --- |
| 32B, 4 frames | table_appearance | 299 | 0.796 | 0.665 | 0.57 - 0.75 |
| 32B, 4 frames | distractors | 294 | 0.687 | 0.524 | 0.44 - 0.60 |
| 32B, 4 frames | target_placement | 298 | 0.812 | 0.260 | 0.09 - 0.41 |
| 8B, 4 frames | table_appearance | 300 | 0.717 | 0.533 | 0.41 - 0.63 |
| 8B, 4 frames | distractors | 295 | 0.593 | 0.401 | 0.31 - 0.49 |
| 8B, 4 frames | target_placement | 299 | 0.816 | 0.179 | 0.04 - 0.32 |
| 4B, 4 frames | table_appearance | 300 | 0.863 | 0.775 | 0.70 - 0.84 |
| 4B, 4 frames | distractors | 295 | 0.502 | 0.289 | 0.20 - 0.37 |
| 4B, 4 frames | target_placement | 299 | 0.843 | 0.127 | -0.01 - 0.29 |
| 4B LoRA (seed 1) | table_appearance | 300 | 0.820 | 0.707 | 0.61 - 0.80 |
| 4B LoRA (seed 1) | distractors | 295 | 0.661 | 0.480 | 0.38 - 0.57 |
| 4B LoRA (seed 1) | target_placement | 299 | 0.753 | 0.177 | 0.07 - 0.29 |
| 4B LoRA (seed 2) | table_appearance | 300 | 0.803 | 0.679 | 0.58 - 0.77 |
| 4B LoRA (seed 2) | distractors | 295 | 0.664 | 0.485 | 0.39 - 0.57 |
| 4B LoRA (seed 2) | target_placement | 299 | 0.759 | 0.207 | 0.09 - 0.32 |
| 4B LoRA (half the human300 scenes hidden) | table_appearance | 300 | 0.807 | 0.684 | 0.58 - 0.77 |
| 4B LoRA (half the human300 scenes hidden) | distractors | 295 | 0.681 | 0.511 | 0.41 - 0.60 |
| 4B LoRA (half the human300 scenes hidden) | target_placement | 299 | 0.739 | 0.159 | 0.07 - 0.26 |

## B. Frame-count ablation (accuracy vs human)

| Model | Field | 1 frame | 2 frames | 4 frames | 7 frames |
| --- | --- | --- | --- | --- | --- |
| 32B | table_appearance | 0.803 | 0.783 | 0.796 | 0.787 |
| 32B | distractors | 0.641 | 0.671 | 0.687 | 0.644 |
| 32B | target_placement | 0.144 | 0.716 | 0.812 | 0.816 |
| 8B | table_appearance | 0.720 | 0.715 | 0.717 | 0.730 |
| 8B | distractors | 0.658 | 0.563 | 0.593 | 0.593 |
| 8B | target_placement | 0.087 | 0.717 | 0.816 | 0.826 |
| 4B | table_appearance | 0.850 | 0.873 | 0.863 | 0.857 |
| 4B | distractors | 0.444 | 0.473 | 0.502 | 0.529 |
| 4B | target_placement | 0.331 | 0.742 | 0.843 | 0.839 |

## C. Stability: same inputs labeled twice

| Model | Clips | lighting | table_appearance | distractors | target_placement |
| --- | --- | --- | --- | --- | --- |
| 32B | 399 | 0.997 | 0.997 | 0.965 | 0.980 |
| 4B | 400 | 0.995 | 1.000 | 0.970 | 0.983 |

Lighting as finally used comes from a separate prompt (L2) and CLIP from its own pipeline; their evaluation is in `results/human300/eval_human300.md` and `results/clip/`.
