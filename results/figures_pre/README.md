# Slide figures (12/7 night)

Scripted versions of these four figures: `python experiments/make_figures.py` → `results/figures/`.

16:9 slide size. Numbers are taken from the result files listed in `docs/RESULTS.md` (Chinese working version: `docs/archive/results_summary_zh.md`, sections 2, 3, 4, 6, 9).

| File | Message | Summary section |
|---|---|---|
| `figA_accuracy_human300.png` | Content conditions: VLM >> CLIP (kappa vs human300); lighting: VLM >= CLIP at the same false-alarm rate | 2, 4 |
| `figB_removal_experiment.png` | Removal experiment: LoRA finds removed cells, CLIP <= 15% at every threshold | 6 |
| `figC_gap_replication.png` | Site-caused gaps disappear at the 6 new sites; open x high viewpoint on new sites pending metadata | 5, 9 |
| `figD_lora_vs_32b.png` | RQ(a): LoRA 4B matches 32B accuracy at ~1/7 GPU cost | 2, 3 |

Updated 12/8: figC includes open x high on new sites (0.65, not a gap); figD shows both LoRA seeds (dots).
