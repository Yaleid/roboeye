# results/

Outputs of every experiment. Section numbers refer to [docs/RESULTS.md](../docs/RESULTS.md); producing scripts are in
[scripts/](../scripts/README.md). `repro/` is regenerated on a CPU by `python experiments/reproduce.py`.

| Folder / file | What it is | Produced by | RESULTS.md |
| --- | --- | --- | --- |
| `repro/` | CPU reproduction: gap tables for every batch × labeler, replication, merge (`summary.md`); accuracy vs human labels, frame ablation, stability (`human_eval.md`) | `experiments/reproduce.py`, `experiments/eval_human_labels.py` | §1, §3-5 |
| `human300/` | human labels (`h300_p*.csv`) and the main evaluation, seed 1 and seed 2 of LoRA | `scripts/eval_human300.py` | §1, §6 |
| `clip/` | CLIP baseline vs human labels; alternative prompts; clustering | `scripts/eval_clip.py`, `clip_prompts_alt.py`, `clip_cluster_select.py` | §1 |
| `errors/` | error analysis: confusion tables, per-site error rates, image sheets of errors, successes, VLM-right/CLIP-wrong | `scripts/error_analysis.py` | §2 |
| `gaps/` | gap tables and heatmaps with 32B and CLIP labels | `scripts/gap_matrix.py` | §4 |
| `extra/` | lighting at equal false-alarm rate, CLIP prefilter, reversed removal test, tested gap list, gap case images | `scripts/extra_checks.py` | §1, §3, §4 |
| `removal_v2/`, `removal_v2_log.txt` | removal test (final version) | `scripts/removal_exp_v2.py` | §3 |
| `cosmos/` | new sites: agreement, gaps, removal, replication | `scripts/replicate_cosmos.py`, `new_site_gaps.py` | §5 |
| `lora/` | LoRA training logs and curves (`v1` main, `v1s2` second seed, `v1h` hidden scenes), student vs teacher agreement | `scripts/lora_train.sh`, `eval_student.py` | §6 |
| `eval_*.txt` | LoRA evaluation variants (seen / hidden scenes) | `scripts/eval_human300.py`, `eval_student.py` | §6 |
| `labels/v1/summary.jsonl` | timing of every labeling run (cost numbers) | `scripts/label_grid.py` | §6 |
| `variants/` | prompt-variant ablations (viewpoint, reach, lighting) per model | `scripts/run_variants.py`, `eval_variants.py` | §1 ablations |
| `verify/` | blind check of the brightness metric (45 clips) | `scripts/make_verify_page.py` | §1 ablations |
| `figures/` | the four main figures (accuracy, removal test, replication, LoRA), regenerated from the files above | `experiments/make_figures.py` | §1, §3, §5, §6 |
| `figures_pre/` | the same four figures as used in the slides (12/8), drawn from the same numbers before the script existed | — | — |
| `analysis/`, `removal/`, `extra_checks_log.txt` | **superseded** early versions (12/6), kept for history; do not cite | `scripts/legacy/` | — |

The per-clip label files (`results/labels/v1/*.jsonl`, 142 MB) stay on the cluster. Their parsed answers ship as
`data/labels/vlm_labels_v1.parquet` (made by `scripts/compact_labels.py`), and the final labels used for the gaps as
`demo/data/clips.parquet`.
