# scripts/: the cluster pipeline

These scripts produced every label table and every file in `results/`. They run on the NYU HPC cluster from a working
directory `$RE` (see [docs/REPRODUCE.md](../docs/REPRODUCE.md) for the environment and the order of the steps).
Each script's docstring (in Chinese) gives its usage line. The demo and the CPU reproduction do **not** need them:
the shared CPU logic lives in `src/roboeye/`.

Submit pattern: `cd $RE && sbatch scripts/gpu.sbatch python scripts/<name>.py [args]` (`cpu.sbatch` for CPU jobs).

## By stage

| Stage | Scripts | Notes |
| --- | --- | --- |
| Environment | `in_env.sh`, `cpu.sbatch`, `gpu.sbatch`, `build_train_env.sbatch`, `build_train_env.sh`, `smoke_cpu.py`, `smoke_gpu.py`, `prefetch.py`, `prefetch_vlms.py` | Singularity overlays; model prefetch on CPU nodes |
| Data: sampling and frames | `build_episode_table.py`, `make_manifest.py`, `extract_frames.py`, `make_manifest_new.py`, `extract_frames_new.py` | original 3,250 clips, 4 frames each |
| Data: new sites | `cosmos_index.py`, `cosmos_manifest.py`, `extract_frames_cosmos.py`, `objective_cosmos.py`, `make_task_family_cosmos.py` | Cosmos3-DROID, metadata from lerobot/droid_1.0.1 |
| Metadata and brightness reference | `objective_metrics.py`, `objective_v2.py` | camera pitch, reach, brightness percentiles |
| VLM labeling | `label_prompt_v1.py` (prompt + schema), `prompt_variants.py` (lighting L2 and ablation variants), `label_grid.py`, `run_variants.py`, `label_all.py`, `label_prompt.py` (v0) | vLLM, temperature 0, JSON schema; prompts exported to [docs/prompts.md](../docs/prompts.md) |
| Pilot and ablations | `run_pilot.py`, `evaluate_pilot.py`, `eval_grid.py`, `eval_variants.py`, `make_devset.py`, `benchmark_vlm.py` | frames, prompts, model size, system metrics |
| Human labels | `make_label_page.py` (pilot), `make_verify_page.py` (brightness check), `select_human300.py`, `make_human300_page.py`, `make_dark_page.py`, `dark_eval.py` | blind offline HTML labeling pages |
| Evaluation | `eval_human300.py`, `error_analysis.py` | kappa with scene bootstrap; error sheets |
| CLIP baseline | `clip_embeddings.py`, `clip_text_scores.py`, `clip_clusters.py` (written by Lingwei Li), `clip_run.sbatch`, `clip_cosmos.sbatch`, `eval_clip.py`, `clip_prompts_alt.py`, `clip_cluster_select.py` | |
| LoRA distillation | `make_lora_data.py`, `make_lora_data_hide.py`, `lora_train.sh`, `merge_lora.sh`, `student_chain.sbatch`, `student_chain_seed.sbatch`, `student_chain_hide.sbatch`, `eval_student.py` | ms-swift, rank 16 |
| Tasks, gaps, removal test | `make_task_family.py`, `cond_sources.py` (unified label table), `gap_matrix.py`, `removal_exp_v2.py`, `extra_checks.py` | |
| New-site analysis | `replicate_cosmos.py`, `new_site_gaps.py` | |
| Packaging | `make_demo_data.py` (writes `demo/data/`), `compact_labels.py` (writes `data/labels/vlm_labels_v1.parquet`), `pack_results.sh` | |
| Superseded | `legacy/`: `explore_meta.py` (first look at the DROID metadata), `analyze_prelim.py` (preliminary gap table), `removal_exp.py` (first removal test, replaced by `removal_exp_v2.py`) | kept for the record; they produced only the superseded `results/analysis/` and `results/removal/` |
| CPU reruns | `label_store.py`: label reader used by `cond_sources.py`, `eval_human300.py`, `eval_clip.py`; falls back to `data/labels/*.parquet` when the JSONL files are absent | `RE=$PWD python scripts/<script>.py`, see docs/REPRODUCE.md |

`gap_matrix.py`, `extra_checks.py` and `make_demo_data.py` contain the cluster-side copy of the gap rule that produced
`demo/data/gaps.csv`; `tests/test_reproduce.py` checks that `src/roboeye/gaps.py` gives the same tables.
