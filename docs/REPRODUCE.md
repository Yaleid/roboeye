# Reproducing the full pipeline

There are two levels:

1. **CPU, from the shipped labels (anyone, minutes):** `python experiments/reproduce.py` regenerates the gap
   analysis, labeler comparison, new-site replication and merge results. See [TUTORIAL.md §5](TUTORIAL.md#5-reproduce-the-analysis-cpu).
2. **CPU, rerunning the cluster's own analysis scripts (anyone, minutes):** see the next section.
3. **GPU, from raw video (cluster, about a day of queue time):** the steps further below, which produced every
   label table and every file in `results/`.

## Rerun the cluster analysis scripts on a CPU

The VLM labels ship as compact tables (`data/labels/vlm_labels_v1.parquet`, `data/labels/vlm_lighting_l2.parquet`,
built by `scripts/compact_labels.py` from the cluster's JSONL), together with the CLIP scores, the metadata and the
LoRA train/test splits. When the raw JSONL files are absent, `scripts/label_store.py` reads these tables instead, so
the analysis scripts run unchanged from a fresh clone. Point `RE` at the repository root:

```bash
export RE=$PWD                                   # Windows PowerShell: $env:RE = (Get-Location).Path
python scripts/eval_human300.py --lora Qwen3-VL-4B-lora-v1      # -> results/human300/eval_human300.md
python scripts/eval_clip.py --lora Qwen3-VL-4B-lora-v1          # -> results/clip/eval_clip.md, .csv
python scripts/removal_exp_v2.py --thrs 0.1,0.25,0.4,0.5 --fracs 1.0,0.9   # -> results/removal_v2/
python scripts/replicate_cosmos.py                               # -> results/cosmos/
python scripts/new_site_gaps.py                                  # -> results/cosmos/5_gaps_new.*
python scripts/extra_checks.py                                   # -> results/extra/
python scripts/gap_matrix.py --source vlm_32b                    # -> results/gaps/
```

These scripts write into `results/` in place. On 2026-12-15 every text and CSV output they produced was
byte-identical to the committed files, including the bootstrap confidence intervals (`git status` shows no change),
and `--lora Qwen3-VL-4B-lora-v1s2` reproduces `eval_human300_seed2.md` exactly. Two kinds of output differ and are
not meaningful: example-image sheets (`results/extra/gap_*.jpg`) need the raw video frames, and plots may differ
pixel-wise across matplotlib versions. Restore them with `git checkout -- results/`. Each script takes under two
minutes on a laptop.

All commands below were run on the NYU HPC cluster (Slurm, Singularity overlays), from the working directory
`$RE` (a copy of this repo's `scripts/` plus `data/`, `results/`, `env/`). Script docstrings are in Chinese;
[scripts/README.md](../scripts/README.md) has an English index.

## Environment

| Item | Value |
| --- | --- |
| Cluster | NYU HPC (OOD cloud bursting), Slurm account `csci_ga_3033_91-2026fa` |
| GPUs | 2× A100 80 GB for Qwen3-VL-32B-FP8 (tensor parallel 2); 1× A100 for 4B, LoRA, CLIP |
| Containers | Singularity image + two ext3 overlays: `infer.ext3` (vLLM, open_clip) and `train.ext3` (torch 2.13, transformers 5.22.2, ms-swift 4.6.1, peft 0.20), built by `scripts/build_train_env.sbatch` |
| Wrappers | `scripts/in_env.sh` (run a command in an overlay; `RE_ENV=train` for training), `scripts/cpu.sbatch`, `scripts/gpu.sbatch` |
| Secrets | `HF_TOKEN` and `RE` in `~/.roboeye_env` (see `.env.example`); never committed |
| Models | `Qwen/Qwen3-VL-32B-Instruct-FP8`, `Qwen/Qwen3-VL-8B-Instruct`, `Qwen/Qwen3-VL-4B-Instruct`, CLIP `ViT-L-14-quickgelu` (OpenAI weights) |
| Decoding | vLLM, temperature 0, JSON-schema structured output, `max_model_len` 8192, seed 0 |
| Prompts | [docs/prompts.md](prompts.md) (frozen before the human labels were collected) |
| Gap rule | [configs/gaps.yaml](../configs/gaps.yaml) |

Submit pattern: `cd $RE && sbatch scripts/gpu.sbatch python scripts/<script>.py [args]`
(CPU jobs: `scripts/cpu.sbatch`).

## Steps

| # | Stage | Command(s) | Output | Time / hardware |
| --- | --- | --- | --- | --- |
| 1 | Sample clips from DROID | `python scripts/build_episode_table.py` → `python scripts/make_manifest.py` (seed 0, 6 sites × 500 + 250 failures) | `data/manifest.parquet` (checksum in `data/manifest.sha256`) | CPU, minutes |
| 2 | Extract 4 frames per clip (5/35/65/95%, exterior_1_left) | `python scripts/extract_frames.py --mode stream` | `data/frames/<id>/` (not in git) | CPU |
| 3 | Robot metadata for geometry, brightness reference | `python scripts/objective_metrics.py`, `python scripts/objective_v2.py` | `data/objective_v2.parquet` | CPU |
| 4 | Pilot, frame-count and prompt ablations | `scripts/run_pilot.py`, `scripts/label_grid.py --frames 4,2,1`, `scripts/run_variants.py --variants ...`, evaluated by `evaluate_pilot.py`, `eval_grid.py`, `eval_variants.py` | `results/labels/`, `results/variants/` | 1-2× A100, hours |
| 5 | Label all clips with 32B (main fields 4 frames + lighting L2) | `sbatch scripts/gpu.sbatch python scripts/label_grid.py --model Qwen/Qwen3-VL-32B-Instruct-FP8 --tp 2 --frames 4` and `python scripts/run_variants.py --model Qwen/Qwen3-VL-32B-Instruct-FP8 --tp 2 --variants L2 --ids data/manifest.parquet` | `results/labels/v1/*.jsonl` | 2× A100, 0.77 s/clip (~45 min) |
| 6 | Human labels (300 clips, blind) | `python scripts/select_human300.py` → `python scripts/make_human300_page.py` (offline HTML page) | `results/human300/h300_p*.csv` | one annotator |
| 7 | Task families from instructions | Lingwei's spaCy parser → `data/task_table.parquet`; `python scripts/make_task_family.py` | `data/task_family.parquet` (17 families) | CPU |
| 8 | CLIP baseline | `sbatch scripts/clip_run.sbatch` (runs `scripts/lingwei/clip_embeddings.py`, `clip_text_scores.py`, then `eval_clip.py`); `clip_prompts_alt.py`; `clip_cluster_select.py` | `results/clip/` | 1× A100, ~9 min |
| 9 | LoRA distillation 32B → 4B | `python scripts/make_lora_data.py` then `sbatch scripts/student_chain.sbatch v1 Qwen3-VL-4B-lora-v1 yes` (train → merge → label all clips); seed 2: `student_chain_seed.sbatch`; unseen scenes: `make_lora_data_hide.py` + `student_chain_hide.sbatch` | `results/lora/`, student labels | 1× A100, 58 min training (rank 16, 1 epoch, 662 steps, peak 22.5 GB) |
| 10 | Evaluate against human labels | `python scripts/eval_human300.py --lora Qwen3-VL-4B-lora-v1`, `eval_student.py`, `error_analysis.py` | `results/human300/eval_human300.md`, `results/errors/` | CPU |
| 11 | Gap matrix and checks | `python scripts/gap_matrix.py --source vlm_32b`, `python scripts/extra_checks.py` | `results/gaps/`, `results/extra/` | CPU |
| 12 | Removal test | `python scripts/removal_exp_v2.py --thrs 0.1,0.25,0.4,0.5 --fracs 1.0,0.9` | `results/removal_v2/` | CPU |
| 13 | New sites (B) | `cosmos_index.py` → `cosmos_manifest.py` → `extract_frames_cosmos.py` → labeling as in 5 and 9 → `objective_cosmos.py` → `make_task_family_cosmos.py` → `replicate_cosmos.py`, `new_site_gaps.py` | `results/cosmos/` | as above, 3,000 clips |
| 14 | System metrics | `python scripts/benchmark_vlm.py` | throughput, latency, memory | 1-2× A100 |
| 15 | Demo bundle | `python scripts/make_demo_data.py` | `demo/data/` (labels, accuracy, cost, thumbnails) | CPU |

## Reproduction limits

- The original video source `XinxuanLuM/droid_360p` went offline during the project. New clips (step 13) come from
  `nvidia/Cosmos3-DROID` (same 640×360 resolution); on 40 overlapping clips the frames differ by 2.2/255 per pixel
  on average. Reproducing steps 1-2 exactly for the original 3,250 clips now requires mapping them to Cosmos3-DROID
  (`scripts/cosmos_index.py` builds that index: 49,440 episodes matched by instruction text and length).
- vLLM decoding at temperature 0 is near-deterministic: rerunning 32B on ~400 clips reproduced 99.7% of lighting and
  table labels and 96.5% of clutter labels.
- The human labels come from one annotator and are not reproducible by re-annotation; they ship as CSV.
- GPU timings depend on node load; the reported costs come from the timing logs of the labeling runs (`results/labels/v1/summary.jsonl`) and `results/analysis/system_prelim.csv`.
