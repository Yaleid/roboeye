# Data

All data are derived from [DROID](https://droid-dataset.github.io/) (CC BY 4.0). No raw video is stored in this
repository; frames are re-extracted by the scripts (see [docs/REPRODUCE.md](../docs/REPRODUCE.md)).

## Dataset card

| | |
| --- | --- |
| **What it is** | Condition labels (lighting, table appearance, clutter, camera viewpoint, reach) for 6,000 DROID clips, from three labelers (Qwen3-VL-32B, a LoRA-distilled 4B, CLIP) plus robot metadata; blind human labels for 300 clips; task families; derived metadata and results |
| **Source** | DROID (Khazatsky et al., 2024), exterior camera 1, 640×360; 3,250 clips from 6 sites (sample A) and 3,000 clips from 6 other sites (sample B, via Cosmos3-DROID) |
| **Intended use** | Auditing which task × condition combinations a robot dataset covers; benchmarking condition labelers against the human labels; reproducing the results in [docs/RESULTS.md](../docs/RESULTS.md) |
| **Not intended for** | Training robot policies; estimating DROID's natural distribution (sites were sampled equally, see *Sampling*); judging individual labs or collectors |
| **Known limitations** | One human annotator; few dark clips (25 of 300); site and collector are confounded, so "site-caused" means associated with the site; VLM labels of viewpoint and reach are unreliable (metadata is used instead) |
| **People** | Clips show lab and office scenes; we add no information about people and store no identities |
| **License** | CC BY 4.0, like DROID: credit DROID and this repository ([LICENSE](../LICENSE)) |
| **Maintainers** | Yifei Ma, Lingwei Li (GitHub issues) |

## Access

| Source | Used for | Access |
| --- | --- | --- |
| `XinxuanLuM/droid_360p` (Hugging Face) | original 3,250 clips (frames extracted 11/30) | **offline since December 2026**; frames were archived on the cluster |
| `nvidia/Cosmos3-DROID` (Hugging Face) | 3,000 clips from 6 new sites; same 640×360 resolution | public; `scripts/cosmos_index.py` maps it to DROID episodes |
| `lerobot/droid_1.0.1` (Hugging Face) | camera extrinsics and robot state for the new sites | public; matched by length + instruction (2,996 of 3,040) |

A Hugging Face read token is enough (`HF_TOKEN` in `.env`, see `.env.example`).

## Files in this folder

| File | Contents | Produced by |
| --- | --- | --- |
| `manifest.parquet` | the 3,250 original clips: ids, site, instructions, success flag, video location | `scripts/make_manifest.py` (seed 0) |
| `manifest.sha256` | checksum; check with `sha256sum -c manifest.sha256` | — |
| `instructions.csv` | instruction columns of the manifest (for task parsing) | `scripts/make_manifest.py` |
| `objective_v2.parquet` | metadata per clip: camera pitch, gripper reach, brightness percentiles | `scripts/objective_v2.py` |
| `task_table.parquet` | verb, object, task per clip (680 fine tasks) | Lingwei's spaCy parser |
| `task_family.parquet`, `task_family_cosmos.parquet` | 17 task families (synonym verbs merged, rule fixed before gap results) | `scripts/make_task_family*.py` |
| `human300_ids.parquet` | the 300 human-labeled clips | `scripts/select_human300.py` |
| `dev_ids.parquet` | prompt-development clips (disjoint from human300) | `scripts/make_devset.py` |
| `manifest_cosmos.parquet`, `ids_cosmos_new.parquet`, `cosmos_droid_map.parquet`, `manifest_new.parquet` | new-site clips and their mapping to DROID | `scripts/cosmos_*.py`, `scripts/make_manifest_new.py` |
| `labels/vlm_labels_v1.parquet` | parsed answers of every main-prompt labeling run (32B / 8B / 4B × 1/2/4/7 frames, LoRA seed 1, seed 2, hidden scenes, new-site runs, reruns): 19 runs, 55,550 rows | `scripts/compact_labels.py` from `results/labels/v1/*.jsonl` |
| `labels/vlm_lighting_l2.parquet` | lighting answers of the separate L2 prompt for 32B, 8B, 4B, LoRA (seed 1, seed 2, hidden scenes) and the new sites | `scripts/compact_labels.py` from `results/variants/*/L2.jsonl` |
| `clip_text_scores.parquet`, `clip_text_scores_alt.parquet`, `clip_text_scores_cosmos.parquet` | CLIP ViT-L/14 similarity of each clip to every condition prompt (original prompts, CLIP-paper-style prompts, new sites) | `scripts/clip_text_scores.py`, `scripts/clip_prompts_alt.py` |
| `objective_cosmos.parquet` | camera pitch and reach for the new-site clips | `scripts/objective_cosmos.py` |
| `lora/split.parquet`, `lora_h/split.parquet` | LoRA train / validation split by scene, and whether each clip's scene was seen in training (main run; run with half the human300 scenes hidden) | `scripts/make_lora_data.py`, `make_lora_data_hide.py` |
| `frames_preview*.jpg` | example frames | — |

## Sampling

1. Filters: exterior_1_left video, length ≥ 3 s, known collection site.
2. Main sample: the 6 sites with the most instructed clips (TRI, KAIST, Gates, BAIR, Autolab, 403 Fairmont), 500
   random clips each = 3,000 clips with instructions.
3. 250 failure clips (50 from each of 5 sites); DROID has no instructions for failures, so they are excluded from
   the task × condition analysis.
4. Equal sampling per site: the gaps describe this sample, not DROID's natural distribution. The 3,250 clips come from
   432 scenes (site + camera position).

## Demo bundle (`demo/data/`)

Everything the demo, `experiments/reproduce.py` and the tests need, produced by `scripts/make_demo_data.py`:

| File | Contents |
| --- | --- |
| `clips.parquet` | 6,000 clips (both batches): `episode_index, batch, site, collector, task_group, task_fine, instruction, in_human300` and labels `<source>__<condition>` for `vlm_32b`, `lora_4b`, `clip_centered`, `objective` |
| `human300.parquet` | human labels: lighting, table_appearance, distractors (`unclear` = missing) |
| `accuracy.csv` | kappa (95% scene-bootstrap CI), accuracy, balanced accuracy per labeler and condition |
| `cost.csv` | GPUs, seconds per clip, GPU hours per hour of video |
| `agreement_new.csv` | kappa of each labeler with 32B on each batch |
| `gaps.csv` | gap tables computed on the cluster (reference for `tests/test_reproduce.py`) |
| `datasets.json` | names of the two batches |
| `thumbs/<episode:06d>/<k>.webp` | 4 thumbnails for the 313 clips the demo walkthrough shows (9 MB); the full set (~260 MB) is rebuilt by `make_demo_data.py` |

Label levels: see `src/roboeye/schema.py`. Missing or "unclear" labels are NaN.
