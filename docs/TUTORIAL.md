# Tutorial: install, run, use, troubleshoot

This walks through the demo and the CPU reproduction from a fresh clone. Everything here runs on a laptop
(tested on Linux with Python 3.13; Windows and macOS use the same commands, see the notes). For the GPU
pipeline that produced the labels, see [REPRODUCE.md](REPRODUCE.md).

## 1. Prerequisites and cost

| Need | For the demo / tests / reproduction | For the full pipeline (optional) |
| --- | --- | --- |
| Hardware | Any CPU, ~1 GB RAM, ~30 MB disk | 2× A100 80 GB (32B labeling), 1× A100 (LoRA, 4B, CLIP) |
| Software | Python 3.10+ | NYU HPC (Slurm + Singularity), vLLM, ms-swift |
| Accounts / API keys | none | Hugging Face token (read) for DROID frames and Qwen3-VL weights |
| Cost | free | GPU time: 32B 0.107 GPU-h per hour of video, LoRA 4B 0.016 (≈ 5.6 GPU-h for all 350 h of DROID with LoRA) |

No secrets are needed for anything in this tutorial. `.env.example` lists the placeholders the cluster
pipeline uses; never commit a real `.env`.

## 2. Install

```bash
git clone https://github.com/Yaleid/roboeye.git
cd roboeye
python -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt   # the roboeye package (editable) + demo, experiment and test extras
```

This also installs a `roboeye` command: `roboeye demo`, `roboeye reproduce`, `roboeye figures` and
`roboeye eval-labels` are shortcuts for the commands below.

Check the install:

```bash
pytest
```

Expected: `64 passed` in under a minute. The tests cover the gap rule (unit), data validation and error
messages (unit), agreement with the cluster's outputs and with the reported numbers (integration), and the
web app rendering every tab in both languages (demo smoke tests).

## 3. Launch the demo

```bash
streamlit run demo/app.py
```

Expected: the terminal prints `Local URL: http://localhost:8501` and the browser opens the app. The first load
takes a few seconds. Stop it with Ctrl+C.

Defaults in the sidebar: Language **English**, Dataset **DROID · 6 original sites (A)**,
Labeler **VLM 32B**, minimum task size **30**.

## 4. Use it: one end-to-end walkthrough

The question: *I have a robot dataset. What should I collect next?*

| Step | Do | Expected output |
| --- | --- | --- |
| 1 | Open **① Overview** | Left: clips per task (pick-place ≈ 1,850). Right: condition shares: lighting ≈ 95% normal, camera viewpoint high ≈ 11% |
| 2 | Open **② Gaps** | Title "DROID · 6 original sites (A): **6 candidate gaps**". First card: *open × Camera viewpoint: high, observed 1 / expected about 11, Not explained by site* |
| 3 | In the sidebar, switch the labeler to **CLIP** | Only **3** cards remain: the table and clutter gaps disappear (only metadata-based gaps stay). The matrix label shows "human check: kappa 0.20 (low)" for lighting. Switch back to **VLM 32B** |
| 4 | Drag the slider to 10 and back to 30 | The cards update immediately: gaps are recomputed live |
| 5 | Open **③ Gap detail**, pick *open × Camera viewpoint: high* | Observed / expected 1 / 11.4 · Corrected q 0.002 · Site-adjusted 7% · verdict **Not explained by site**; charts of where open clips come from and the share of high view at each site; example clips |
| 6 | In ③, pick *press × Table appearance: patterned* | Verdict **Site-caused**; suggestion: collect press tasks at BAIR (82% patterned tables) |
| 7 | Open **④ Dataset comparison** (A = original, B = new) | Gaps in A **7**, in B **1**, missing in both **0**, still missing when merged **6**; the table shows *open × high*: A 1/11, B 5/8, merged 6/20, **Filled by merging**; remaining weak spots are all high viewpoint |
| 8 | Open **⑤ Tool reliability** | Kappa vs 300 human labels per tool and condition; cost per hour of video; agreement with 32B on the new sites |
| 9 | Open **⑥ Clip browser**, tick *Only clips with human labels* | Clips with 4 frames and every tool's label, plus the human label |

Why 6 gaps on ② but 7 on ④? Tab ② hides tasks with fewer clips than the slider (30); *hang* has fewer.
Tab ④ counts all tasks. Set the slider to 10 and ② shows 7.

The same settings and their outputs are listed in [`demo/sample_inputs.json`](../demo/sample_inputs.json),
and the tests check that they stay correct.

## 5. Reproduce the analysis (CPU)

```bash
python experiments/reproduce.py
```

Expected terminal output:

```
wrote .../results/repro/summary.md
  gaps_original_vlm_32b: 7
  content_gaps_vlm_32b: 4
  content_gaps_clip_centered: 3
  shared_with_vlm_32b_clip_centered: 0
  gaps_A: 7
  gaps_B: 1
  shared_A_B: 0
  A_gaps_filled_by_merge: 7
```

`results/repro/summary.md` holds the candidate gaps with verdicts, the labeler comparison, the replication at the
new sites, the merge analysis and an approximate human-agreement check. CSVs of every gap table are written next
to it. Options: `--data DIR` (another bundle), `--out DIR`, `--config FILE` (another gap rule).

```bash
python experiments/make_figures.py
```

Expected: `wrote 4 figures to .../results/figures`. The figures (human-label accuracy, removal test, replication at
the new sites, LoRA vs 32B) are drawn from the result files listed in the script's docstring.

```bash
python experiments/eval_human_labels.py
```

Expected: `wrote .../results/repro/human_eval.md` and, for example, `kappa 0.665` for 32B on table appearance
(about 20 s). It re-scores every main-prompt run (32B / 8B / 4B, LoRA seeds, hidden-scene LoRA) against the 300
human labels with scene-bootstrap CIs, and also reproduces the frame-count ablation and run-to-run stability. The
point estimates equal the cluster's `results/human300/eval_human300.md`.

## 6. Use your own data

The demo and `reproduce.py` read one table, `clips.parquet`, one row per clip:

| Column | Required | Values |
| --- | --- | --- |
| `episode_index` | yes | unique integer id |
| `batch` | yes | dataset name; several datasets can live in one file |
| `site` | yes | collection site (used for the site-adjusted check) |
| `task_group` | yes | task family, e.g. `open`, `press` |
| `<tool>__<condition>` | at least one | levels from `src/roboeye/schema.py`, e.g. `vlm_32b__lighting ∈ {normal, too_dark}`; geometry as `objective__elevation`, `objective__reach` |

Put it in a folder and point the app at it:

```bash
ROBOEYE_DATA=/path/to/folder streamlit run demo/app.py              # Windows: set ROBOEYE_DATA=... first
python experiments/reproduce.py --data /path/to/folder --out my_results
```

Invalid files are rejected with a message that names the problem (missing column, unknown level, duplicate ids,
unreadable file). Producing the labels for new videos needs the GPU pipeline in [REPRODUCE.md](REPRODUCE.md).

## 7. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: roboeye` | the package is not installed in the active environment | activate `.venv`, rerun `pip install -r requirements.txt` (it runs `pip install -e .`) |
| `ModuleNotFoundError: streamlit` (or pandas, yaml) | packages not installed in the active environment | activate `.venv`, rerun `pip install -r requirements.txt` |
| App shows a red box "RoboEye could not load its data: … clips.parquet not found" | `ROBOEYE_DATA` points to a wrong folder, or `demo/data/` was moved | unset `ROBOEYE_DATA`, or point it to the folder that contains `clips.parquet` |
| Red box "column … has unknown levels" | your table uses other level names | use the level names in `src/roboeye/schema.py` |
| Some clips show no thumbnails | the repo ships thumbnails for the ~300 clips the walkthrough shows, not all 6,000 | expected; all numbers are unaffected. The full thumbnail set is ~260 MB (rebuilt by `scripts/make_demo_data.py` on the cluster) |
| `Port 8501 is already in use` | another Streamlit is running | stop it, or `streamlit run demo/app.py --server.port 8502` |
| `pytest` fails in `test_demo_smoke.py` with a timeout | very slow machine | rerun; the smoke tests allow 120 s per app run |
| `reproduce.py`: `ImportError: tabulate` | old environment | `pip install -r requirements.txt` |
| Numbers differ from the slides by ±0.1 | the slides round; `expected` for *open × high* is 11.45 (slides: 11.5, app: 11.4) | none needed |

## 8. Known limitations

- One human annotator; no inter-annotator agreement.
- DROID only; collection site and collector are confounded (4 of the 6 new sites have one collector each).
- Few dark clips (25 of 300 human-labeled), so lighting gaps cannot be tested (expected < 5 outside pick-place).
- Gaps describe the coverage of this sample. We did not test whether filling a gap improves a policy.
- The removal test uses 32B labels as the reference, which favors the LoRA model distilled from it; which labeler
  is right is answered by the human labels, not by the removal test.
- The CPU reproduction cannot rerun the VLMs, CLIP or LoRA training; their outputs ship as label tables, from which
  every analysis reruns.
