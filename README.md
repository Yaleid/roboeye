# RoboEye: finding the conditions a robot dataset barely covers

[![tests](https://github.com/Yaleid/roboeye/actions/workflows/tests.yml/badge.svg)](https://github.com/Yaleid/roboeye/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)](data/README.md)

**Which conditions is your robot dataset missing, why, and what should you collect next?**

<p align="center"><img src="docs/assets/demo_gap_detail.png" width="900" alt="RoboEye demo: a gap (open drawer x high camera viewpoint), its statistics, its cause and the clips behind it"></p>

Robot manipulation datasets record **which task** was done ("open the drawer"), but not **under what conditions**:
lighting, table appearance, clutter, camera viewpoint, reach. A task can look well covered while some
conditions are almost missing. RoboEye labels the conditions of every clip, crosses tasks with conditions,
flags the combinations with far fewer clips than expected, explains **why** each one is missing, and tells
you **what to collect next**. It can also check, before you collect anything, which gaps another dataset would fill.

**Research questions**
- **Main:** can condition labels from a vision-language model (VLM) find condition-level coverage gaps more
  reliably than CLIP embeddings?
- **RQ (a):** can a 4B model distilled with LoRA from a 32B VLM match it at lower cost?

## Quickstart (CPU only, about 5 minutes)

```bash
git clone https://github.com/Yaleid/roboeye.git && cd roboeye
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # installs the roboeye package (editable) and its extras

roboeye demo           # the demo, opens http://localhost:8501   (= streamlit run demo/app.py)
pytest                 # 64 unit, integration and demo smoke tests (~30 s)
roboeye reproduce      # regenerates the main gap results into results/repro/   (= python experiments/reproduce.py)
roboeye figures        # regenerates the four main figures into results/figures/
roboeye eval-labels    # re-scores the VLM labels against the 300 human labels
```

The core library is importable on its own:

```python
from roboeye import load_bundle, compute_gaps
clips = load_bundle("demo/data")["clips"]
gaps = compute_gaps(clips, tool="vlm_32b", batches=["original"])   # the 6 original sites
print(gaps[gaps["gap"]][["task", "condition", "level", "observed", "expected", "category"]])
```

The cluster's own analysis scripts (human-label evaluation, CLIP baseline, removal test, new-site replication)
also rerun on a CPU from the shipped label tables, with byte-identical outputs: see
[docs/REPRODUCE.md](docs/REPRODUCE.md#rerun-the-cluster-analysis-scripts-on-a-cpu).

No GPU, API key or download is needed: the label tables and a thumbnail sample ship in `demo/data/` and `data/`.
Step-by-step usage, expected outputs and troubleshooting: **[docs/TUTORIAL.md](docs/TUTORIAL.md)**.

## Key results

Data: 6,000 DROID clips. A = 3,000 clips from 6 sites (the main study); B = 3,000 clips from 6 other sites
(replication). 4 frames per clip. Human check: 300 clips labeled blind by one annotator.

| Question | Result | Evidence |
| --- | --- | --- |
| Are VLM labels accurate? (content conditions) | Table appearance kappa **0.67** (32B) vs **0.17** (CLIP); clutter 0.52 vs 0.14; scene-bootstrap 95% CIs do not overlap | `results/human300/`, `results/clip/` |
| Lighting? | At the same false-alarm rate, 32B catches 48% of dark clips, CLIP 28% | `results/extra/1_light_same_fpr.csv` |
| Viewpoint and reach? | All image methods fail (Spearman with camera pitch 0.07 for 32B); **robot metadata is used instead** | `docs/RESULTS.md` §1 |
| Does the labeler change the gaps found? | Removal test: LoRA recovers **79%** of removed table cells, CLIP ≤ 5%, at every threshold. On real data, VLM and CLIP content gaps share **0** combinations | `results/removal_v2/`, `results/repro/summary.md` |
| What gaps exist in A? | **7** candidate gaps, e.g. *open × high viewpoint*: 1 clip vs 11.4 expected, q = 0.002, still 7% of expected after adjusting for site → not explained by site | `results/repro/summary.md` |
| Are they real or site effects? | 1 not explained by site, 3 site-caused, 1 implied by the task, 2 not significant | same |
| Do they hold at new sites? | None of A's 7 gaps is a gap in B; merging A + B fills all 7, and the remaining thin spots are all high-viewpoint | `results/cosmos/`, demo tab ④ |
| RQ (a): distilled 4B | Same accuracy as 32B (table 0.71 vs 0.67) at **1/6.7 of the GPU time**; stable across 2 seeds, unseen scenes and new sites | `results/human300/`, `results/lora/` |

Full numbers, ablations, failure cases and limitations: **[docs/RESULTS.md](docs/RESULTS.md)**.

## Repository map

| Path | Contents |
| --- | --- |
| [`src/roboeye/`](src/roboeye) | Shared core logic: condition schema, data loading and validation, the gap rule, agreement metrics |
| [`demo/`](demo) | Streamlit app (UI only, calls `src/roboeye`), shipped data bundle, `sample_inputs.json` |
| [`experiments/`](experiments) | CPU reproduction: `reproduce.py` (gap analysis from the shipped labels), `eval_human_labels.py` (accuracy vs human labels, frame ablation, stability), `make_figures.py` (the four main figures) |
| [`configs/gaps.yaml`](configs/gaps.yaml) | Gap rule, labeling settings, model versions |
| [`tests/`](tests) | Unit tests (gap rule, I/O), integration tests (vs cluster outputs and reported numbers), demo smoke tests |
| [`scripts/`](scripts) | Full cluster pipeline (frame extraction, VLM labeling, human eval, CLIP, LoRA, removal test, new sites), indexed by stage in [`scripts/README.md`](scripts/README.md) |
| [`results/`](results) | All experiment outputs; index in [`results/README.md`](results/README.md) |
| [`data/`](data) | Clip manifests and task tables; access and preprocessing in [`data/README.md`](data/README.md) |
| [`docs/`](docs) | [Tutorial](docs/TUTORIAL.md) · [Architecture](docs/ARCHITECTURE.md) · [Reproduce the pipeline](docs/REPRODUCE.md) · [Results](docs/RESULTS.md) · [Prompts](docs/prompts.md) · [TA feedback](docs/TA_FEEDBACK.md) |
| [`report/`](report) | Final written report (PDF and LaTeX source with figures) and presentation slides (PDF and PPTX with speaker notes) |

## How it works (one paragraph)

Each clip gets five condition labels. **Content** (table appearance, clutter) comes from Qwen3-VL-32B looking
at 4 frames; **lighting** from a separate one-frame "describe first, then judge" prompt; **geometry**
(viewpoint, reach) from the robot's own metadata, because VLMs could not judge it. For every
task × condition-level cell, *expected* = clips of the task × share of the level in the dataset; a cell with
expected ≥ 5 and observed < 25% of expected is a candidate gap, tested with a binomial test and
Benjamini-Hochberg correction, then re-checked with site-adjusted expectations to separate real gaps from site
effects. Details and design choices: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Scope and limitations

Results are for DROID only, with one human annotator and few dark clips (25 of 300). Gaps describe the coverage of
*this* sample, not of all robot data, and we did not test whether filling a gap improves a policy. Labeling and
LoRA training need GPUs (2× A100 for the 32B model); the CPU parts reproduce from the shipped label tables.
See [docs/RESULTS.md § Limitations](docs/RESULTS.md#limitations).

## License and data attribution

Code: [MIT](LICENSE). The derived labels in `demo/data/` and `data/` describe clips of
[DROID](https://droid-dataset.github.io/) (Khazatsky et al., 2024, CC BY 4.0) and are released under CC BY 4.0;
the thumbnails are downscaled DROID frames. See [data/README.md](data/README.md).

## Citation

```bibtex
@software{roboeye2026,
  title  = {RoboEye: Finding the Conditions a Robot Dataset Barely Covers},
  author = {Ma, Yifei and Li, Lingwei},
  year   = {2026},
  url    = {https://github.com/Yaleid/roboeye},
  version = {1.0.0}
}
```

Please also cite DROID if you use the data. See also [CITATION.cff](CITATION.cff) and [CHANGELOG.md](CHANGELOG.md).

## Acknowledgements

RoboEye started as the final project of NYU CSCI-GA 3033-091 (Introduction to LLM-based Generative AI Systems,
Fall 2026). We thank our TA, Raj Appana, for the feedback that shaped the cause analysis
([docs/TA_FEEDBACK.md](docs/TA_FEEDBACK.md)), and the NYU HPC team for compute. Labeling uses
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) served with [vLLM](https://github.com/vllm-project/vllm);
distillation uses [ms-swift](https://github.com/modelscope/ms-swift); the CLIP baseline uses
[OpenCLIP](https://github.com/mlfoundations/open_clip).
