# Changelog

All notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-15

First release.

### Added
- `roboeye` Python package (`src/roboeye`): condition schema, data loading and validation, the gap rule
  (binomial test, Benjamini-Hochberg correction, site-adjusted expectation and four verdicts), agreement metrics.
- `roboeye` command-line entry point: `roboeye demo | reproduce | figures | eval-labels`.
- Streamlit demo (`demo/`): gap list, gap detail with cause and clips, dataset comparison and merging,
  labeler reliability, clip browser; English and Chinese.
- CPU reproduction from the shipped label tables: gap analysis, the four main figures, accuracy against
  300 human labels; the cluster analysis scripts also rerun on a CPU with byte-identical outputs.
- Full cluster pipeline (`scripts/`): frame extraction, VLM labeling with vLLM, prompt and frame ablations,
  CLIP baseline, LoRA distillation, removal test, replication at 6 new sites.
- Compact label tables in `data/labels/` (every labeling run, 0.2 MB) and the inputs of the cluster analyses.
- 64 unit, integration and demo smoke tests; GitHub Actions CI with lint.
- Documentation: tutorial, architecture, reproduction guide, results, prompts, response to TA feedback,
  dataset card.

### Development history before 1.0.0
- 2026-12-14: repository reorganized from course-milestone folders into package, demo, experiments and tests.
- 2026-12-08: replication at 6 new sites, LoRA second seed, human-label error analysis.
- 2026-12-07: first demo, removal test, CLIP baseline.
- 2026-12-04: clip manifest (3,250 episodes) and labeling field decisions.
