# Architecture

## Pipeline

```mermaid
flowchart LR
    A[DROID clips<br/>manifest, 4 frames each] --> B1[Content labels<br/>Qwen3-VL-32B, 4 frames]
    A --> B2[Lighting label<br/>Qwen3-VL-32B, 1 frame,<br/>describe then judge]
    A --> B3[Geometry<br/>robot metadata:<br/>camera pitch, reach]
    B1 --> D[(clips.parquet<br/>one row per clip,<br/>one column per source × condition)]
    B2 --> D
    B3 --> D
    C1[Baseline: CLIP text matching] --> D
    C2[Distilled: 4B + LoRA] --> D
    T[Task families<br/>instruction parsing] --> D
    D --> G[Gap rule<br/>src/roboeye/gaps.py]
    G --> V[Verdict per gap<br/>site-adjusted check]
    V --> UI[Demo<br/>demo/app.py]
    V --> R[Reproduction<br/>experiments/reproduce.py]
    H[300 human labels] --> E[Evaluation<br/>kappa, removal test]
    D --> E
```

The GPU stages (left) run once on the cluster and write label tables. Everything to the right of
`clips.parquet` is CPU-only, deterministic and shared by the demo, the reproduction script and the tests.

## Code layout and interfaces

| Module | Responsibility | Main interface |
| --- | --- | --- |
| `src/roboeye/schema.py` | Condition names, ordered levels, label sources, verdict categories | `LEVELS`, `GEOMETRY`, `TOOLS`, `Category`, `label_column(condition, tool)` |
| `src/roboeye/io.py` | Load and validate a data bundle; turn every malformed input into a `DataError` with a fix-it message | `load_bundle(dir) -> dict`, `validate_clips(df)` |
| `src/roboeye/gaps.py` | The gap rule: expected counts, binomial test, Benjamini-Hochberg, site-adjusted expectation, verdict | `GapRule(threshold, min_expected, alpha)`, `compute_gaps(clips, tool, batches, rule) -> DataFrame` |
| `src/roboeye/metrics.py` | Agreement with human labels | `cohen_kappa(a, b)`, `bootstrap_ci(a, b, groups)` |
| `demo/app.py` | Streamlit UI only: widgets, charts, translations. Calls `load_bundle` and `compute_gaps`; caches by data path | — |
| `experiments/reproduce.py` | CPU reproduction of the reported gap results from a bundle | `run(data_dir, out_dir, rule) -> summary dict`; CLI |
| `scripts/` | Cluster pipeline (labeling, evaluation, LoRA, CLIP, removal test, new sites); writes the bundle via `make_demo_data.py` | see [scripts/README.md](../scripts/README.md) |

`compute_gaps` returns one row per task × condition-level cell:
`condition, level, task, task_n, observed, expected, ratio, gap, p, q, E_site, ratio_site, sites, category`.

## The gap rule

For a dataset (or several merged) and one labeler:

1. **Expected** = clips of the task × share of the level among all labeled clips.
2. **Candidate gap**: expected ≥ 5 and observed / expected < 0.25.
3. **Significance**: one-sided binomial test, P(X ≤ observed), Benjamini-Hochberg over all cells with expected ≥ 5 (167 cells in A).
4. **Site-adjusted expectation**: Σ over sites of (task clips at the site × level share at that site).
5. **Verdict** for each candidate:
   - *implied by task*: listed by hand in `schema.TASK_INHERENT` (stacking needs several objects, so "few clutter" is naturally rare);
   - *not enough evidence*: q ≥ 0.05;
   - *site-caused*: observed / site-adjusted expected ≥ 0.25, i.e. the sites that did the task simply lack the condition (fix: collect at a site where it is common);
   - *not explained by site*: otherwise (every site lacks it; fix: collect it on purpose).

The rule was fixed before looking at gap results. `configs/gaps.yaml` holds the parameters; a test checks they
match the library defaults, and `experiments/reproduce.py --config` can try others. The removal test in
`results/removal_v2/` shows the method ranking does not change for thresholds 0.10–0.50.

## Design choices (and the evidence behind them)

| Choice | Why | Evidence |
| --- | --- | --- |
| Pick the labeling tool per kind of condition | No single tool is good at everything | below |
| Content (table, clutter) → VLM, 4 frames | CLIP is near chance; 1 frame cannot show the action's result | kappa 0.67 vs 0.17; placement accuracy 0.14 / 0.72 / 0.81 / 0.82 with 1 / 2 / 4 / 7 frames |
| Lighting → separate VLM call, 1 frame, describe first | Asked inside the long prompt, the model ignored lighting | dark-clip recall 0.42 (long prompt) → 0.67 (separate) → 0.83 (describe first), dev set |
| Geometry → robot metadata, not a model | VLM answers barely correlate with the real camera angle and flip with wording | Spearman 0.07 (32B) and 0.05 (CLIP); rewording flipped 100% of answers on the dev set |
| Binary lighting (normal / too dark) | Glare is almost absent in DROID | dev set and human labels |
| Gap = ratio + significance + site check | A low count alone cannot tell chance or site effects from a real gap (TA feedback: explain *why*) | 7 gaps split into 4 verdicts; site-caused gaps vanish at new sites |
| Distill 32B → 4B with LoRA | 32B needs 2 GPUs; a 4B student is 6.7× cheaper | same kappa as 32B, stable across seeds and unseen sites |
| Split train / eval by scene | Clips from one scene look alike | 3,250 clips come from only 432 scenes |
| Demo reads precomputed labels, recomputes gaps live | Live VLM calls would need a GPU at demo time; the gap rule is cheap | the whole demo runs on a laptop CPU |
| One gap implementation in `src/` | The demo, `reproduce.py` and the tests must agree | `tests/test_reproduce.py` checks the library against the cluster's own gap tables |

## Error handling

- Bad or missing data → `DataError` with the reason and the fix (e.g. "set ROBOEYE_DATA"); the demo shows it in
  a red box and stops instead of crashing; `reproduce.py` exits with `error: …`.
- Invalid rule parameters → `ValueError` from `GapRule`.
- Unknown condition or tool names → `ValueError` from `label_column`.
- Missing optional files (human labels, accuracy, cost, thumbnails) → the related panel is hidden, the rest works.
- Cluster side: VLM outputs are decoded with a JSON schema (vLLM structured output); invalid or "unclear" answers
  are treated as missing labels, never guessed.
