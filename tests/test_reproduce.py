"""Integration tests: shipped data -> shared gap logic -> the results reported in the slides and summary.

They also check that the refactored library reproduces the gap tables produced on the cluster
(demo/data/gaps.csv, written by scripts/make_demo_data.py before the refactor).
"""
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from roboeye import GapRule, compute_gaps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import reproduce  # noqa: E402


def test_config_matches_library_defaults():
    cfg = yaml.safe_load((ROOT / "configs" / "gaps.yaml").read_text())["gap_rule"]
    d = GapRule()
    assert (cfg["threshold"], cfg["min_expected"], cfg["alpha"]) == (d.threshold, d.min_expected, d.alpha)


@pytest.mark.parametrize("batch", ["original", "new"])
@pytest.mark.parametrize("source", ["vlm_32b", "lora_4b", "clip_centered", "objective"])
def test_library_matches_cluster_gap_tables(bundle, demo_data, batch, source):
    ref = pd.read_csv(demo_data / "gaps.csv")
    ref = ref[(ref.batch == batch) & (ref.source == source)].set_index(["condition", "level", "task"])
    tool = "vlm_32b" if source == "objective" else source
    new = compute_gaps(bundle["clips"], tool, [batch]).set_index(["condition", "level", "task"])
    j = ref.join(new, rsuffix="_lib", how="inner")
    assert len(j) == len(ref) > 0
    assert (j["observed"] == j["observed_lib"]).all()
    assert (j["expected"] - j["expected_lib"]).abs().max() < 0.01   # reference rounded to 2 decimals
    assert (j["candidate_gap"] == j["gap"]).all()


def test_reproduce_end_to_end(demo_data, tmp_path):
    s = reproduce.run(demo_data, tmp_path, GapRule())
    # headline numbers from the slides / docs/RESULTS.md
    assert s["gaps_original_vlm_32b"] == 7
    assert s["content_gaps_vlm_32b"] == 4 and s["content_gaps_clip_centered"] == 3
    assert s["shared_with_vlm_32b_clip_centered"] == 0          # VLM and CLIP gap lists do not overlap
    assert s["gaps_A"] == 7 and s["gaps_B"] == 1 and s["shared_A_B"] == 0
    assert s["A_gaps_filled_by_merge"] == 7
    assert s["original_gaps_still_gaps_at_new_sites"] == 0
    assert s["kappa_table_appearance_vlm_32b"] > 0.5 > s["kappa_table_appearance_clip_centered"]
    for f in ["summary.md", "summary.json", "replication_new_sites.csv", "gaps_original_vlm_32b.csv"]:
        assert (tmp_path / f).exists()


def test_open_high_view_is_the_headline_gap(bundle):
    G = compute_gaps(bundle["clips"], "vlm_32b", ["original"]).set_index(["condition", "level", "task"])
    r = G.loc[("elevation", "high", "open")]
    assert r["observed"] == 1 and r["expected"] == pytest.approx(11.45, abs=0.05)
    assert r["category"] == "not_explained_by_site" and r["q"] < 0.01


def test_cli_reports_missing_data(tmp_path):
    with pytest.raises(SystemExit, match="clips.parquet"):
        reproduce.main(["--data", str(tmp_path), "--out", str(tmp_path / "out")])


def test_sample_inputs_match_the_library(bundle):
    """demo/sample_inputs.json documents what the app shows; keep it in sync with the gap rule."""
    import json
    cases = json.loads((ROOT / "demo" / "sample_inputs.json").read_text(encoding="utf-8"))["cases"]
    for c in cases:
        s = c["settings"]
        if "expected_gap_cards" not in c:
            continue
        G = compute_gaps(bundle["clips"], s["labeler"], [s["dataset"]])
        G = G[G["gap"] & (G["task_n"] >= s["min_task_clips"])]
        got = {(r.task, r.condition, r.level, r.category) for r in G.itertuples()}
        want = {(g["task"], g["condition"], g["level"], g["verdict"]) for g in c["expected_gap_cards"]}
        assert got == want, c["description"]


def test_make_figures_writes_four_pngs(tmp_path):
    import make_figures
    make_figures.main(["--out", str(tmp_path)])
    names = sorted(p.name for p in tmp_path.glob("*.png"))
    assert names == ["figA_accuracy_human300.png", "figB_removal_experiment.png",
                     "figC_gap_replication.png", "figD_lora_vs_32b.png"]
    assert all((tmp_path / n).stat().st_size > 20_000 for n in names)
