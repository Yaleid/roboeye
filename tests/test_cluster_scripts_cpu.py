"""The cluster analysis scripts read labels through scripts/label_store.py, which falls back to the compact tables
in data/labels/ when the raw JSONL files are absent. These tests check that fallback on a fresh clone."""

from pathlib import Path

import pandas as pd
import pytest
from label_store import read_labels

ROOT = Path(__file__).resolve().parent.parent


def test_main_labels_fallback():
    lab = read_labels(str(ROOT / "results/labels/v1/Qwen3-VL-32B-Instruct-FP8__f4.jsonl"))
    assert len(lab) > 3200
    one = next(iter(lab.values()))
    assert {"lighting", "table_appearance", "distractors", "camera_elevation", "target_reach"} <= set(one)


def test_l2_lighting_fallback():
    lab = read_labels(str(ROOT / "results/variants/Qwen3-VL-4B-lora-v1/L2.jsonl"))
    assert len(lab) > 3200 and set(v["lighting"] for v in lab.values()) <= {
        "normal",
        "too_dark",
        "too_bright_or_glare",
        "unclear",
    }


def test_unknown_path_is_empty():
    assert read_labels(str(ROOT / "results/labels/v1/does_not_exist.jsonl")) == {}


def test_cond_sources_rebuilds_the_demo_labels():
    """The unified label table built from the compact files equals the labels shipped in demo/data (VLM, LoRA, metadata)."""
    from cond_sources import load_sources

    T = load_sources(str(ROOT))
    C = pd.read_parquet(ROOT / "demo/data/clips.parquet")
    C = C[C["batch"] == "original"].set_index("episode_index")
    for col in [
        "vlm_32b__lighting",
        "vlm_32b__table_appearance",
        "vlm_32b__distractors",
        "lora_4b__lighting",
        "lora_4b__table_appearance",
        "lora_4b__distractors",
        "objective__elevation",
        "objective__reach",
    ]:
        a = C[col]
        b = T[col].reindex(a.index)
        assert ((a == b) | (a.isna() & b.isna())).all(), col


@pytest.mark.parametrize(
    "name",
    [
        "data/clip_text_scores.parquet",
        "data/lora/split.parquet",
        "data/objective_cosmos.parquet",
        "data/labels/vlm_lighting_l2.parquet",
    ],
)
def test_inputs_for_cpu_reruns_are_shipped(name):
    assert (ROOT / name).exists()
