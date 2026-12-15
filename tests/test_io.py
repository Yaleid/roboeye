"""Unit tests for data loading and validation (src/roboeye/io.py): invalid inputs give clear errors."""
import shutil

import pandas as pd
import pytest

from roboeye import CONDITIONS, LEVELS, DataError, load_bundle, validate_clips
from roboeye.metrics import bootstrap_ci, cohen_kappa


def good():
    return pd.DataFrame(dict(episode_index=[1, 2], batch="a", site="S", task_group="open",
                             vlm_32b__lighting=["normal", "too_dark"]))


def test_valid_frame_passes():
    assert validate_clips(good()) is not None


def test_missing_required_column():
    with pytest.raises(DataError, match="task_group"):
        validate_clips(good().drop(columns="task_group"))


def test_duplicate_ids():
    df = good()
    df["episode_index"] = 1
    with pytest.raises(DataError, match="duplicate"):
        validate_clips(df)


def test_unknown_level():
    df = good()
    df.loc[0, "vlm_32b__lighting"] = "bright"
    with pytest.raises(DataError, match="unknown levels"):
        validate_clips(df)


def test_no_label_columns():
    with pytest.raises(DataError, match="no label columns"):
        validate_clips(good().drop(columns="vlm_32b__lighting"))


def test_empty_frame():
    with pytest.raises(DataError):
        validate_clips(pd.DataFrame())


def test_missing_bundle_folder(tmp_path):
    with pytest.raises(DataError, match="ROBOEYE_DATA"):
        load_bundle(tmp_path)


def test_corrupt_parquet(tmp_path):
    (tmp_path / "clips.parquet").write_text("not a parquet file")
    with pytest.raises(DataError, match="could not read"):
        load_bundle(tmp_path)


def test_bad_registry_json(tmp_path, demo_data):
    shutil.copy(demo_data / "clips.parquet", tmp_path / "clips.parquet")
    (tmp_path / "datasets.json").write_text("{oops")
    with pytest.raises(DataError, match="not valid JSON"):
        load_bundle(tmp_path)


def test_optional_parts_may_be_missing(tmp_path, demo_data):
    shutil.copy(demo_data / "clips.parquet", tmp_path / "clips.parquet")
    b = load_bundle(tmp_path)
    assert b["human"] is None and b["accuracy"] is None and len(b["clips"]) > 0


def test_shipped_demo_data_is_valid(bundle):
    c = bundle["clips"]
    assert len(c) == 6000 and set(c["batch"]) == {"original", "new"}
    assert set(CONDITIONS) == set(LEVELS)


def test_kappa_basics():
    assert cohen_kappa(list("aabb"), list("aabb")) == pytest.approx(1.0)
    assert cohen_kappa(list("abab"), list("baba")) < 0
    assert cohen_kappa(["a", "b", None], ["a", "b", "b"]) == pytest.approx(1.0)  # missing pairs dropped


def test_bootstrap_ci_contains_point_estimate():
    a = list("aabbaabbab") * 5
    b = list("aabbaabbba") * 5
    lo, hi = bootstrap_ci(a, b, groups=[i // 5 for i in range(50)], n_boot=200)
    assert lo <= cohen_kappa(a, b) <= hi
