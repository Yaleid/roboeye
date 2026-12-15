"""Demo smoke tests: run demo/app.py headless with Streamlit's AppTest and check that it renders."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "demo" / "app.py")
TIMEOUT = 120


def run_app(**env):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    return at.run()


def test_app_renders_without_exceptions():
    at = run_app()
    assert not at.exception, at.exception
    assert len(at.tabs) == 6
    assert any("candidate gaps" in m.value for m in at.markdown) or any(
        "candidate gaps" in h.value for h in at.subheader
    )


@pytest.mark.parametrize("tool", ["lora_4b", "clip_centered"])
def test_switching_labeler(tool):
    at = run_app()
    at.sidebar.radio[1].set_value(tool).run()
    assert not at.exception, at.exception


def test_chinese_ui():
    at = run_app()
    at.sidebar.radio[0].set_value("中文").run()
    assert not at.exception, at.exception


def test_slider_and_second_dataset():
    at = run_app()
    at.sidebar.slider[0].set_value(10).run()
    assert not at.exception
    at.sidebar.selectbox[0].set_value("new").run()
    assert not at.exception, at.exception


def test_missing_data_shows_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOEYE_DATA", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert at.error and "clips.parquet" in at.error[0].value
