"""Load and validate the data bundle used by the demo and the CPU reproduction.

Bundle layout (see data/README.md):
    clips.parquet      one row per clip: ids, site, task_group, batch, and <source>__<condition> labels
    datasets.json      optional: display names of each batch
    human300.parquet   optional: human labels for 300 clips
    accuracy.csv, cost.csv, agreement_new.csv   optional: precomputed tables shown in the demo
    thumbs/<episode:06d>/<k>.webp|jpg           optional: 4 thumbnails per clip
"""

import json
from pathlib import Path

import pandas as pd

from .schema import CONDITIONS, GEOMETRY, LEVELS, METADATA_SOURCE, TOOLS

REQUIRED_COLUMNS = ("episode_index", "batch", "site", "task_group")


class DataError(RuntimeError):
    """Raised when the data bundle is missing or malformed. The message says how to fix it."""


def validate_clips(clips: pd.DataFrame) -> pd.DataFrame:
    """Check required columns, label columns and label values; return the frame unchanged if valid."""
    if not isinstance(clips, pd.DataFrame) or clips.empty:
        raise DataError("clips table is empty")
    missing = [c for c in REQUIRED_COLUMNS if c not in clips.columns]
    if missing:
        raise DataError(f"clips table is missing required columns {missing}")
    if clips["episode_index"].duplicated().any():
        raise DataError("clips table has duplicate episode_index values")
    label_cols = [f"{t}__{c}" for t in TOOLS for c in CONDITIONS if c not in GEOMETRY]
    label_cols += [f"{METADATA_SOURCE}__{c}" for c in GEOMETRY]
    if not any(c in clips.columns for c in label_cols):
        raise DataError("clips table has no label columns (expected names like 'vlm_32b__lighting')")
    for col in label_cols:
        if col not in clips.columns:
            continue
        cond = col.split("__", 1)[1]
        bad = set(clips[col].dropna().unique()) - set(LEVELS[cond])
        if bad:
            raise DataError(f"column {col} has unknown levels {sorted(bad)}; allowed: {LEVELS[cond]}")
    return clips


def _optional(path: Path, reader):
    return reader(path) if path.exists() else None


def load_bundle(data_dir) -> dict:
    """Load the bundle in ``data_dir``. Only clips.parquet is required; other parts are None if absent."""
    d = Path(data_dir)
    clips_path = d / "clips.parquet"
    if not clips_path.exists():
        raise DataError(
            f"{clips_path} not found. The demo data ships in demo/data/; if you moved it, "
            "set ROBOEYE_DATA to the folder that contains clips.parquet (see docs/TUTORIAL.md)."
        )
    try:
        clips = pd.read_parquet(clips_path)
    except Exception as e:  # corrupt file, missing pyarrow, ...
        raise DataError(f"could not read {clips_path}: {e}") from e
    validate_clips(clips)
    reg = []
    if (d / "datasets.json").exists():
        try:
            reg = json.loads((d / "datasets.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise DataError(f"{d / 'datasets.json'} is not valid JSON: {e}") from e
    return dict(
        clips=clips,
        registry={r["id"]: r for r in reg},
        accuracy=_optional(d / "accuracy.csv", pd.read_csv),
        cost=_optional(d / "cost.csv", pd.read_csv),
        human=_optional(d / "human300.parquet", pd.read_parquet),
        agreement=_optional(d / "agreement_new.csv", pd.read_csv),
        thumbs=d / "thumbs",
    )
