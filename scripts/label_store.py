"""Read per-clip VLM labels from the cluster's JSONL files, or, when those are absent (e.g. a fresh clone of the
repository), from the compact tables shipped in data/labels/.

    read_labels("<RE>/results/labels/v1/<run>.jsonl")   -> {episode_index: parsed answer dict}
    read_labels("<RE>/results/variants/<model>/L2.jsonl") -> {episode_index: {"lighting": ...}}

Only valid answers are returned, exactly as the original loaders did. The compact tables keep the parsed fields
used by the analysis (see scripts/compact_labels.py), not the model's raw text.
"""
import json
import os
import re
from functools import lru_cache

import pandas as pd

MAIN = re.compile(r"^(?P<root>.*)/results/labels/v1/(?P<run>[^/]+)\.jsonl$")
L2 = re.compile(r"^(?P<root>.*)/results/variants/(?P<run>[^/]+)/L2\.jsonl$")
MAIN_FIELDS = ["lighting", "table_appearance", "distractors", "target_placement", "camera_elevation", "target_reach",
               "scene_type", "outcome"]


@lru_cache(maxsize=4)
def _table(path):
    return pd.read_parquet(path) if os.path.exists(path) else None


def _from_table(table, run, fields):
    if table is None:
        return {}
    t = table[(table["run"] == run) & table["valid"]]
    return {int(e): {f: (None if pd.isna(v) else v) for f, v in zip(fields, vals)}
            for e, *vals in t[["episode_index"] + fields].itertuples(index=False)}


def read_labels(path):
    path = os.path.abspath(path)
    if os.path.exists(path):
        out = {}
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("valid") and r.get("parsed"):
                out[r["episode_index"]] = r["parsed"]
        return out
    m = MAIN.match(path)
    if m:
        return _from_table(_table(f"{m['root']}/data/labels/vlm_labels_v1.parquet"), m["run"], MAIN_FIELDS)
    m = L2.match(path)
    if m:
        return _from_table(_table(f"{m['root']}/data/labels/vlm_lighting_l2.parquet"), m["run"], ["lighting"])
    return {}
