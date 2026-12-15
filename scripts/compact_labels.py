"""Compact the per-clip VLM label files into one small table that ships with the repo.

Usage (on the cluster): python scripts/compact_labels.py [--src $RE/results/labels/v1] [--out data/labels/vlm_labels_v1.parquet]
Input: results/labels/v1/<model>[_cosmos]__f<frames>[_rerun1].jsonl (one JSON object per clip, written by label_grid.py)
Output: one row per (run, clip) with the parsed answers; the raw model text is dropped (142 MB -> 0.2 MB).
Used by experiments/eval_human_labels.py.
"""
import argparse
import glob
import json
import os
import re

import pandas as pd

FIELDS = ["lighting", "table_appearance", "distractors", "target_placement", "camera_elevation", "target_reach",
          "scene_type", "outcome"]

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=os.path.join(os.environ.get("RE", "."), "results", "labels", "v1"))
ap.add_argument("--out", default="data/labels/vlm_labels_v1.parquet")
a = ap.parse_args()
rows = []
for p in sorted(glob.glob(os.path.join(a.src, "*.jsonl"))):
    name = os.path.basename(p)[:-6]
    m = re.match(r"(.+?)(_cosmos)?__f(\d)(_rerun1)?$", name)
    if not m:
        continue
    model, cosmos, nf, rerun = m.groups()
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        d = r.get("parsed") or {}
        rows.append(dict(run=name, model=model, batch="new" if cosmos else "original", n_frames=int(nf),
                         rerun=bool(rerun), episode_index=int(r["episode_index"]), valid=bool(r.get("valid")),
                         **{f: d.get(f) for f in FIELDS}))
D = pd.DataFrame(rows)
for c in FIELDS + ["run", "model", "batch"]:
    D[c] = D[c].astype("category")
os.makedirs(os.path.dirname(a.out), exist_ok=True)
D.to_parquet(a.out, index=False, compression="zstd")
print(f"{len(D)} rows from {D['run'].nunique()} runs -> {a.out}")
