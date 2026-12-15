"""Compact the per-clip VLM label files into one small table that ships with the repo.

Usage (on the cluster): python scripts/compact_labels.py [--src $RE/results/labels/v1] [--out data/labels/vlm_labels_v1.parquet]
                                                         [--l2-src $RE/results/variants] [--l2-out data/labels/vlm_lighting_l2.parquet]
Input: results/labels/v1/<model>[_cosmos]__f<frames>[_rerun1].jsonl (one JSON object per clip, written by label_grid.py)
       results/variants/<run>/L2.jsonl (separate lighting prompt, written by run_variants.py)
Output: one row per (run, clip) with the parsed answers; the raw model text is dropped (142 MB -> 0.2 MB).
Used by experiments/eval_human_labels.py and, through scripts/label_store.py, by the cluster analysis scripts.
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
ap.add_argument("--l2-src", default=os.path.join(os.environ.get("RE", "."), "results", "variants"))
ap.add_argument("--l2-out", default="data/labels/vlm_lighting_l2.parquet")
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

rows = []
for p in sorted(glob.glob(os.path.join(a.l2_src, "*", "L2.jsonl"))):
    run = os.path.basename(os.path.dirname(p))
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        d = r.get("parsed") or {}
        rows.append(dict(run=run, episode_index=int(r["episode_index"]), valid=bool(r.get("valid")) and bool(r.get("parsed")),
                         lighting=d.get("lighting")))
if rows:
    L = pd.DataFrame(rows)
    L["run"], L["lighting"] = L["run"].astype("category"), L["lighting"].astype("category")
    L.to_parquet(a.l2_out, index=False, compression="zstd")
    print(f"{len(L)} rows from {L['run'].nunique()} L2 runs -> {a.l2_out}")
