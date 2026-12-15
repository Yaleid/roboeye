"""第 2 步预探: 只下载 DROID 两个版本的元数据, 看有哪些字段 (不下载视频)。"""
import glob
import json
import os

import pandas as pd
from huggingface_hub import snapshot_download

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 80)

for repo in ["lerobot/droid_1.0.1", "XinxuanLuM/droid_360p"]:
    print("=" * 30, repo)
    try:
        p = snapshot_download(repo, repo_type="dataset",
                              allow_patterns=["meta/*", "meta/**", "README.md"])
    except Exception as e:  # noqa: BLE001
        print("FAILED", type(e).__name__, e)
        continue
    files = [f for f in glob.glob(p + "/meta/**", recursive=True) if os.path.isfile(f)]
    print("meta files:", len(files), "| total MB:",
          round(sum(os.path.getsize(f) for f in files) / 2**20, 1))
    for f in sorted(files)[:15]:
        print("  ", os.path.relpath(f, p), os.path.getsize(f))
    info_path = p + "/meta/info.json"
    if os.path.exists(info_path):
        info = json.load(open(info_path))
        print("info:", {k: v for k, v in info.items() if k != "features"})
        print("features:")
        for k, v in info.get("features", {}).items():
            print("   ", k, v.get("dtype"), v.get("shape"))
    for name in ["tasks.parquet", "tasks.jsonl"]:
        tp = p + "/meta/" + name
        if os.path.exists(tp):
            t = pd.read_parquet(tp) if tp.endswith("parquet") else pd.read_json(tp, lines=True)
            print(name, t.shape)
            print(t.head(10).to_string())
    eps = sorted(glob.glob(p + "/meta/episodes/**/*.parquet", recursive=True))
    if eps:
        df = pd.read_parquet(eps[0])
        print("episodes parquet files:", len(eps), "| first file shape:", df.shape)
        cols = df.columns.tolist()
        print("columns (" + str(len(cols)) + "):", [c for c in cols if not c.startswith("stats/")][:80])
        keep = [c for c in cols if not c.startswith("stats/")][:25]
        print(df[keep].head(3).T.to_string()[:5000])
        for c in cols:
            lc = c.lower()
            if any(k in lc for k in ["lab", "building", "scene", "success", "user", "collector"]):
                print("-- value counts:", c)
                print(df[c].astype(str).value_counts().head(15).to_string())
