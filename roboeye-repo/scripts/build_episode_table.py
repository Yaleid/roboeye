"""第 2 步: 建 DROID-360p 的 episode 总表 (每个 episode 一行), 供分层抽样和按楼拆子集使用。
只下载 meta/ 和 data/ (数值和文本, 不含视频)。"""
import glob
import os

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO = "XinxuanLuM/droid_360p"
RE = os.environ["RE"]
OUT = f"{RE}/data/droid360_episodes.parquet"
pd.set_option("display.width", 200)

p = snapshot_download(REPO, repo_type="dataset", allow_patterns=["meta/**", "data/**", "README.md"])
print("local snapshot:", p)
readme = os.path.join(p, "README.md")
if os.path.exists(readme):
    txt = open(readme, encoding="utf-8").read()
    print("README head:\n", "\n".join(txt.splitlines()[:40]))

cols = ["episode_index", "frame_index", "building", "collector_id", "date", "task_category",
        "is_episode_successful", "language_instruction", "language_instruction_2",
        "language_instruction_3"]
parts = []
files = sorted(glob.glob(p + "/data/**/*.parquet", recursive=True))
print("data files:", len(files))
for i, f in enumerate(files):
    avail = pq.ParquetFile(f).schema_arrow.names
    t = pq.read_table(f, columns=[c for c in cols if c in avail]).to_pandas()
    parts.append(t[t["frame_index"] == 0].drop(columns="frame_index"))
    if i % 20 == 0:
        print(f"  scanned {i+1}/{len(files)}")
ep = pd.concat(parts, ignore_index=True)

mcols = ["episode_index", "length"] + [f"videos/observation.images.{c}/{k}"
         for c in ["exterior_1_left", "exterior_2_left", "wrist_left"]
         for k in ["chunk_index", "file_index", "from_timestamp", "to_timestamp"]]
meta = pd.concat([pd.read_parquet(f, columns=mcols)
                  for f in sorted(glob.glob(p + "/meta/episodes/**/*.parquet", recursive=True))],
                 ignore_index=True)
ep = ep.merge(meta, on="episode_index", how="left")
ep["has_instruction"] = ep["language_instruction"].fillna("").str.strip().ne("")
ep.to_parquet(OUT, index=False)
print("saved", OUT, ep.shape)

print("\n=== 总体")
print("episodes:", len(ep), "| buildings:", ep["building"].nunique(),
      "| collectors:", ep["collector_id"].nunique())
print("success rate:", round(ep["is_episode_successful"].mean(), 3))
print("has instruction:", round(ep["has_instruction"].mean(), 3))
print("\n=== task_category")
print(ep["task_category"].value_counts().head(30).to_string())
print("\n=== 每栋楼 episode 数 (前 30)")
b = ep.groupby("building").agg(n=("episode_index", "size"),
                               succ=("is_episode_successful", "mean"),
                               instr=("has_instruction", "mean"),
                               collectors=("collector_id", "nunique"),
                               first=("date", "min"), last=("date", "max"))
print(b.sort_values("n", ascending=False).head(30).to_string())
print("\n楼的数量: >=500 条:", int((b["n"] >= 500).sum()), "| >=1000 条:", int((b["n"] >= 1000).sum()),
      "| >=2000 条:", int((b["n"] >= 2000).sum()))
print("\n=== 有指令且成功的 episode, 每栋楼数量 (前 15)")
ok = ep[ep["has_instruction"]]
print(ok.groupby("building").size().sort_values(ascending=False).head(15).to_string())
print("\n=== 指令示例 (随机 15 条)")
print(ok["language_instruction"].sample(15, random_state=0).to_string())
