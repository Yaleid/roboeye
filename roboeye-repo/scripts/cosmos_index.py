"""新数据源 nvidia/Cosmos3-DROID (640x360, 和原来 droid_360p 同分辨率) 的 episode 总表。
问题: 它的 episodes 表没有采集地点 (building) / 采集者字段, 编号也和我们原来的不一样。
办法: 用 (episode 长度 + 指令文字) 去匹配我们已有的 DROID 总表 data/droid360_episodes.parquet
      (那张表来自 droid_1.0.1 的表格数据, 有 building / collector / 指令)。
      匹配上的 episode 就知道它属于哪栋楼, 也能排除我们已经用过的 3250 个片段。
输出: data/cosmos_episodes.parquet  (cosmos 编号, 视频位置, 匹配到的 droid 编号, building, collector)
用法: python scripts/cosmos_index.py   (要下载约 400 MB 的 episodes 元数据, 1-3 分钟)"""
import os
import re

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

RE = os.environ["RE"]
R = "nvidia/Cosmos3-DROID"
CAM = "observation.image.exterior_image_1_left"
fs = HfApi().list_repo_files(R, repo_type="dataset")
files = sorted(f for f in fs if f.startswith("success/meta/episodes/") and f.endswith(".parquet"))
keep = ["episode_index", "tasks", "length"] + [f"videos/{CAM}/{k}" for k in
                                                ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
first = pd.read_parquet(hf_hub_download(R, files[0], repo_type="dataset"))
other = [c for c in first.columns if not c.startswith("stats/") and c not in keep]
print("除统计量和已用列以外的其他列:", other)
parts = [first[keep]] + [pd.read_parquet(hf_hub_download(R, f, repo_type="dataset"), columns=keep) for f in files[1:]]
cos = pd.concat(parts, ignore_index=True)
print(f"Cosmos 成功 episode: {len(cos)}")


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", str(s).lower()).strip()


def first_task(t):
    t = list(t) if not isinstance(t, str) else t.split(" | ")
    return norm(t[0]) if len(t) else ""


cos["task0"] = cos["tasks"].map(first_task)
cos["task_set"] = cos["tasks"].map(lambda t: "|".join(sorted(norm(x) for x in (list(t) if not isinstance(t, str) else t.split(" | ")))))
dr = pd.read_parquet(f"{RE}/data/droid360_episodes.parquet")
print("DROID 总表:", len(dr), "条 | 列:", [c for c in dr.columns if not c.startswith("videos/")][:20])
icols = [c for c in ("language_instruction", "language_instruction_2", "language_instruction_3") if c in dr.columns]
dr["task_set"] = dr[icols].apply(lambda r: "|".join(sorted(norm(x) for x in r if isinstance(x, str) and x.strip())), axis=1)
dr["task0"] = dr[icols[0]].map(norm)

res = {}
for key in (["length", "task_set"], ["length", "task0"]):
    d = dr[dr["task0"] != ""].drop_duplicates(key, keep=False)  # 只用唯一能对上的
    m = cos.merge(d[key + ["episode_index", "building", "collector_id"]].rename(columns={"episode_index": "droid_index"}),
                  on=key, how="left")
    res[tuple(key)] = m
    print(f"按 {key} 匹配: {m['droid_index'].notna().mean():.1%} 匹配上")
best = max(res.values(), key=lambda m: m["droid_index"].notna().sum())
used = set(pd.read_parquet(f"{RE}/data/manifest.parquet")["episode_index"].astype(int))
best["used_before"] = best["droid_index"].isin(used)
best = best.rename(columns={f"videos/{CAM}/chunk_index": "chunk", f"videos/{CAM}/file_index": "file",
                            f"videos/{CAM}/from_timestamp": "from_ts", f"videos/{CAM}/to_timestamp": "to_ts"})
best = best.drop(columns=["tasks"]).assign(task=cos["tasks"].map(lambda t: list(t)[0] if len(t) else ""))
best.to_parquet(f"{RE}/data/cosmos_episodes.parquet", index=False)
print(f"\n已写入 data/cosmos_episodes.parquet | 匹配上 {best['droid_index'].notna().sum()} | 其中用过的 {int(best['used_before'].sum())}")
print("匹配上的 episode 按楼 (前 20):\n" + best.groupby("building").size().sort_values(ascending=False).head(20).to_string())
print("\n原 6 栋楼在 Cosmos 中的数量:", best[best["building"].isin(['403 Fairmont', 'Autolab', 'BAIR', 'Gates', 'KAIST', 'TRI'])]
      .groupby("building").size().to_dict())
