"""新的一批片段 (约 3000 个), 来自原清单之外的 6 个采集地点 (楼)。
和 make_manifest.py 的规则一致: 只取有指令的成功 episode, 长度 >= 3 秒, 外部相机有视频;
排除原清单 data/manifest.parquet 已用过的楼, 取剩下有指令 episode 最多的前 6 栋, 每栋随机 500 条。
不加失败样本 (这批只用于缺口分析和规模展示, 没有人工标注)。
输出: data/manifest_new.parquet (原 data/manifest.parquet 不动)
用法: python scripts/make_manifest_new.py [--buildings 6] [--per-building 500]"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--buildings", type=int, default=6)
ap.add_argument("--per-building", type=int, default=500)
ap.add_argument("--min-len", type=int, default=45)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

RE = os.environ["RE"]
CAM = "exterior_1_left"
ep = pd.read_parquet(f"{RE}/data/droid360_episodes.parquet")
old = pd.read_parquet(f"{RE}/data/manifest.parquet")
used = set(old["subset"].astype(str))
fcol = f"videos/observation.images.{CAM}/file_index"
base = ep[ep[fcol].notna() & (ep["length"] >= args.min_len) & (ep["building"] != "N/A")].copy()
ok = base[base["has_instruction"] & ~base["building"].astype(str).isin(used)
          & ~base["episode_index"].isin(old["episode_index"])]
print("原清单的楼:", sorted(used))
top = ok.groupby("building").size().sort_values(ascending=False).head(args.buildings)
print("新选中的楼 (有指令 episode 数):\n" + top.to_string())

man = pd.concat([ok[ok["building"] == b].sample(min(args.per_building, int(n)), random_state=args.seed)
                 for b, n in top.items()], ignore_index=True)
man["no_task"] = False
man["subset"] = man["building"]
man["chunk"] = man[f"videos/observation.images.{CAM}/chunk_index"].astype(int)
man["file"] = man[fcol].astype(int)
man["from_ts"] = man[f"videos/observation.images.{CAM}/from_timestamp"].astype(float)
man["to_ts"] = man[f"videos/observation.images.{CAM}/to_timestamp"].astype(float)
assert not man["episode_index"].isin(old["episode_index"]).any()
out = f"{RE}/data/manifest_new.parquet"
man.to_parquet(out, index=False)
print(f"\n新清单: {len(man)} 条 -> {out}")
print(man.groupby("subset").agg(n=("episode_index", "size"), collectors=("collector_id", "nunique"),
                                minutes=("length", lambda x: round(x.sum() / 15 / 60, 1))).to_string())
print(f"视频文件数: {man.groupby(['chunk', 'file']).ngroups} | 总时长 {man['length'].sum() / 15 / 3600:.2f} 小时")
