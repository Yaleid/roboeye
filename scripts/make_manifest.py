"""第 2 步: 从 episode 总表抽样, 生成片段清单 data/manifest.parquet。
主样本: 取"有指令"episode 最多的前 K 栋楼, 每栋随机抽 N 条 (DROID 只给成功的 episode 标了指令)。
失败样本: 每栋再抽 F 条失败 episode (没有指令, 标记 no_task=True), 只用于结果字段评测和条件标注,
          不进入 任务×条件 缺口矩阵。
另外加两组随机对半拆分 (null_split_1/2, 只在主样本内), 用作噪声对照。"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--buildings", type=int, default=6)
ap.add_argument("--per-building", type=int, default=500)
ap.add_argument("--fail-per-building", type=int, default=50)
ap.add_argument("--min-len", type=int, default=45, help="最短帧数 (15fps, 45 帧=3 秒)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

RE = os.environ["RE"]
CAM = "exterior_1_left"
ep = pd.read_parquet(f"{RE}/data/droid360_episodes.parquet")
fcol = f"videos/observation.images.{CAM}/file_index"
base = ep[ep[fcol].notna() & (ep["length"] >= args.min_len) & (ep["building"] != "N/A")].copy()
ok = base[base["has_instruction"]]
fail = base[~base["is_episode_successful"].astype(bool)]
print(f"可用: 有指令 {len(ok)} | 失败 {len(fail)} | 总表 {len(ep)}")
print("失败 episode 中有指令的比例:", round(fail["has_instruction"].mean(), 3))

top = ok.groupby("building").size().sort_values(ascending=False).head(args.buildings)
print("选中的楼:\n" + top.to_string())

parts = []
for b in top.index:
    sub = ok[ok["building"] == b]
    s = sub.sample(min(args.per_building, len(sub)), random_state=args.seed).assign(no_task=False)
    parts.append(s)
    fsub = fail[(fail["building"] == b) & ~fail["episode_index"].isin(s["episode_index"])]
    if len(fsub):
        parts.append(fsub.sample(min(args.fail_per_building, len(fsub)),
                                 random_state=args.seed).assign(no_task=True))
man = pd.concat(parts, ignore_index=True)
man["subset"] = man["building"]
main_idx = np.flatnonzero(~man["no_task"].to_numpy())
for s in (1, 2):
    lab = np.array(["-"] * len(man), dtype=object)
    perm = np.random.default_rng(1000 + s).permutation(main_idx)
    lab[perm[: len(perm) // 2]] = "A"
    lab[perm[len(perm) // 2:]] = "B"
    man[f"null_split_{s}"] = lab
man["chunk"] = man[f"videos/observation.images.{CAM}/chunk_index"].astype(int)
man["file"] = man[fcol].astype(int)
man["from_ts"] = man[f"videos/observation.images.{CAM}/from_timestamp"].astype(float)
man["to_ts"] = man[f"videos/observation.images.{CAM}/to_timestamp"].astype(float)
out = f"{RE}/data/manifest.parquet"
man.to_parquet(out, index=False)

print(f"\n清单: {len(man)} 条 (主样本 {int((~man['no_task']).sum())}, 失败样本 {int(man['no_task'].sum())}) -> {out}")
summ = man.groupby(["subset", "no_task"]).agg(n=("episode_index", "size"),
                                            succ=("is_episode_successful", "mean"),
                                            collectors=("collector_id", "nunique"),
                                            minutes=("length", lambda x: round(x.sum() / 15 / 60, 1)))
print(summ.to_string())
print("随机拆分:", man["null_split_1"].value_counts().to_dict(), man["null_split_2"].value_counts().to_dict())
