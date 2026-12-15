"""用 nvidia/Cosmos3-DROID (640x360) 代替已下线的 droid_360p, 生成新一批片段的清单。
1. 对应: Cosmos 的 3 条指令 (一个字符串, " | " 分隔) 组成的集合 == DROID 总表的 3 条指令集合, 且一一对应、长度相同
   (检查结果: 49,443 个一一对应, 其中 49,440 个长度完全相同)。对应上就知道 DROID 编号、楼、采集者。
2. 新样本: 沿用昨晚 make_manifest_new.py 抽好的 3000 个 (data/manifest_new.parquet, 6 栋新楼),
   只保留能在 Cosmos 中对应上的; 不够的按楼从 Cosmos 里补齐到每栋 500 (同样的规则: 有指令, >= 3 秒)。
3. 桥接样本: 从原来 3250 个里随机取 40 个也能对应上的, 抽同样位置的帧, 用来检查两份数据画面是否一致。
帧单独存到 data/frames_cosmos/ (不碰原来的 data/frames/)。
输出: data/manifest_cosmos.parquet  (episode_index = DROID 编号, 和原清单同一套编号)
用法: python scripts/cosmos_manifest.py"""
import os
import re

import pandas as pd

RE = os.environ["RE"]
PER, N_BRIDGE, SEED = 500, 40, 0
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", str(s).lower()).strip()  # noqa: E731

c = pd.read_parquet(f"{RE}/data/cosmos_episodes.parquet")
c = c[["episode_index", "length", "task", "chunk", "file", "from_ts", "to_ts"]].rename(
    columns={"episode_index": "cosmos_index"})
c["tset"] = c["task"].map(lambda s: "|".join(sorted({norm(x) for x in str(s).split(" | ") if norm(x)})))
d = pd.read_parquet(f"{RE}/data/droid360_episodes.parquet")
cols = ["language_instruction", "language_instruction_2", "language_instruction_3"]
d["tset"] = d[cols].apply(lambda r: "|".join(sorted({norm(x) for x in r if isinstance(x, str) and norm(x)})), axis=1)
d = d[d["tset"] != ""]
m = c.drop_duplicates("tset", keep=False).merge(
    d.drop_duplicates("tset", keep=False)[["tset", "episode_index", "length", "building", "collector_id",
                                           "language_instruction", "is_episode_successful"]],
    on="tset", suffixes=("_c", "_d"))
m = m[m["length_c"] == m["length_d"]].rename(columns={"length_c": "length"}).drop(columns=["length_d"])
print(f"一一对应且长度相同: {len(m)} / Cosmos {len(c)}")
m.drop(columns=["tset"]).to_parquet(f"{RE}/data/cosmos_droid_map.parquet", index=False)

new = pd.read_parquet(f"{RE}/data/manifest_new.parquet")[["episode_index", "subset"]]
old = set(pd.read_parquet(f"{RE}/data/manifest.parquet")["episode_index"].astype(int))
pool = m[(m["length"] >= 45) & ~m["episode_index"].isin(old)]
parts = []
for b, g in new.groupby("subset"):
    keep = pool[pool["episode_index"].isin(g["episode_index"])]
    extra_pool = pool[(pool["building"] == b) & ~pool["episode_index"].isin(keep["episode_index"])]
    need = max(PER - len(keep), 0)
    extra = extra_pool.sample(min(need, len(extra_pool)), random_state=SEED)
    print(f"  {b}: 原抽样中对应上 {len(keep)}/{len(g)}, 补 {len(extra)} -> {len(keep) + len(extra)}")
    parts += [keep.assign(source="new"), extra.assign(source="new_topup")]
bridge = m[m["episode_index"].isin(old)].sample(N_BRIDGE, random_state=SEED).assign(source="bridge")
man = pd.concat(parts + [bridge], ignore_index=True)
man["subset"] = man["building"]
man["no_task"] = False
assert man["episode_index"].is_unique
man.to_parquet(f"{RE}/data/manifest_cosmos.parquet", index=False)
print(f"\n清单: {len(man)} 条 -> data/manifest_cosmos.parquet | 来源: {man['source'].value_counts().to_dict()}")
print(man[man.source != "bridge"].groupby("subset").agg(n=("episode_index", "size"),
      collectors=("collector_id", "nunique"), minutes=("length", lambda x: round(x.sum() / 15 / 60, 1))).to_string())
print(f"视频文件数: {man.groupby(['chunk', 'file']).ngroups}")
