"""挑出正式人工标注用的 300 个片段 (Model 层评测的真值集), 写到 data/human300_ids.parquet。
- 每个采集地点 50 个: 有失败样本的地点取 42 条主样本 + 8 条失败样本, 403 Fairmont 取 50 条主样本。
- 排除 pilot 的 58 个片段: pilot 用来调 prompt, 再拿来评测会高估准确率。
- 之后 LoRA 留出 1-2 个地点做测试时, 每个地点都有 50 个人工标注可用。"""
import os

import pandas as pd

RE = os.environ["RE"]
SEED = 7
man = pd.read_parquet(f"{RE}/data/manifest.parquet")
pilot = set(pd.read_parquet(f"{RE}/data/pilot_ids.parquet")["episode_index"].astype(int))
man = man[~man["episode_index"].astype(int).isin(pilot)]
parts = []
for s, g in man.groupby("subset"):
    fail = g[g["no_task"]]
    n_fail = min(8, len(fail))
    parts.append(fail.sample(n_fail, random_state=SEED))
    parts.append(g[~g["no_task"]].sample(50 - n_fail, random_state=SEED))
sel = pd.concat(parts)[["episode_index", "subset", "no_task", "is_episode_successful",
                       "language_instruction"]].sample(frac=1, random_state=SEED).reset_index(drop=True)
out = f"{RE}/data/human300_ids.parquet"
sel.to_parquet(out, index=False)
print(f"已选 {len(sel)} 个片段 -> {out}")
print(sel.groupby(["subset", "no_task"]).size().unstack(fill_value=0).to_string())
print("与 pilot 重叠:", len(set(sel["episode_index"].astype(int)) & pilot))
