"""把 Lingwei 的任务表 (04, 动作+物体, 680 组) 合并到 "动作层" (任务大类), 作为缺口矩阵的任务维度。
参照 DROID 论文的做法 (先抽动词, 再合并同义动词)。合并表在看缺口结果之前写定, 之后不改:
  - 动词取 Lingwei 表里的 verb; 他标为 needs_review 的 (多为多步指令), 退回用指令第一个词 (source=first_word)
  - 按下面的 FAMILY 合并同义动词; 不在表里的动词, 若出现 >= MIN_N 次就单独成类, 否则归 other
  - Lingwei 的细粒度 task_group 保留在 task_fine 列 (demo 展示细节用)
输入: data/task_table.parquet (Lingwei, 04_task_parsing), data/manifest.parquet
输出: data/task_family.parquet: episode_index, task_group (= 任务大类), verb, task_fine, source
用法: python scripts/make_task_family.py"""
import os
import re

import pandas as pd

RE = os.environ["RE"]
MIN_N = 20
FAMILY = {
    "pick-place": ["pick-place", "pick", "take", "remove", "get", "grab", "lift", "put", "place", "transfer", "insert",
                   "drop", "hand", "retrieve", "collect", "fetch", "bring", "return", "set", "throw", "load", "unload"],
    "move": ["move", "slide", "shift", "drag", "reposition", "relocate", "position", "align", "arrange", "straighten"],
    "push": ["push"],
    "pull": ["pull"],
    "open": ["open", "open+close", "unzip", "uncap", "unlock"],
    "close": ["close", "shut", "close+open", "zip", "cap", "lock"],
    "turn": ["turn", "rotate", "twist", "flip", "spin", "switch", "screw", "unscrew"],
    "press": ["press", "click", "tap", "hit"],
    "pour": ["pour", "empty", "fill", "scoop"],
    "fold": ["fold", "unfold", "roll", "unroll", "crumple"],
    "stack": ["stack", "unstack"],
    "wipe": ["wipe", "clean", "sweep", "brush", "scrub", "erase", "dust"],
    "hang": ["hang"],
    "cover": ["cover", "uncover"],
    "plug": ["plug", "unplug"],
}
V2F = {v: f for f, vs in FAMILY.items() for v in vs}

tt = pd.read_parquet(f"{RE}/data/task_table.parquet")
man = pd.read_parquet(f"{RE}/data/manifest.parquet")[["episode_index", "language_instruction"]]
d = tt.merge(man, on="episode_index", how="left")
first = d["language_instruction"].fillna("").str.lower().str.extract(r"^\s*([a-z]+)")[0]
d["source"] = d["verb"].notna().map({True: "lingwei", False: "first_word"})
d["verb_used"] = d["verb"].fillna(first).str.lower()
d["family"] = d["verb_used"].map(V2F)
rest = d.loc[d["family"].isna(), "verb_used"].value_counts()
keep = set(rest[rest >= MIN_N].index)
d.loc[d["family"].isna(), "family"] = d.loc[d["family"].isna(), "verb_used"].map(lambda v: v if v in keep else "other")
out = d.rename(columns={"task_group": "task_fine"})[["episode_index", "family", "verb_used", "task_fine", "source"]] \
    .rename(columns={"family": "task_group", "verb_used": "verb"})
out.to_parquet(f"{RE}/data/task_family.parquet", index=False)
vc = out["task_group"].value_counts()
print(f"片段 {len(out)} | 任务大类 {len(vc)} 个 | 来源: {out['source'].value_counts().to_dict()}")
print(f">=30 个片段的大类: {(vc >= 30).sum()} 个, 覆盖 {vc[vc >= 30].sum()} 个片段")
print(vc.to_string())
print("\n归入 other 的动词 (前 20):", d.loc[d["family"] == "other", "verb_used"].value_counts().head(20).to_dict())
