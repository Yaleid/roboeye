"""删除实验 v2 (回答主研究问题): 人为删掉某个 "任务大类 x 条件档位" 格子的大部分片段, 看各方法能不能把这个缺口找出来。
和 v1 的区别: 任务用正式的任务大类 (data/task_family.parquet); 加入 CLIP (Lingwei 06) 和 LoRA;
             分两部分 (真值来源不同); 阈值从 0.1 到 0.5 都跑一遍 (所有方法用同一个阈值), 看结论是否依赖阈值。
A 部分 真值 = 客观量 (不依赖任何模型): 光照 (c_p10 最暗 10%, 约一半是深色台面)、视角、远近。
   参加: vlm_32b, vlm_4b, lora_4b, clip_raw, clip_centered, instruction (metadata 即真值本身, 不列)
B 部分 真值 = 32B 标签 (光照 L2、桌面外观、干扰物): 这些条件没有客观量, 用 32B 作参照 (人工抽查: 桌面 kappa 0.67, 干扰物 0.52)。
   参加: vlm_4b, lora_4b, clip_raw, clip_centered, instruction (注意: LoRA 是向 32B 学的, 在 B 部分天然占优, 报告要说明)
每次试验: 选一个格子 (真值里片段数 >= MIN_CELL), 删掉 frac 比例的片段; 每个方法只用自己的标签在剩下的数据上找候选缺口
  (期望 >= 5 且 实际/期望 < thr); 报出这个格子就算找到。instruction 只知道任务: 任务片段数 < 中位数 x thr 才报警。
  误报 = 删除后新增报出的其他格子。删除前就已经被该方法报出的, 另记 (found_but_flagged_before)。
输出: results/removal_v2/trials.csv, summary.csv (找回率 + Wilson 95% 区间, 平均新增误报), 终端打印 thr=0.25 的主表和阈值曲线。
用法: python scripts/removal_exp_v2.py [--thrs 0.1,0.25,0.4,0.5] [--fracs 1.0,0.9]"""
import argparse
import math
import zlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cond_sources import load_sources  # noqa: E402

RE = os.environ["RE"]
ap = argparse.ArgumentParser()
ap.add_argument("--lora", default="Qwen3-VL-4B-lora-v1")
ap.add_argument("--thrs", default="0.1,0.25,0.4,0.5")
ap.add_argument("--fracs", default="1.0,0.9")
ap.add_argument("--min-cell", type=int, default=8)
ap.add_argument("--max-trials", type=int, default=20)
args = ap.parse_args()
OUT = f"{RE}/results/removal_v2"
os.makedirs(OUT, exist_ok=True)

tasks = pd.read_parquet(f"{RE}/data/task_family.parquet")[["episode_index", "task_group"]]
T = load_sources(RE, args.lora, ids=tasks["episode_index"].astype(int).tolist())
d = tasks.rename(columns={"task_group": "task"}).set_index("episode_index").join(T).reset_index()
print(f"片段 {len(d)} | 任务大类 {d['task'].nunique()} | 标签列: {sorted(c for c in d.columns if '__' in c)}")

PARTS = {
    "A_objective": ("objective", {"lighting": ["too_dark"], "elevation": ["low", "high"], "reach": ["near", "far"]},
                    ["vlm_32b", "vlm_4b", "lora_4b", "clip_raw", "clip_centered", "instruction"]),
    "B_ref32b": ("vlm_32b", {"lighting": ["too_dark"], "table_appearance": ["plain_dark", "textured_or_patterned"],
                             "distractors": ["few", "many"]},
                 ["vlm_4b", "lora_4b", "clip_raw", "clip_centered", "instruction"]),
}


def flagged(df, method, cond, thr):
    if method == "instruction":
        vc = df["task"].value_counts()
        return {(t, "*") for t, n in vc.items() if n < thr * vc.median()}
    col = f"{method}__{cond}"
    if col not in df:
        return None
    sub = df[df[col].notna()]
    share = sub[col].value_counts(normalize=True)
    out = set()
    for t, st in sub.groupby("task"):
        cnt = st[col].value_counts()
        for lvl, p in share.items():
            e = len(st) * p
            if e >= 5 and cnt.get(lvl, 0) / e < thr:
                out.add((t, lvl))
    return out


rng = np.random.default_rng(0)
thrs = [float(x) for x in args.thrs.split(",")]
fracs = [float(x) for x in args.fracs.split(",")]
rows = []
for part, (gt, conds, methods) in PARTS.items():
    for cond, lvls in conds.items():
        g = f"{gt}__{cond}"
        if g not in d:
            print(f"{part} {cond}: 没有真值列 {g}, 跳过")
            continue
        cells = []
        for lvl in lvls:
            cnt = d[d[g] == lvl].groupby("task").size()
            cells += [(t, lvl, int(n)) for t, n in cnt.items() if n >= args.min_cell]
        sel = [cells[i] for i in rng.permutation(len(cells))[:args.max_trials]]
        print(f"{part} {cond}: 候选格子 {len(cells)}, 试验 {len(sel)}: {sel}")
        for thr in thrs:
            base = {m: flagged(d, m, cond, thr) for m in methods}
            for frac in fracs:
                for t, lvl, n in sel:
                    idx = d.index[(d["task"] == t) & (d[g] == lvl)]
                    drop = np.random.default_rng(zlib.crc32(f"{t}|{lvl}|{frac}".encode())).choice(
                        idx, int(round(len(idx) * frac)), replace=False)
                    rest = d.drop(index=drop)
                    for m in methods:
                        f = flagged(rest, m, cond, thr)
                        if f is None:
                            continue
                        target = (t, "*") if m == "instruction" else (t, lvl)
                        rows.append({"part": part, "condition": cond, "level": lvl, "task": t, "cell_n": n,
                                     "removed": len(drop), "frac": frac, "thr": thr, "method": m,
                                     "found": target in f, "already_flagged_before": target in base[m],
                                     "new_false_alarms": len(f - base[m] - {target})})
trials = pd.DataFrame(rows)
trials.to_csv(f"{OUT}/trials.csv", index=False)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(c - h, 2), round(c + h, 2))


summ = []
for key, g in trials.groupby(["part", "condition", "thr", "frac", "method"]):
    k, n = int(g["found"].sum()), len(g)
    summ.append(dict(zip(["part", "condition", "thr", "frac", "method"], key)) |
                {"trials": n, "found": k, "recall": round(k / n, 2), "recall_CI": wilson(k, n),
                 "found_but_flagged_before": int((g["found"] & g["already_flagged_before"]).sum()),
                 "mean_new_false_alarms": round(g["new_false_alarms"].mean(), 2)})
S = pd.DataFrame(summ)
S.to_csv(f"{OUT}/summary.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
main = S[(S.thr == 0.25) & (S.frac == 1.0)]
print("\n== 主表: thr = 0.25, 删除 100% ==")
print(main.drop(columns=["thr", "frac"]).to_string(index=False))
print("\n== 阈值曲线: 找回率 (删除 100%), 行 = 部分/条件/方法, 列 = 阈值 ==")
print(S[S.frac == 1.0].pivot_table(index=["part", "condition", "method"], columns="thr", values="recall").to_string())
print("\n== 阈值曲线: 平均新增误报 (删除 100%) ==")
print(S[S.frac == 1.0].pivot_table(index=["part", "condition", "method"], columns="thr",
                                   values="mean_new_false_alarms").to_string())
print(f"\n写入: {OUT}/trials.csv, {OUT}/summary.csv")
