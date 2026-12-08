"""删除实验 (Product 层, 回答主研究问题): 人为删掉某个 "任务 × 条件" 组合的大部分片段, 看各方法能不能把这个缺口找出来。
避免循环论证: 删哪些片段由 **与所有方法无关的客观真值** 决定, 不用任何模型的标签:
  - 光照: 中间区域亮度第 10 百分位 c_p10 处于全体最暗 10% 视为 "暗"   (注意: 其中约一半是深色台面, 对所有方法一视同仁)
  - 视角: 俯仰角 < 10° 为 "低", > 40° 为 "高"   (外参)
  - 远近: 抓取距离 < 0.45m 为 "近", > 0.72m 为 "远"   (机器人状态)
每次试验:
  1. 选一个 "任务 × 档位" 格子, 真值里这个格子至少有 MIN_CELL 个片段;
  2. 从数据里删掉这个格子 frac 比例的片段 (默认 90% 和 100% 各做一遍);
  3. 每个方法只用 **自己的标签** 在剩下的数据上找候选缺口 (规则与 analyze_prelim.py 相同:
     期望 >= 5 且 实际 / 期望 < 0.25); 方法报出了这个 "任务 × 档位" 就算找到。
  4. 误报: 该方法在这次删除后**新增**报出的其他格子 (删除前没有报、删除的也不是它)。
方法:
  - vlm_32b: 32B 标签 (光照用 L2; 视角、远近用 v1 主 prompt 里的 VLM 判断, 已知不可靠, 作对照)
  - vlm_4b:  4B 零样本标签 (同上)
  - lora_4b: 4B LoRA 学生 (--lora 给出时)
  - instruction: 指令解析 baseline, 只知道任务, 不知道条件 -> 只能在 "整个任务变少" 时报警 (任务片段数 < 全体任务中位数的 25%)
  - clip: CLIP 文字匹配 (--clip 给出 parquet, 列 episode_index + 各条件的预测档位; Lingwei 的 06 完成后接入)
  - metadata: 直接用真值 (上限参照, 对视角、远近就是我们最终方案)
任务: --tasks 给 Lingwei 的 task_table.parquet (episode_index, task_group); 不给则临时用指令第一个词。
输出: results/removal/trials.csv (每次试验 × 方法), results/removal/summary.csv (找回率 + Wilson 95% 区间, 平均误报)"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd

RE = os.environ["RE"]
ap = argparse.ArgumentParser()
ap.add_argument("--tasks", default="", help="task_table.parquet (episode_index, task_group)")
ap.add_argument("--lora", default="", help="学生模型名, 例如 Qwen3-VL-4B-lora-v1")
ap.add_argument("--clip", default="", help="CLIP 预测 parquet: episode_index, lighting, elevation, reach (档位名与本脚本一致)")
ap.add_argument("--fracs", default="1.0,0.9")
ap.add_argument("--min-cell", type=int, default=8)
ap.add_argument("--max-trials", type=int, default=20, help="每个条件最多试几个格子")
args = ap.parse_args()
rng = np.random.default_rng(0)
OUT = f"{RE}/results/removal"
os.makedirs(OUT, exist_ok=True)


def load(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if r.get("valid") and r.get("parsed"):
                out[r["episode_index"]] = r["parsed"]
    return out


man = pd.read_parquet(f"{RE}/data/manifest.parquet")
obj = pd.read_parquet(f"{RE}/data/objective_v2.parquet")[["episode_index", "c_p10", "pitch_xyz", "reach_dist"]]
d = man.loc[~man["no_task"], ["episode_index", "language_instruction"]].merge(obj, on="episode_index", how="left")

# 任务
if args.tasks:
    tt = pd.read_parquet(args.tasks)[["episode_index", "task_group"]]
    d = d.merge(tt, on="episode_index", how="left").rename(columns={"task_group": "task"})
    src = f"Lingwei 任务组 ({args.tasks})"
else:
    d["task"] = d["language_instruction"].fillna("").str.lower().str.extract(r"^\s*([a-z]+)")[0]
    src = "临时: 指令第一个词"
d = d.dropna(subset=["task"])
print(f"任务来源: {src}; 片段 {len(d)}; 任务 {d['task'].nunique()} 种")

# 客观真值
dark_thr = obj["c_p10"].quantile(0.10)
d["G_lighting"] = np.where(d["c_p10"] <= dark_thr, "too_dark", "normal")
d["G_elevation"] = pd.cut(d["pitch_xyz"], [-np.inf, 10, 40, np.inf], labels=["low", "typical", "high"]).astype(str)
d["G_reach"] = pd.cut(d["reach_dist"], [-np.inf, 0.45, 0.72, np.inf], labels=["near", "middle", "far"]).astype(str)
d.loc[d["reach_dist"].isna(), "G_reach"] = None

# 各方法的标签
EL = {"low_level": "low", "oblique": "typical", "high_overhead": "high"}
RC = {"near_robot": "near", "middle": "middle", "far_reach": "far"}


def light2(x):
    return {"too_dark": "too_dark"}.get(x, "normal") if x and x != "unclear" else None


def add_vlm(tag, main_name, light_name):
    main = load(f"{RE}/results/labels/v1/{main_name}__f4.jsonl")
    l2 = load(f"{RE}/results/variants/{light_name}/L2.jsonl")
    if not main:
        return False
    d[f"{tag}_lighting"] = d["episode_index"].map(lambda e: light2(l2.get(e, {}).get("lighting")))
    d[f"{tag}_elevation"] = d["episode_index"].map(lambda e: EL.get(main.get(e, {}).get("camera_elevation")))
    d[f"{tag}_reach"] = d["episode_index"].map(lambda e: RC.get(main.get(e, {}).get("target_reach")))
    return True


METHODS = ["metadata"]
for c in ("lighting", "elevation", "reach"):
    d[f"metadata_{c}"] = d[f"G_{c}"]
if add_vlm("vlm_32b", "Qwen3-VL-32B-Instruct-FP8", "Qwen3-VL-32B-Instruct-FP8"):
    METHODS.append("vlm_32b")
if add_vlm("vlm_4b", "Qwen3-VL-4B-Instruct", "Qwen3-VL-4B-Instruct"):
    METHODS.append("vlm_4b")
if args.lora and add_vlm("lora_4b", args.lora, args.lora):
    METHODS.append("lora_4b")
if args.clip:
    cp = pd.read_parquet(args.clip).set_index("episode_index")
    for c in ("lighting", "elevation", "reach"):
        if c in cp.columns:
            d[f"clip_{c}"] = d["episode_index"].map(cp[c])
    METHODS.append("clip")
METHODS.append("instruction")
print("方法:", METHODS)


def flagged(df, method, cond):
    """返回该方法在 df 上报出的候选缺口集合 {(task, level)}; instruction 只报整个任务 {(task, '*')}。"""
    if method == "instruction":
        vc = df["task"].value_counts()
        med = vc.median()
        return {(t, "*") for t, n in vc.items() if n < 0.25 * med}
    col = f"{method}_{cond}"
    if col not in df:
        return set()
    sub = df[df[col].notna()]
    share = sub[col].value_counts(normalize=True)
    out = set()
    for t, st in sub.groupby("task"):
        cnt = st[col].value_counts()
        for lvl, p in share.items():
            e = len(st) * p
            if e >= 5 and cnt.get(lvl, 0) / e < 0.25:
                out.add((t, lvl))
    return out


RARE = {"lighting": ["too_dark"], "elevation": ["low", "high"], "reach": ["near", "far"]}
rows = []
for cond, lvls in RARE.items():
    cells = []
    for lvl in lvls:
        g = d[d[f"G_{cond}"] == lvl].groupby("task").size()
        cells += [(t, lvl, int(n)) for t, n in g.items() if n >= args.min_cell]
    if not cells:
        print(f"{cond}: 没有片段数 >= {args.min_cell} 的格子, 跳过")
        continue
    sel = [cells[i] for i in rng.permutation(len(cells))[:args.max_trials]]
    base = {m: flagged(d, m, cond) for m in METHODS}
    print(f"{cond}: 候选格子 {len(cells)} 个, 试验 {len(sel)} 个; 删除前各方法已报出的缺口数:",
          {m: len(v) for m, v in base.items()})
    for frac in [float(x) for x in args.fracs.split(",")]:
        for t, lvl, n in sel:
            idx = d.index[(d["task"] == t) & (d[f"G_{cond}"] == lvl)]
            drop = rng.choice(idx, int(round(len(idx) * frac)), replace=False)
            rest = d.drop(index=drop)
            for m in METHODS:
                f = flagged(rest, m, cond)
                target = (t, "*") if m == "instruction" else (t, lvl)
                new = f - base[m] - {target}
                rows.append({"condition": cond, "level": lvl, "task": t, "cell_n": n, "removed": len(drop), "frac": frac,
                             "method": m, "found": target in f, "already_flagged_before": target in base[m],
                             "new_false_alarms": len(new)})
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
for (cond, frac, m), g in trials.groupby(["condition", "frac", "method"]):
    k, n = int(g["found"].sum()), len(g)
    summ.append({"condition": cond, "frac": frac, "method": m, "trials": n, "found": k,
                 "recall": round(k / n, 2), "recall_CI": wilson(k, n),
                 "found_but_flagged_before": int((g["found"] & g["already_flagged_before"]).sum()),
                 "mean_new_false_alarms": round(g["new_false_alarms"].mean(), 2)})
summ = pd.DataFrame(summ)
summ.to_csv(f"{OUT}/summary.csv", index=False)
pd.set_option("display.width", 220)
print("\n== 删除实验: 找回率 (Wilson 95% 区间) 和平均新增误报 ==")
print(summ.to_string(index=False))
print("\n说明: found_but_flagged_before = 删除前这个格子就已经被报为缺口 (不完全算 '找回');"
      " metadata 是用真值本身, 是上限参照。")
print(f"写入: {OUT}/trials.csv, {OUT}/summary.csv")
