"""正式缺口矩阵: 任务大类 (data/task_family.parquet) x 条件档位。
规则 (与删除实验相同): 期望 = 该任务片段数 x 该档位在全体中的占比; 期望 >= 5 且 实际/期望 < THR 记为候选缺口。
默认标签来源 (主方案, 事先定好): 光照、桌面外观、干扰物用 32B; 视角、远近用客观量 (元数据)。
  --source 换成其他方法 (lora_4b / clip_raw / clip_centered / vlm_4b) 可以对比各方法报出的缺口。
  --suffix _cosmos 用新数据 (6 栋新楼; 需要 data/task_family_cosmos.parquet, 没有就跳过)。
输出: results/gaps/gaps_<source><suffix>.csv (列: condition, level, task, task_n, observed, expected, ratio, candidate_gap,
      label_source) 和 heatmap_<source><suffix>.png
用法: python scripts/gap_matrix.py [--source vlm_32b] [--thr 0.25]"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cond_sources import load_sources  # noqa: E402

RE = os.environ["RE"]
ap = argparse.ArgumentParser()
ap.add_argument("--source", default="vlm_32b")
ap.add_argument("--lora", default="Qwen3-VL-4B-lora-v1")
ap.add_argument("--thr", type=float, default=0.25)
ap.add_argument("--min-task", type=int, default=30, help="热力图只画片段数 >= 这个值的任务")
ap.add_argument("--suffix", default="")
args = ap.parse_args()

tasks = pd.read_parquet(f"{RE}/data/task_family{args.suffix}.parquet")[["episode_index", "task_group"]]
T = load_sources(RE, args.lora, ids=tasks["episode_index"].astype(int).tolist(), suffix=args.suffix)
SRC = {c: (args.source if c in ("lighting", "table_appearance", "distractors") else "objective")
       for c in ("lighting", "table_appearance", "distractors", "elevation", "reach")}
if args.suffix:
    SRC = {c: s for c, s in SRC.items() if s != "objective"}
d = tasks.set_index("episode_index").join(T)
rows = []
for cond, src in SRC.items():
    col = f"{src}__{cond}"
    if col not in d:
        print(f"跳过 {cond}: 没有 {col}")
        continue
    sub = d[d[col].notna()]
    share = sub[col].value_counts(normalize=True)
    for t, st in sub.groupby("task_group"):
        cnt = st[col].value_counts()
        for lvl, p in share.items():
            e = len(st) * p
            o = int(cnt.get(lvl, 0))
            rows.append({"condition": cond, "level": lvl, "task": t, "task_n": len(st), "observed": o,
                         "expected": round(e, 2), "ratio": round(o / e, 3) if e > 0 else np.nan,
                         "candidate_gap": bool(e >= 5 and o / e < args.thr), "label_source": src})
G = pd.DataFrame(rows)
os.makedirs(f"{RE}/results/gaps", exist_ok=True)
tag = f"{args.source}{args.suffix}"
G.to_csv(f"{RE}/results/gaps/gaps_{tag}.csv", index=False)
pd.set_option("display.width", 200)
print(f"标签来源: {SRC} | 阈值 {args.thr}")
print("各条件的档位分布:")
for cond, src in SRC.items():
    col = f"{src}__{cond}"
    if col in d:
        print(f"  {cond}: {d[col].value_counts().to_dict()}")
cg = G[G.candidate_gap].sort_values(["condition", "ratio"])
print(f"\n候选缺口 {len(cg)} 个:")
print(cg.to_string(index=False))
print("\n期望 >= 5 但没到缺口线、比较接近的 (ratio < 0.5):")
print(G[(G.expected >= 5) & ~G.candidate_gap & (G.ratio < 0.5)].sort_values("ratio").head(15).to_string(index=False))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    big = d["task_group"].value_counts()
    big = big[big >= args.min_task].index.tolist()
    conds = [c for c in SRC if f"{SRC[c]}__{c}" in d]
    fig, axes = plt.subplots(1, len(conds), figsize=(4 * len(conds), 0.45 * len(big) + 2), squeeze=False)
    for ax, c in zip(axes[0], conds):
        g = G[(G.condition == c) & G.task.isin(big)]
        P = g.pivot(index="task", columns="level", values="ratio").reindex(big)
        C = g.pivot(index="task", columns="level", values="candidate_gap").reindex(big)
        O = g.pivot(index="task", columns="level", values="observed").reindex(big)
        ax.imshow(np.clip(P.to_numpy(dtype=float), 0, 2), cmap="RdYlGn", vmin=0, vmax=2, aspect="auto")
        ax.set_xticks(range(len(P.columns)), P.columns, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(big)), big if c == conds[0] else [""] * len(big), fontsize=8)
        ax.set_title(f"{c}\n({SRC[c]})", fontsize=9)
        for i in range(len(big)):
            for j in range(len(P.columns)):
                if not np.isnan(O.iat[i, j]):
                    hit = bool(C.iat[i, j]) if pd.notna(C.iat[i, j]) else False
                    ax.text(j, i, int(O.iat[i, j]), ha="center", va="center", fontsize=7,
                            fontweight="bold" if hit else "normal", color="white" if hit else "black")
    fig.suptitle(f"observed / expected (red = fewer than expected; bold white = candidate gap, thr {args.thr})", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{RE}/results/gaps/heatmap_{tag}.png", dpi=130)
    print(f"\n写入: results/gaps/gaps_{tag}.csv, heatmap_{tag}.png")
except ImportError:
    print(f"\n(没有 matplotlib, 只写了 results/gaps/gaps_{tag}.csv)")
