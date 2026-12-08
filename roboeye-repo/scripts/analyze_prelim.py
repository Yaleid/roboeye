"""初步分析 (只用 CPU, 几分钟): 用现有结果先把 presentation 需要的几样东西做出来。
1. 每个片段的最终条件表 data/conditions_v1.parquet
   - VLM (32B teacher): 光照 (L2, 过亮/反光并入 normal)、桌面外观、干扰物、放置方式
   - 元数据: 视角 (外参俯仰角, <10° 低 / >40° 高)、远近 (抓取距离, <0.45m 近 / >0.72m 远)
   - 任务 (临时): 指令的第一个词 (小写)。**只是占位, 等 Lingwei 的任务归并 (04) 出来后替换。**
2. 初步缺口矩阵: 片段数 >= 30 的任务 × 每个条件的各档。
   候选缺口 = 某个 "任务 × 档位" 的实际片段数远少于期望 (期望 = 任务片段数 × 该档在全体中的占比):
   期望 >= 5 且 实际 / 期望 < 0.25。
   输出 results/analysis/gap_prelim.csv 和热力图 results/analysis/gap_prelim_<条件>.png
3. 原因分析: 每个非常见档位 (太暗、高/低视角、远/近、深色桌面、干扰物多、在容器里/高处) 在各采集地点和 collector 的集中程度。
4. 4B 零样本和 32B 在各字段上的一致率 (蒸馏要缩小的差距)。
5. 系统指标: 每个模型和配置的速度, 以及每小时视频需要多少 GPU 小时。
只用主样本 (有指令的 3000 个) 做缺口矩阵; 失败样本 250 个没有指令。"""
import json
import os

import numpy as np
import pandas as pd

RE = os.environ["RE"]
OUT = f"{RE}/results/analysis"
os.makedirs(OUT, exist_ok=True)
T, S = "Qwen3-VL-32B-Instruct-FP8", "Qwen3-VL-4B-Instruct"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["valid"] and r["parsed"]:
            out[r["episode_index"]] = r["parsed"]
    return out


man = pd.read_parquet(f"{RE}/data/manifest.parquet")
obj = pd.read_parquet(f"{RE}/data/objective_v2.parquet")[["episode_index", "pitch_xyz", "reach_dist"]]
d = man[["episode_index", "subset", "collector_id", "no_task", "is_episode_successful", "language_instruction",
         "length"]].merge(obj, on="episode_index", how="left")

# ---- 1. 条件表 ----
def light2(x):
    return {"too_dark": "too_dark", "unclear": "unclear"}.get(x, "normal") if x else None


lab = {"T_main": load(f"{RE}/results/labels/v1/{T}__f4.jsonl"), "T_light": load(f"{RE}/results/variants/{T}/L2.jsonl"),
       "S_main": load(f"{RE}/results/labels/v1/{S}__f4.jsonl"), "S_light": load(f"{RE}/results/variants/{S}/L2.jsonl")}
VLM_FIELDS = ["table_appearance", "distractors", "target_placement"]
for who in ("T", "S"):
    d[f"{who}_lighting"] = d["episode_index"].map(lambda e: light2(lab[f"{who}_light"].get(e, {}).get("lighting")))
    for f in VLM_FIELDS:
        d[f"{who}_{f}"] = d["episode_index"].map(lambda e: lab[f"{who}_main"].get(e, {}).get(f))
d["elevation"] = pd.cut(d["pitch_xyz"], [-np.inf, 10, 40, np.inf], labels=["low", "typical", "high"]).astype(str)
d["reach"] = pd.cut(d["reach_dist"], [-np.inf, 0.45, 0.72, np.inf], labels=["near", "middle", "far"]).astype(str)
d.loc[d["reach_dist"].isna(), "reach"] = "unclear"
d["task_prelim"] = d["language_instruction"].fillna("").str.lower().str.extract(r"^\s*([a-z]+)")[0]
COND = {"lighting": "T_lighting", "elevation": "elevation", "reach": "reach", "table_appearance": "T_table_appearance",
        "distractors": "T_distractors", "target_placement": "T_target_placement"}
cond = d[["episode_index", "subset", "collector_id", "no_task", "task_prelim"] + list(COND.values())] \
    .rename(columns={v: k for k, v in COND.items()})
cond.to_parquet(f"{RE}/data/conditions_v1.parquet", index=False)
print(f"条件表: {cond.shape} -> data/conditions_v1.parquet")
print("\n== 各条件分布 (3250 个片段) ==")
for c in COND:
    print(f"  {c:17s}", cond[c].value_counts(normalize=True).round(3).to_dict())

# ---- 2. 初步缺口矩阵 ----
mainc = cond[~cond["no_task"]].copy()
vc = mainc["task_prelim"].value_counts()
tasks = vc[vc >= 30].index.tolist()
print(f"\n== 任务 (临时: 指令第一个词) ==\n  共 {mainc['task_prelim'].nunique()} 种; 片段数 >= 30 的 {len(tasks)} 种, 覆盖 "
      f"{vc[tasks].sum()}/{len(mainc)} 个片段\n  {vc.head(15).to_dict()}")
rows = []
for c in COND:
    sub = mainc[mainc[c].notna() & (mainc[c] != "unclear")]
    share = sub[c].value_counts(normalize=True)
    for t in tasks:
        st = sub[sub["task_prelim"] == t]
        for lvl, p in share.items():
            o, e = int((st[c] == lvl).sum()), len(st) * p
            rows.append({"condition": c, "level": lvl, "task": t, "task_n": len(st), "observed": o,
                         "expected": round(e, 1), "ratio": round(o / e, 2) if e else np.nan,
                         "candidate_gap": bool(e >= 5 and o / e < 0.25)})
gap = pd.DataFrame(rows)
gap.to_csv(f"{OUT}/gap_prelim.csv", index=False)
cg = gap[gap["candidate_gap"]].sort_values("ratio")
print(f"\n== 候选缺口 (期望 >= 5 且 实际/期望 < 0.25): {len(cg)} 个 ==")
print(cg.head(25).to_string(index=False))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for c in COND:
        g = gap[gap["condition"] == c].pivot(index="task", columns="level", values="observed").loc[tasks]
        r = gap[gap["condition"] == c].pivot(index="task", columns="level", values="ratio").loc[tasks]
        fig, ax = plt.subplots(figsize=(1.4 * len(g.columns) + 2, 0.32 * len(tasks) + 1.2))
        im = ax.imshow(np.log2(r.clip(lower=1 / 16, upper=4).to_numpy(float)), cmap="RdBu", vmin=-4, vmax=4, aspect="auto")
        for i in range(len(tasks)):
            for j in range(len(g.columns)):
                ax.text(j, i, int(g.iloc[i, j]), ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(g.columns)), g.columns, fontsize=9)
        ax.set_yticks(range(len(tasks)), tasks, fontsize=8)
        ax.set_title(f"{c}: count (color = observed / expected, log2)", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        fig.savefig(f"{OUT}/gap_prelim_{c}.png", dpi=130)
        plt.close(fig)
    print(f"热力图: {OUT}/gap_prelim_<条件>.png (蓝 = 比期望多, 红 = 比期望少, 格子里是片段数)")
except Exception as ex:  # noqa: BLE001
    print("热力图未生成:", ex)

# ---- 3. 原因分析: 非常见档位集中在哪里 ----
RARE = {"lighting": ["too_dark"], "elevation": ["low", "high"], "reach": ["near", "far"],
        "table_appearance": ["plain_dark", "textured_or_patterned"], "distractors": ["many"],
        "target_placement": ["in_container", "elevated"]}
print("\n== 原因分析: 非常见档位在采集地点 / collector 上的集中程度 ==")
crows = []
for c, lvls in RARE.items():
    for lvl in lvls:
        x = cond[cond[c] == lvl]
        if not len(x):
            continue
        site = x["subset"].value_counts()
        coll = x["collector_id"].value_counts()
        crows.append({"condition": c, "level": lvl, "n": len(x), "share_of_all": round(len(x) / len(cond), 3),
                      "top_site": site.index[0], "top_site_share": round(site.iloc[0] / len(x), 2),
                      "n_sites": int((site > 0).sum()), "top_collector_share": round(coll.iloc[0] / len(x), 2),
                      "n_collectors": int(coll.size)})
causes = pd.DataFrame(crows)
print(causes.to_string(index=False))
causes.to_csv(f"{OUT}/causes_prelim.csv", index=False)
print("\n各采集地点内的分布 (%):")
for c in ("lighting", "elevation", "reach", "table_appearance"):
    print(f"-- {c}")
    print((pd.crosstab(cond["subset"], cond[c], normalize="index") * 100).round(0).to_string())

# ---- 4. 4B 零样本 vs 32B 一致率 ----
print("\n== 4B 零样本和 32B (teacher) 的一致率 (两者都有效的片段) ==")
arows = []
for f in ["lighting"] + VLM_FIELDS:
    both = d[d[f"T_{f}"].notna() & d[f"S_{f}"].notna()]
    agree = (both[f"T_{f}"] == both[f"S_{f}"]).mean()
    arows.append({"field": f, "n": len(both), "agree": round(agree, 3),
                  "T_dist": both[f"T_{f}"].value_counts(normalize=True).round(2).to_dict(),
                  "S_dist": both[f"S_{f}"].value_counts(normalize=True).round(2).to_dict()})
agr = pd.DataFrame(arows)
print(agr.to_string(index=False))
agr.to_csv(f"{OUT}/agree_4b_32b.csv", index=False)

# ---- 5. 系统指标 ----
video_h = d["length"].sum() / 15 / 3600
print(f"\n== 系统指标 (3250 个片段 = {video_h:.2f} 小时视频, 15 fps) ==")
srows = []
for line in open(f"{RE}/results/labels/v1/summary.jsonl"):
    s = json.loads(line)
    if not s.get("test") and s["n_frames"] == 4:
        srows.append({"model": s["model"].split("/")[-1], "step": "main (4 帧)", "gpus": s["tp"],
                      "s_per_clip": s["s_per_clip"], "gpu_s_per_clip": s["gpu_s_per_clip"]})
for m, tp in ((T, 2), (S, 1)):
    p = f"{RE}/results/variants/{m}/summary.jsonl"
    if os.path.exists(p):
        ss = [json.loads(x) for x in open(p)]
        ss = [x for x in ss if x["variant"] == "L2" and not x.get("test")]
        if ss:
            n = sum(x["n"] for x in ss)
            spc = sum(x["s_per_clip"] * x["n"] for x in ss) / n
            srows.append({"model": m, "step": "lighting L2 (1 帧)", "gpus": tp, "s_per_clip": round(spc, 3),
                          "gpu_s_per_clip": round(spc * tp, 3)})
sysm = pd.DataFrame(srows).drop_duplicates(["model", "step"], keep="last")
sysm["gpu_h_per_video_h"] = (sysm["gpu_s_per_clip"] * len(d) / 3600 / video_h).round(4)
print(sysm.to_string(index=False))
tot = sysm.groupby("model")[["gpu_s_per_clip", "gpu_h_per_video_h"]].sum()
print("\n完整流程 (主字段 + 光照) 合计:\n" + tot.to_string())
sysm.to_csv(f"{OUT}/system_prelim.csv", index=False)
print(f"\n全部结果写在 {OUT}/")
