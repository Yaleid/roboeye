"""光照补标 (dark100) 的分析。按分层抽样加权, 估计在全部片段 (不含 human300) 上:
  - 每层里真正太暗的比例 (Wilson 区间)
  - CLIP 判暗 (前 10%)、VLM 判暗 (32B 或 LoRA)、两者取 "或" 时: 精确率 (判暗的里面有多少真暗) 和召回率 (真暗的里面抓到多少)
  - 两种方法都漏掉的暗片段大约有多少
区间: 每层内部有放回重抽 2000 次。人工选 unclear 的不计。
输入: results/dark100/dark100.csv (标注页导出), data/dark100_ids.parquet
用法: python scripts/dark_eval.py"""
import math
import os

import numpy as np
import pandas as pd

RE = os.environ["RE"]
lab = pd.read_csv(f"{RE}/results/dark100/dark100.csv")
ids = pd.read_parquet(f"{RE}/data/dark100_ids.parquet")
d = ids.merge(lab, on="episode_index", how="left")
d = d[d["lighting"].isin(["too_dark", "normal"])]
d["dark"] = d["lighting"] == "too_dark"
N = ids.groupby("stratum")["N_stratum"].first()
print(f"已标 {len(d)} 个 (不含 unclear); 各层总数 {N.to_dict()}")


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(c - h, 2), round(c + h, 2))


rows = []
for s, g in d.groupby("stratum"):
    k, n = int(g["dark"].sum()), len(g)
    rows.append({"层": s, "该层总数": int(N[s]), "标了": n, "真暗": k, "真暗比例": round(k / n, 2), "区间": wilson(k, n),
                 "估计该层真暗总数": round(N[s] * k / n, 1)})
print("\n== 每层 ==")
print(pd.DataFrame(rows).to_string(index=False))


def est(sub):
    p = sub.groupby("stratum")["dark"].mean().reindex(N.index).fillna(0)
    D = N * p  # 每层估计的真暗数
    tot = D.sum()
    out = {}
    for name, strata in {"CLIP 判暗": ["clip_only", "both"], "VLM 判暗": ["vlm_only", "both"],
                         "CLIP 或 VLM": ["clip_only", "vlm_only", "both"]}.items():
        flagged = N[strata].sum()
        out[name] = (D[strata].sum() / flagged, D[strata].sum() / tot if tot else np.nan)
    out["都漏掉"] = (np.nan, D.get("neither", 0) / tot if tot else np.nan)
    return out, tot


point, tot = est(d)
rng = np.random.default_rng(0)
boots = []
for _ in range(2000):
    bs = pd.concat([g.sample(len(g), replace=True, random_state=rng.integers(1e9)) for _, g in d.groupby("stratum")])
    boots.append(est(bs)[0])
print(f"\n== 加权估计 (全部片段, 不含 human300): 估计真暗总数 ≈ {tot:.0f} ==")
rows = []
for k, (prec, rec) in point.items():
    pr = [b[k][0] for b in boots]
    rc = [b[k][1] for b in boots]
    rows.append({"方法": k, "精确率": None if np.isnan(prec) else round(prec, 2),
                 "精确率区间": None if np.isnan(prec) else tuple(np.round(np.nanpercentile(pr, [2.5, 97.5]), 2)),
                 "召回率 (占全部真暗)": round(rec, 2), "召回率区间": tuple(np.round(np.nanpercentile(rc, [2.5, 97.5]), 2))})
print(pd.DataFrame(rows).to_string(index=False))
print("\n读法: 'CLIP 判暗' 的精确率高、且 'CLIP 或 VLM' 的召回率明显高于 'VLM 判暗' -> 混合方案值得用;"
      " '都漏掉' 很高 -> 两种方法都抓不全暗片段。")
os.makedirs(f"{RE}/results/dark100", exist_ok=True)
pd.DataFrame(rows).to_csv(f"{RE}/results/dark100/dark_eval.csv", index=False)
