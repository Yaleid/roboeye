"""新地点上的重复验证: 原来 6 个地点 (3000 个有指令的片段) vs 新 6 个地点 (Cosmos, 3000 个)。
新数据没有人工标注、也没有客观量, 所以只比较 "能用 32B 当参照" 的三个字段: 光照 (L2)、桌面外观、干扰物。
1. 与 32B 的一致率 (准确率 / kappa): LoRA、CLIP raw、CLIP centered, 原地点 vs 新地点。
   -> LoRA 在新地点上是否还和 32B 一样接近 (间接检验 "换地点不变差"); CLIP 的差距是否同样存在。
2. 各批次 32B 标签的分布 (新地点的条件构成是否不同)。
3. 两批各自的缺口矩阵 (32B / LoRA / CLIP centered), 以及各方法报出的缺口和 32B 的重合度 (Jaccard)。
4. 新地点上的删除实验 (参照 = 32B, 删除 100%, thr 0.25 / 0.4)。
5. 原数据里 32B 报出的 4 个内容类缺口, 在新地点上的 实际/期望 (缺口是否在新地点上也存在)。
输入: cond_sources.py (suffix=_cosmos 读新数据结果), data/task_family.parquet, data/task_family_cosmos.parquet
输出: results/cosmos/*.csv, results/cosmos/replicate.md
用法: python scripts/replicate_cosmos.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cond_sources import load_sources  # noqa: E402

RE = os.environ["RE"]
OUT = f"{RE}/results/cosmos"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


CONDS = ["lighting", "table_appearance", "distractors"]
B = {}
for name, tf, suf in [("original", "task_family", ""), ("new", "task_family_cosmos", "_cosmos")]:
    t = pd.read_parquet(f"{RE}/data/{tf}.parquet")[["episode_index", "task_group"]].rename(columns={"task_group": "task"})
    T = load_sources(RE, ids=t["episode_index"].astype(int).tolist(), suffix=suf)
    B[name] = t.set_index("episode_index").join(T).reset_index()
    say(f"{name}: 片段 {len(B[name])}, 任务大类 {B[name]['task'].nunique()}, 标签列 "
        f"{sorted(c.split('__')[0] for c in B[name].columns if c.endswith('__lighting'))}")


def kappa(y, p):
    y, p = np.asarray(y, dtype=object), np.asarray(p, dtype=object)
    po = np.mean(y == p)
    pe = sum(np.mean(y == c) * np.mean(p == c) for c in set(y) | set(p))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


say("\n## 1. 与 32B 的一致率 (kappa / 准确率)")
rows = []
for name, d in B.items():
    for m in ("lora_4b", "vlm_4b", "clip_raw", "clip_centered"):
        for c in CONDS:
            a, b = f"vlm_32b__{c}", f"{m}__{c}"
            if a not in d or b not in d:
                continue
            s = d[[a, b]].dropna()
            rows.append({"batch": name, "method": m, "field": c, "n": len(s),
                         "kappa": round(kappa(s[a], s[b]), 3), "acc": round(float((s[a] == s[b]).mean()), 3)})
R1 = pd.DataFrame(rows)
say(R1.pivot_table(index=["method", "field"], columns="batch", values=["kappa", "acc"]).round(3).to_string())
R1.to_csv(f"{OUT}/1_agreement.csv", index=False)

say("\n## 2. 32B 标签的分布 (占比)")
for c in CONDS:
    tab = pd.DataFrame({n: d[f"vlm_32b__{c}"].value_counts(normalize=True) for n, d in B.items() if f"vlm_32b__{c}" in d}).round(3)
    say(f"{c}:\n{tab.to_string()}")


def gaps(d, src, cond, thr=0.25):
    col = f"{src}__{cond}"
    if col not in d:
        return pd.DataFrame()
    sub = d[d[col].notna()]
    share = sub[col].value_counts(normalize=True)
    rows = []
    for t, st in sub.groupby("task"):
        cnt = st[col].value_counts()
        for lvl, p in share.items():
            e = len(st) * p
            o = int(cnt.get(lvl, 0))
            rows.append({"condition": cond, "level": lvl, "task": t, "task_n": len(st), "observed": o,
                         "expected": round(e, 2), "ratio": round(o / e, 3) if e else np.nan,
                         "candidate_gap": bool(e >= 5 and o / e < thr), "source": src})
    return pd.DataFrame(rows)


say("\n## 3. 缺口矩阵: 各方法报出的候选缺口, 以及和 32B 的重合度")
allg = []
for name, d in B.items():
    sets = {}
    for src in ("vlm_32b", "lora_4b", "clip_centered"):
        g = pd.concat([gaps(d, src, c) for c in CONDS], ignore_index=True)
        if g.empty:
            continue
        g["batch"] = name
        allg.append(g)
        sets[src] = {(r.condition, r.level, r.task) for r in g[g.candidate_gap].itertuples()}
    for src, s in sets.items():
        ref = sets.get("vlm_32b", set())
        j = len(s & ref) / len(s | ref) if (s | ref) else np.nan
        say(f"{name} | {src}: {len(s)} 个缺口; 与 32B 重合 {len(s & ref)} 个 (Jaccard {j:.2f}): {sorted(s)}")
G = pd.concat(allg, ignore_index=True)
G.to_csv(f"{OUT}/3_gaps.csv", index=False)


def flagged(df, method, cond, thr):
    if method == "instruction":
        vc = df["task"].value_counts()
        return {(t, "*") for t, n in vc.items() if n < thr * vc.median()}
    g = gaps(df, method, cond, thr)
    return set() if g.empty else {(r.task, r.level) for r in g[g.candidate_gap].itertuples()}


say("\n## 4. 删除实验 (参照 32B, 删除 100%)")
LV = {"lighting": ["too_dark"], "table_appearance": ["plain_dark", "textured_or_patterned"], "distractors": ["few", "many"]}
rows = []
for name, d in B.items():
    for cond, lvls in LV.items():
        gcol = f"vlm_32b__{cond}"
        if gcol not in d:
            continue
        cells = []
        for lvl in lvls:
            cnt = d[d[gcol] == lvl].groupby("task").size()
            cells += [(t, lvl) for t, n in cnt.items() if n >= 8]
        sel = [cells[i] for i in np.random.default_rng(0).permutation(len(cells))[:20]]
        for thr in (0.25, 0.4):
            ms = [m for m in ("lora_4b", "vlm_4b", "clip_raw", "clip_centered") if f"{m}__{cond}" in d] + ["instruction"]
            for t, lvl in sel:
                rest = d.drop(index=d.index[(d["task"] == t) & (d[gcol] == lvl)])
                for m in ms:
                    tgt = (t, "*") if m == "instruction" else (t, lvl)
                    rows.append({"batch": name, "condition": cond, "thr": thr, "method": m,
                                 "found": tgt in flagged(rest, m, cond, thr)})
R4 = pd.DataFrame(rows)
P4 = R4.groupby(["condition", "thr", "method", "batch"])["found"].agg(["mean", "size"]).round(2) \
    .unstack("batch")
say(P4.to_string())
R4.to_csv(f"{OUT}/4_removal.csv", index=False)

say("\n## 5. 原数据的内容类缺口, 在新地点上的情况 (32B 标签)")
orig = G[(G.batch == "original") & (G.source == "vlm_32b") & G.candidate_gap]
new = G[(G.batch == "new") & (G.source == "vlm_32b")].set_index(["condition", "level", "task"])
rows = []
for r in orig.itertuples():
    k = (r.condition, r.level, r.task)
    n = new.loc[k] if k in new.index else None
    rows.append({"condition": r.condition, "level": r.level, "task": r.task,
                 "原: 实际/期望": f"{r.observed}/{r.expected}",
                 "新: 实际/期望": f"{int(n.observed)}/{n.expected}" if n is not None else "该任务在新地点没有",
                 "新: ratio": n.ratio if n is not None else np.nan,
                 "新地点也是缺口": bool(n.candidate_gap) if n is not None else None})
say(pd.DataFrame(rows).to_string(index=False))
open(f"{OUT}/replicate.md", "w").write("\n".join(LOG) + "\n")
print(f"\n写入: {OUT}/")
