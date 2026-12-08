"""新 3000 个片段 (6 个新地点) 的完整缺口分析, 口径和原数据的正式缺口一样:
  标签: 光照 / 桌面 / 杂物 用 32B; 视角 / 远近 用元数据 (data/objective_cosmos.parquet, 由 objective_cosmos.py 生成)
  规则: 期望 >= 5 且 实际/期望 < 0.25 -> 候选缺口; 对所有期望 >= 5 的格子算二项分布 p 值并做 BH 校正 (q);
        按采集地点分层的期望 E_site, 实际/E_site >= 0.25 -> 地点能解释。
另外: 原数据的 7 个正式缺口, 在新地点上各是多少 (重点: 开 x 高视角 这个 "真缺口" 在新地点是否也缺)。
输出: results/cosmos/5_gaps_new.csv, 5_gaps_new.md
用法: python scripts/new_site_gaps.py"""
import os
import sys
from math import comb, exp, log

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cond_sources import load_sources  # noqa: E402

RE = os.environ["RE"]
OUT = f"{RE}/results/cosmos"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
LOG = []


def say(s=""):
    print(s)
    LOG.append(str(s))


def binom_cdf(k, n, p):
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    return min(1.0, sum(exp(log(comb(n, i)) + i * log(p) + (n - i) * log(1 - p)) for i in range(int(k) + 1)))


t = pd.read_parquet(f"{RE}/data/task_family_cosmos.parquet")[["episode_index", "task_group"]]
T = load_sources(RE, ids=t["episode_index"].astype(int).tolist(), suffix="_cosmos")
site = pd.read_parquet(f"{RE}/data/manifest_cosmos.parquet").drop_duplicates("episode_index").set_index("episode_index")["subset"].astype(str)
d = t.set_index("episode_index").join(T).join(site.rename("site"))
SRC = {"lighting": "vlm_32b", "table_appearance": "vlm_32b", "distractors": "vlm_32b",
       "elevation": "objective", "reach": "objective"}
for c, s in SRC.items():
    col = f"{s}__{c}"
    say(f"{c} ({s}): " + (str(d[col].value_counts().to_dict()) if col in d else "没有这一列 (先跑 objective_cosmos.py)"))

rows = []
for c, s in SRC.items():
    col = f"{s}__{c}"
    if col not in d:
        continue
    sub = d[d[col].notna()]
    share = sub[col].value_counts(normalize=True)
    share_site = sub.groupby("site")[col].value_counts(normalize=True)
    for task, st in sub.groupby("task_group"):
        cnt = st[col].value_counts()
        n_ts = st.groupby("site").size()
        for lvl, p in share.items():
            e = len(st) * p
            o = int(cnt.get(lvl, 0))
            es = float(sum(n * share_site.get((si, lvl), 0.0) for si, n in n_ts.items()))
            rows.append({"condition": c, "level": lvl, "task": task, "task_n": len(st), "observed": o,
                         "expected": round(e, 2), "ratio": round(o / e, 3) if e else np.nan,
                         "candidate_gap": bool(e >= 5 and o / e < 0.25), "p": binom_cdf(o, len(st), p) if e >= 5 else np.nan,
                         "E_site": round(es, 2), "ratio_site": round(o / es, 3) if es else np.nan, "source": s})
G = pd.DataFrame(rows)
m = G["p"].notna()
pv = G.loc[m, "p"].to_numpy()
order = pv.argsort()
q = np.empty_like(pv)
q[order] = np.minimum.accumulate((pv[order] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
G.loc[m, "q"] = np.clip(q, 0, 1)
G.to_csv(f"{OUT}/5_gaps_new.csv", index=False)
say(f"\n## 新地点的候选缺口 (共检验 {int(m.sum())} 个期望 >= 5 的格子)")
cg = G[G.candidate_gap].sort_values("p")
say(cg[["condition", "level", "task", "task_n", "observed", "expected", "q", "ratio_site"]].to_string(index=False)
    if len(cg) else "没有候选缺口")

say("\n## 原数据的 7 个正式缺口, 在新地点上")
orig = [("elevation", "high", "open", "真缺口"), ("distractors", "few", "stack", "任务本身决定"),
        ("table_appearance", "textured_or_patterned", "press", "地点造成"), ("table_appearance", "textured_or_patterned", "close", "地点造成"),
        ("elevation", "high", "turn", "地点造成"), ("distractors", "many", "hang", "证据不够"), ("reach", "far", "press", "证据不够")]
rr = []
for c, l, task, cat in orig:
    r = G[(G.condition == c) & (G.level == l) & (G.task == task)]
    if r.empty:
        rr.append({"缺口": f"{task} x {l} ({c})", "原归类": cat, "新地点 实际/期望": "无数据"})
        continue
    r = r.iloc[0]
    rr.append({"缺口": f"{task} x {l} ({c})", "原归类": cat, "新地点 实际/期望": f"{r.observed}/{r.expected}",
               "ratio": r.ratio, "q": None if pd.isna(r.get("q")) else round(r.q, 4), "新地点也是缺口": r.candidate_gap})
say(pd.DataFrame(rr).to_string(index=False))
open(f"{OUT}/5_gaps_new.md", "w").write("\n".join(LOG) + "\n")
print(f"\n写入: {OUT}/5_gaps_new.csv, 5_gaps_new.md")
