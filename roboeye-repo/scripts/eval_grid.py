"""评估帧数实验 (prompt v1): 模型 x 帧数, 不需要人工标注, 只用客观指标和 DROID 成功标签。
读 results/labels/v1/<模型>__f<N>.jsonl (不含 _test), data/objective_v2.parquet, data/manifest.parquet。
每个配置算:
- 合法率、各字段 unclear 比例、最大类别占比 (>0.9 说明没有区分度)
- lighting: 模型说 too_dark 的比例; too_dark 与 normal 两组的 c_p10 中位数; AUC = c_p10 能多好地区分这两组
            (越接近 1 越好, 0.5 = 与客观亮度无关)
- camera_elevation: low_level<oblique<high_overhead 记 0/1/2, 与 pitch_xyz 的 Spearman 相关; 各档 pitch 中位数
- target_reach: near<middle<far 记 0/1/2, 与 reach_dist 的 Spearman (只用有抓取的片段)
- target_placement: elevated vs on_surface 两组的 z_grasp 中位数和 AUC
- outcome: 与 DROID is_episode_successful 的 balanced accuracy (去掉 unclear), 以及 unclear 比例
- 静态字段的稳定性: 同一模型 f1/f2/f7 与 f4 的一致率 (lighting, camera_elevation, table_appearance, scene_type)
相关系数和 balanced accuracy 带 bootstrap 95% 区间 (500 次)。
输出: 终端 + results/labels/v1/eval_grid.md"""
import glob
import json
import os
import re

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)  # 某档全是同一值时相关系数为 nan, 正常
RE = os.environ["RE"]
D = f"{RE}/results/labels/v1"
rng = np.random.default_rng(0)
B = 500

obj = pd.read_parquet(f"{RE}/data/objective_v2.parquet")
man = pd.read_parquet(f"{RE}/data/manifest.parquet")[["episode_index", "is_episode_successful"]]
obj = obj.merge(man, on="episode_index", how="left")

FIELDS = ["scene_type", "lighting", "camera_elevation", "table_appearance", "target_reach",
          "target_placement", "distractors", "outcome"]
STATIC = ["lighting", "camera_elevation", "table_appearance", "scene_type"]
ORD = {"camera_elevation": {"low_level": 0, "oblique": 1, "high_overhead": 2},
       "target_reach": {"near_robot": 0, "middle": 1, "far_reach": 2}}


def load(path):
    rows = []
    for line in open(path):
        r = json.loads(line)
        p = r["parsed"] or {}
        rows.append({"episode_index": r["episode_index"], "valid": r["valid"],
                     **{f: p.get(f) for f in FIELDS}, "target_object": p.get("target_object"),
                     "n_objects": len(p.get("objects", [])) if p else None})
    return pd.DataFrame(rows)


def rankdata(x):
    return pd.Series(x).rank().to_numpy()


def spearman(a, b):
    if len(a) < 10:
        return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def auc(pos, neg):
    """P(随机一个 pos 样本的值 < 随机一个 neg 样本的值), 即值越小越像 pos。"""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) < 5 or len(neg) < 5:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return float(1 - (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bal_acc(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    if y.all() or (~y).all():
        return np.nan
    return float(((p & y).sum() / y.sum() + (~p & ~y).sum() / (~y).sum()) / 2)


def boot(fn, *cols):
    n = len(cols[0])
    if n < 10:
        return (np.nan, np.nan)
    vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        vals.append(fn(*[np.asarray(c)[i] for c in cols]))
    return tuple(np.nanpercentile(vals, [2.5, 97.5]).round(3))


def fmt(v, ci=None):
    s = "nan" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    return s if ci is None else f"{s} [{ci[0]}, {ci[1]}]"


files = sorted(f for f in glob.glob(f"{D}/*__f*.jsonl") if not f.endswith("_test.jsonl"))
labels = {}
for f in files:
    m = re.match(r"(.+)__f(\d+)\.jsonl", os.path.basename(f))
    labels[(m.group(1), int(m.group(2)))] = load(f).merge(obj, on="episode_index", how="left")
summ = pd.DataFrame([json.loads(x) for x in open(f"{D}/summary.jsonl")])
summ = summ[~summ.get("test", False).astype(bool)]
summ["key"] = list(zip(summ["model"].str.split("/").str[-1], summ["n_frames"]))
speed = {k: r for k, r in zip(summ["key"], summ.to_dict("records"))}  # 同一配置跑过多次取最后一次

rows, dist_rows, unc_rows, tail_rows = [], [], [], []
# (名字, 指标列, 分位, 哪一端, 字段, 模型应给的值): 尾部 = 全体 3250 的最暗 5% / 俯视角最高、最低 5% / 抓取最远 10%
TAILS = [("dark5%", "c_p10", 0.05, "low", "lighting", "too_dark"),
         ("high5%", "pitch_xyz", 0.95, "high", "camera_elevation", "high_overhead"),
         ("low5%", "pitch_xyz", 0.05, "low", "camera_elevation", "low_level"),
         ("far10%", "reach_dist", 0.90, "high", "target_reach", "far_reach")]
for (model, n), d in sorted(labels.items()):
    v = d[d["valid"]]
    r = {"model": model, "frames": n, "n": len(d), "valid": round(v.shape[0] / len(d), 4)}
    if (model, n) in speed:
        s = speed[(model, n)]
        r["s/clip"] = s["s_per_clip"]
        r["gpu_s/clip"] = s["gpu_s_per_clip"]
        r["in_tok"] = s["in_tokens_per_clip"]
    # lighting
    dk, nm = v[v["lighting"] == "too_dark"], v[v["lighting"] == "normal"]
    r["dark_share"] = round(len(dk) / len(v), 3)
    r["c_p10 dark|normal"] = f"{dk['c_p10'].median():.1f} | {nm['c_p10'].median():.1f}"
    r["light_AUC"] = fmt(auc(dk["c_p10"], nm["c_p10"]))
    # elevation
    e = v[v["camera_elevation"].isin(ORD["camera_elevation"])].dropna(subset=["pitch_xyz"])
    a, b = e["camera_elevation"].map(ORD["camera_elevation"]).to_numpy(), e["pitch_xyz"].to_numpy()
    r["elev_rho"] = fmt(spearman(a, b), boot(spearman, a, b))
    # reach
    g = v[v["target_reach"].isin(ORD["target_reach"])].dropna(subset=["reach_dist"])
    a, b = g["target_reach"].map(ORD["target_reach"]).to_numpy(), g["reach_dist"].to_numpy()
    r["reach_rho"] = fmt(spearman(a, b), boot(spearman, a, b))
    # placement (elevated 的 z_grasp 应该更高 -> 用 -z 让 "值越小越像 elevated")
    el, on = v[v["target_placement"] == "elevated"], v[v["target_placement"] == "on_surface"]
    r["elev_place n"] = len(el)
    r["place_AUC(z)"] = fmt(auc(-el["z_grasp"], -on["z_grasp"]))
    # outcome
    o = v[v["outcome"].isin(["success", "failure"])].dropna(subset=["is_episode_successful"])
    y, p = o["is_episode_successful"].to_numpy(bool), (o["outcome"] == "success").to_numpy()
    r["outcome_bacc"] = fmt(bal_acc(y, p), boot(bal_acc, y, p))
    r["outcome_unclear"] = round((v["outcome"] == "unclear").mean(), 3)
    rows.append(r)
    # 客观指标的极端尾部: 模型抓到了多少 (召回), 模型说"极端"时有多少真在尾部 (精确)
    t = {"model": model, "frames": n}
    for name, col, q, side, fld, val in TAILS:
        thr = obj[col].quantile(q)
        inn = (v[col] <= thr) if side == "low" else (v[col] >= thr)
        said = v[fld] == val
        t[f"{name} recall"] = round(float(said[inn].mean()), 3) if inn.any() else np.nan
        t[f"{name} prec"] = round(float(inn[said].mean()), 3) if said.any() else np.nan
        t[f"{name} n_said"] = int(said.sum())
    tail_rows.append(t)
    for fld in FIELDS:
        vc = v[fld].value_counts(normalize=True)
        dist_rows.append({"model": model, "frames": n, "field": fld,
                          "dist": ", ".join(f"{k} {x:.2f}" for k, x in vc.items()),
                          "max_share": round(vc.max(), 3)})
        unc_rows.append({"model": model, "frames": n, "field": fld, "unclear": round((v[fld] == "unclear").mean(), 3)})

main = pd.DataFrame(rows)
tails = pd.DataFrame(tail_rows)
dist = pd.DataFrame(dist_rows)
unc = pd.DataFrame(unc_rows).pivot_table(index=["model", "frames"], columns="field", values="unclear")

stab_rows = []
for (model, n), d in sorted(labels.items()):
    if n == 4 or (model, 4) not in labels:
        continue
    ref = labels[(model, 4)].set_index("episode_index")
    cur = d.set_index("episode_index")
    both = ref.index.intersection(cur.index)
    stab_rows.append({"model": model, "frames": n, **{f: round(float((cur.loc[both, f] == ref.loc[both, f]).mean()), 3)
                                                      for f in STATIC}})
stab = pd.DataFrame(stab_rows)

def md(t, index=False):
    try:
        return t.to_markdown(index=index)
    except ImportError:  # 没装 tabulate 时退回纯文本
        return "```\n" + t.to_string(index=index) + "\n```"


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 120)
out = ["# 帧数实验评估 (prompt v1)\n", "## 主表\n", md(main),
       "\n\n## 客观指标尾部: 召回 / 精确\n", md(tails),
       "\n\n## 各字段 unclear 比例\n", md(unc.round(3), True),
       "\n\n## 静态字段与 4 帧结果的一致率 (同一模型)\n", md(stab) if len(stab) else "(无)",
       "\n\n## 各字段分布 (max_share > 0.9 = 没有区分度)\n", md(dist)]
for name, t in [("主表", main), ("尾部 召回/精确", tails), ("unclear", unc.round(3)), ("静态稳定性 (vs f4)", stab)]:
    print(f"\n== {name} ==\n{t.to_string()}")
print("\n== 分布 (只列 4 帧) ==")
print(dist[dist["frames"] == 4].to_string(index=False))
with open(f"{D}/eval_grid.md", "w") as f:
    f.write("\n".join(out) + "\n")
print(f"\n写入: {D}/eval_grid.md")
