"""评估 pilot: 各模型 vs 人工标注 (固定字段), outcome vs DROID 成败标签, 模型间一致率, 速度。
输入: data/pilot_ids.parquet, results/pilot/<版本>/*.jsonl + summary.jsonl, results/pilot/human/*.csv
输出: 打印报告, 并写入 results/pilot/<版本>/eval_report.md"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_prompt import CLOSED_FIELDS, VERSION  # noqa: E402

RE = os.environ["RE"]
OUT = f"{RE}/results/pilot/{VERSION}"
FIELDS = [f for f in CLOSED_FIELDS if f != "outcome"]
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def table(df):
    if not len(df):
        say("(无数据)")
    else:
        try:
            say(df.to_markdown())
        except ImportError:  # 集群环境没装 tabulate 时退回纯文本
            say("```\n" + df.to_string() + "\n```")
    say()


ids = pd.read_parquet(f"{RE}/data/pilot_ids.parquet")
ids["episode_index"] = ids["episode_index"].astype(int)

# ---------- 模型输出 ----------
models = {}
for p in sorted(glob.glob(f"{OUT}/*.jsonl")):
    if p.endswith("summary.jsonl"):
        continue
    rows = [json.loads(x) for x in open(p)]
    name = os.path.basename(p)[:-6]
    recs = []
    for r in rows:
        d = {"episode_index": int(r["episode_index"]), "valid": r["valid"]}
        if r["parsed"]:
            d.update({f: r["parsed"].get(f) for f in CLOSED_FIELDS})
            d["n_objects"] = len(r["parsed"].get("objects", []))
            d["attempted_task"] = r["parsed"].get("attempted_task", "")
        recs.append(d)
    models[name] = pd.DataFrame(recs).set_index("episode_index")
say(f"# Pilot 评估（prompt {VERSION}，{len(ids)} 个片段）\n")

say("## 1. 速度与 JSON 合格率\n")
summ = [json.loads(x) for x in open(f"{OUT}/summary.jsonl")] if os.path.exists(f"{OUT}/summary.jsonl") else []
sdf = pd.DataFrame(summ)
if len(sdf):
    sdf["model"] = sdf["model"].str.split("/").str[-1]
    sdf = sdf.drop_duplicates("model", keep="last").set_index("model")
    sdf["valid_rate"] = (sdf["valid"] / sdf["n"]).round(3)
    table(sdf[["tp", "valid_rate", "load_s", "gen_s", "s_per_clip", "gpu_s_per_clip"]])
missing = [m for m in ["Qwen3-VL-32B-Instruct-FP8", "Qwen3-VL-8B-Instruct", "Qwen3-VL-4B-Instruct",
                       "Qwen3-VL-2B-Instruct", "Qwen2.5-VL-3B-Instruct"] if m not in models]
if missing:
    say(f"缺少结果的模型: {missing}\n")

# ---------- 人工标注 ----------
humans = {}
for p in sorted(glob.glob(f"{RE}/results/pilot/human/*.csv")):
    h = pd.read_csv(p, dtype=str).fillna("")
    h["episode_index"] = h["episode_index"].astype(int)
    who = h["labeler"].replace("", np.nan).dropna()
    name = who.iloc[0] if len(who) else os.path.basename(p)
    h = h.set_index("episode_index")
    done = (h[FIELDS] != "").all(axis=1)
    say(f"人工标注 {name}: 完成 {int(done.sum())}/{len(h)}")
    humans[name] = h[done]
say()

if len(humans) >= 2:
    say("## 2. 人与人一致率（字段可靠性的上限）\n")
    (a, ha), (b, hb) = list(humans.items())[:2]
    common = ha.index.intersection(hb.index)
    r = []
    for f in FIELDS:
        x, y = ha.loc[common, f], hb.loc[common, f]
        r.append({"field": f, "n": len(common), "agree": round((x == y).mean(), 3),
                  "kappa": round(cohen_kappa_score(x, y), 3) if len(set(x) | set(y)) > 1 else np.nan})
    table(pd.DataFrame(r).set_index("field"))
    cons = {}
    for f in FIELDS:
        x, y = ha.loc[common, f], hb.loc[common, f]
        cons[f] = x[x == y]
    say("后面的\"模型 vs 人工\"使用两人一致的片段作为真值。\n")
elif len(humans) == 1:
    (a, ha), = humans.items()
    cons = {f: ha[f] for f in FIELDS}
    say("只有一位标注人，以其标注作真值（无法估计人与人一致率）。\n")
else:
    cons = None
    say("还没有人工标注，跳过与人工的对比。\n")

if cons is not None and models:
    say("## 3. 模型 vs 人工：准确率（括号内为 kappa）\n")
    acc = {}
    for m, df in models.items():
        col = {}
        for f in FIELDS:
            t = cons[f]
            idx = t.index.intersection(df.index[df["valid"]])
            if not len(idx):
                col[f] = ""
                continue
            p = df.loc[idx, f].astype(str)
            k = cohen_kappa_score(t.loc[idx], p) if len(set(t.loc[idx]) | set(p)) > 1 else np.nan
            col[f] = f"{(p == t.loc[idx]).mean():.2f} ({k:.2f}, n={len(idx)})"
        acc[m] = col
    table(pd.DataFrame(acc))

if models:
    say("## 4. outcome vs DROID 成败标签\n")
    y = ids.set_index("episode_index")["is_episode_successful"].astype(bool)
    r = []
    for m, df in models.items():
        v = df[df["valid"]]
        idx = v.index.intersection(y.index)
        pred = v.loc[idx, "outcome"]
        yt = y.loc[idx].to_numpy(dtype=bool)
        pred = pred.to_numpy()
        covered = (pred == "success") | (pred == "failure")
        p_strict = np.where(covered, pred == "success", ~yt)   # unclear 一律算错
        r.append({"model": m, "n": len(idx),
                  "balanced_acc(unclear算错)": round(balanced_accuracy_score(yt, p_strict), 3)
                  if len(set(yt)) > 1 else np.nan,
                  "balanced_acc(只算非unclear)": round(balanced_accuracy_score(yt[covered], pred[covered] == "success"), 3)
                  if covered.sum() and len(set(yt[covered])) > 1 else np.nan,
                  "unclear比例": round(1 - covered.mean(), 3),
                  "失败样本召回": round(float(np.mean(pred[~yt] == "failure")), 3) if (~yt).sum() else np.nan})
    table(pd.DataFrame(r).set_index("model"))

    say("## 5. 各字段的取值分布（看是否塌缩成同一个值）\n")
    for f in FIELDS:
        dist = {m: df.loc[df["valid"], f].value_counts().to_dict() for m, df in models.items()}
        for hn, h in humans.items():
            dist["人工:" + hn] = h[f].value_counts().to_dict()
        say(f"**{f}**")
        table(pd.DataFrame(dist).fillna(0).astype(int))

    ref = "Qwen3-VL-32B-Instruct-FP8" if "Qwen3-VL-32B-Instruct-FP8" in models else next(iter(models))
    say(f"## 6. 各模型与 {ref} 的一致率（教师候选的参照）\n")
    r = {}
    for m, df in models.items():
        if m == ref:
            continue
        idx = df.index[df["valid"]].intersection(models[ref].index[models[ref]["valid"]])
        r[m] = {f: round((df.loc[idx, f] == models[ref].loc[idx, f]).mean(), 2) for f in FIELDS + ["outcome"]}
    table(pd.DataFrame(r))

    say("## 7. 物体数量与 clutter 自洽性\n")
    r = []
    for m, df in models.items():
        v = df[df["valid"]]
        exp = pd.cut(v["n_objects"], [-1, 3, 8, 999], labels=["clean", "moderate", "cluttered"]).astype(str)
        r.append({"model": m, "平均物体数": round(v["n_objects"].mean(), 1),
                  "clutter与物体数一致": round((exp == v["clutter"]).mean(), 2)})
    table(pd.DataFrame(r).set_index("model"))

with open(f"{OUT}/eval_report.md", "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print(f"\n报告已写入 {OUT}/eval_report.md")
