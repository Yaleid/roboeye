"""CLIP 文字匹配 baseline (Lingwei 的 clip_text_scores.py 输出) 与 VLM 在 human300 上的对比。
CLIP 的预测: 每个字段在该字段的几个条件里取相似度最高的一类 (zero-shot argmax)。
为了不把 baseline 做弱, 同时报告两种:
  raw      = 直接取最高分
  centered = 每个条件先减去它在全部 3250 个片段上的平均分, 再取最高分
             (常用的 zero-shot 校正, 去掉 "某句描述天生分数高" 的偏差; 不用任何人工标签)
对比对象: 32B final / 4B final / 4B LoRA final (与 eval_human300.py 同一口径), 以及 "永远猜最多的那一类" (多数类)。
指标: 准确率、kappa、平衡准确率 (各类召回的平均; 类别不平衡时比准确率可靠)、各类召回; 区间按场景整体抽样。
另外 (不需要人工标签, 用全部 3250 个片段):
  光照: CLIP 的 (太暗分 - 正常分) 对人工 too_dark 的 AUC (不依赖阈值, 对 CLIP 最有利的比法)
  视角 / 远近: CLIP 的 (高分 - 低分)、(远分 - 近分) 与元数据 pitch_xyz、reach_dist 的 Spearman 相关
用法: python scripts/eval_clip.py [--lora Qwen3-VL-4B-lora-v1] [--scores data/clip_text_scores.parquet]
输出: 终端 + results/clip/eval_clip.md"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

RE = os.environ["RE"]
ap = argparse.ArgumentParser()
ap.add_argument("--scores", default=f"{RE}/data/clip_text_scores.parquet")
ap.add_argument("--lora", default="Qwen3-VL-4B-lora-v1")
ap.add_argument("--boot", type=int, default=1000)
args = ap.parse_args()
rng = np.random.default_rng(0)
FIELDS = ["lighting", "table_appearance", "distractors", "target_placement"]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

# ---- CLIP 分数 -> 每个字段的预测 ----
S = pd.read_parquet(args.scores).set_index("episode_index")
print(f"CLIP 分数: {len(S)} 个片段 x {S.shape[1]} 个条件")
groups = {}
for c in S.columns:
    f, lv = c.split("__")
    groups.setdefault(f, []).append(lv)
print("字段与条件:", groups)


def clip_pred(centered):
    out = {}
    for f, lvs in groups.items():
        m = S[[f"{f}__{lv}" for lv in lvs]].to_numpy()
        if centered:
            m = m - m.mean(axis=0, keepdims=True)
        out[f] = pd.Series(np.array(lvs)[m.argmax(1)], index=S.index)
    return pd.DataFrame(out)


CLIP = {"CLIP raw": clip_pred(False), "CLIP centered": clip_pred(True)}

# ---- 人工标注、场景、VLM 预测 (与 eval_human300.py 一致) ----
H = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RE}/results/human300/h300_p*.csv"))],
              ignore_index=True).drop_duplicates("episode_index", keep="last").set_index("episode_index")
man = pd.read_parquet(f"{RE}/data/manifest.parquet")[["episode_index", "subset"]]
obj = pd.read_parquet(f"{RE}/data/objective_v2.parquet")
sc = man.merge(obj.drop(columns=["subset"], errors="ignore"), on="episode_index", how="left")
sc["scene"] = sc["subset"].astype(str) + "|" + (sc[["cam_x", "cam_y", "cam_z"]] / 0.02).round().astype("Int64") \
    .astype(str).agg(",".join, axis=1)
SCENE = sc.set_index("episode_index")["scene"]


def load(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if r.get("valid") and r.get("parsed"):
                out[r["episode_index"]] = r["parsed"]
    return out


def light2(x):
    return None if x is None else {"too_dark": "too_dark", "unclear": "unclear"}.get(x, "normal")


SYS = {}
for name, main_p, l2_p in [
        ("32B final", "labels/v1/Qwen3-VL-32B-Instruct-FP8__f4.jsonl", "variants/Qwen3-VL-32B-Instruct-FP8/L2.jsonl"),
        ("4B final", "labels/v1/Qwen3-VL-4B-Instruct__f4.jsonl", "variants/Qwen3-VL-4B-Instruct/L2.jsonl"),
        ("4B LoRA final", f"labels/v1/{args.lora}__f4.jsonl", f"variants/{args.lora}/L2.jsonl")]:
    mp, lp = load(f"{RE}/results/{main_p}"), load(f"{RE}/results/{l2_p}")
    if mp and lp:
        SYS[name] = {e: {f: p.get(f) for f in FIELDS} | {"lighting": light2(lp.get(e, {}).get("lighting"))}
                     for e, p in mp.items()}
for k, df in CLIP.items():
    SYS[k] = {e: {f: (r[f] if f in r else None) for f in FIELDS} for e, r in df.to_dict("index").items()}


def kappa(y, p):
    po = np.mean(y == p)
    pe = sum(np.mean(y == c) * np.mean(p == c) for c in set(y) | set(p))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def bal_acc(y, p):
    return np.mean([np.mean(p[y == c] == c) for c in np.unique(y)])


def ci(y, p, s, fn):
    uniq = np.unique(s)
    idx = {u: np.flatnonzero(s == u) for u in uniq}
    v = [fn(y[ii], p[ii]) for ii in (np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
                                      for _ in range(args.boot))]
    return tuple(np.round(np.nanpercentile(v, [2.5, 97.5]), 3))


rows = []
for f in FIELDS:
    h = H[f].dropna()
    h = h[h != "unclear"]
    common = [e for e in h.index if all(e in SYS[n] and SYS[n][e].get(f) is not None for n in SYS)]
    y = h.loc[common].astype(str).to_numpy()
    s = SCENE.reindex(common).fillna("?").to_numpy()
    maj = pd.Series(y).mode()[0]
    preds = {n: np.array([str(SYS[n][e][f]) for e in common]) for n in SYS} | {"多数类": np.full(len(y), maj)}
    for n, p in preds.items():
        r = {"field": f, "system": n, "n": len(y), "acc": round(float(np.mean(y == p)), 3),
             "kappa": round(float(kappa(y, p)), 3), "kappa_CI": ci(y, p, s, kappa),
             "bal_acc": round(float(bal_acc(y, p)), 3), "bal_acc_CI": ci(y, p, s, bal_acc)}
        for c in sorted(set(y)):
            r[f"recall[{c}]"] = f"{np.mean(p[y == c] == c):.2f} ({int((y == c).sum())})"
        rows.append(r)
T = pd.DataFrame(rows)
out = ["# CLIP 文字匹配 vs VLM (human300)\n", f"同一批片段上比较 (所有系统都有预测、人工不是 unclear)。区间按场景整体抽样 {args.boot} 次。\n"]
for f in FIELDS:
    t = T[T.field == f].dropna(axis=1, how="all")
    print(f"\n== {f} =="); print(t.drop(columns="field").to_string(index=False))
    out += [f"\n## {f}\n", "```", t.drop(columns="field").to_string(index=False), "```"]

# ---- 不依赖阈值的比较 ----
print("\n== 不依赖阈值 ==")
extra = []
hl = H["lighting"].dropna()
hl = hl[hl != "unclear"]
e = [i for i in hl.index if i in S.index]
yb = (hl.loc[e] == "too_dark").to_numpy()
sd = (S.loc[e, "lighting__too_dark"] - S.loc[e, "lighting__normal"]).to_numpy()
order = sd.argsort()
ranks = np.empty(len(sd)); ranks[order] = np.arange(1, len(sd) + 1)
auc = (ranks[yb].sum() - yb.sum() * (yb.sum() + 1) / 2) / (yb.sum() * (~yb).sum())
extra.append(f"光照: CLIP (太暗分 - 正常分) 对人工 too_dark 的 AUC = {auc:.3f} (n={len(e)}, 太暗 {int(yb.sum())}; 0.5 = 随机)")
for f, hi, lo, col in [("camera_elevation", "high", "low", "pitch_xyz"), ("target_reach", "far", "near", "reach_dist")]:
    if f"{f}__{hi}" in S and col in sc:
        d = sc.set_index("episode_index")[[col]].join((S[f"{f}__{hi}"] - S[f"{f}__{lo}"]).rename("clip")).dropna()
        rho = d[col].rank().corr(d["clip"].rank())
        sv = SCENE.reindex(d.index).to_numpy()
        uniq = np.unique(sv)
        idx = {u: np.flatnonzero(sv == u) for u in uniq}
        bs = []
        for _ in range(args.boot):
            ii = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
            bs.append(d[col].iloc[ii].rank().corr(d["clip"].iloc[ii].rank()))
        extra.append(f"{f}: CLIP ({hi}分 - {lo}分) 与 {col} 的 Spearman rho = {rho:.3f} "
                     f"{tuple(float(x) for x in np.round(np.percentile(bs, [2.5, 97.5]), 3))} (n={len(d)}, 场景 {len(uniq)})")
for x in extra:
    print(x)
out += ["\n## 不依赖阈值\n"] + [f"- {x}" for x in extra]
os.makedirs(f"{RE}/results/clip", exist_ok=True)
T.to_csv(f"{RE}/results/clip/eval_clip.csv", index=False)
open(f"{RE}/results/clip/eval_clip.md", "w").write("\n".join(out) + "\n")
print("\n写入: results/clip/eval_clip.md, eval_clip.csv")
