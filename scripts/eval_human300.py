"""最终评估: human300 (人工测试集) + 补充验证。human300 的 CSV 一到就运行, 不再根据结果改任何 prompt 或定义。
输入: results/human300/h300_p1.csv, h300_p2.csv, h300_p3.csv (标注页面导出), 以及已有的模型结果。
内容:
 A. 4 个 VLM 字段 (光照、桌面外观、干扰物、放置) 与人工比: 准确率、Cohen's kappa、平衡准确率、各档召回。
    参与比较: 32B / 8B / 4B 的 v1 主 prompt (1/2/4/7 帧), 32B / 4B 的光照 L2, 以及 --lora 给出的学生模型结果。
    - 光照: 模型的 too_bright_or_glare 并入 normal (与最终方案一致)。
    - 人工选 unclear 的片段不计入该字段 (同时报告各方 unclear 比例)。
 B. 帧数补充验证: 同一模型 4 帧 vs 7 帧 (以及 1/2 帧) 在人工标准下的准确率, 检验 "4 帧够用"。
 C. teacher 选择: 32B 与 8B、4B 在各字段上谁更接近人工。
 D. 置信区间一律按场景整体抽样 (cluster bootstrap): 同一场景 (采集地点 + 相机位置) 的片段一起抽,
    因为 3250 个片段只有约 432 个场景, 按片段抽会让区间偏窄。
 E. 对 LoRA 学生模型: human300 按 "场景在训练集出现过 / 没出现过" 分开报告 (data/lora/split.parquet)。
 F. 视角、远近: VLM (v1, 4 帧) 与元数据的 Spearman 相关, 在全部 3250 个片段上用场景 bootstrap 重算区间。
用法: python scripts/eval_human300.py [--lora Qwen3-VL-4B-lora-v1]  (学生模型的结果按标准路径读取, 由 student_label.sbatch 生成)
输出: 终端 + results/human300/eval_human300.md"""
import argparse
import glob
import os
import warnings

import numpy as np
import pandas as pd

from label_store import read_labels

warnings.filterwarnings("ignore", category=RuntimeWarning)
RE = os.environ["RE"]
ap = argparse.ArgumentParser()
ap.add_argument("--lora", default="", help="学生模型名 (合并后的模型目录名, 例如 Qwen3-VL-4B-lora-v1), 可选")
ap.add_argument("--boot", type=int, default=1000)
args = ap.parse_args()
rng = np.random.default_rng(0)
FIELDS = ["lighting", "table_appearance", "distractors", "target_placement"]

# ---- 人工标注 ----
files = sorted(glob.glob(f"{RE}/results/human300/h300_p*.csv"))
H = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates("episode_index", keep="last")
H = H.set_index("episode_index")
print(f"人工标注: {len(files)} 个文件, {len(H)} 个片段; 每个字段已标数量:",
      {f: int(H[f].notna().sum()) for f in FIELDS})

# ---- 场景编号 (与 make_devset / make_lora_data 一致) ----
man = pd.read_parquet(f"{RE}/data/manifest.parquet")[["episode_index", "subset"]]
obj = pd.read_parquet(f"{RE}/data/objective_v2.parquet")
sc = man.merge(obj[["episode_index", "cam_x", "cam_y", "cam_z"]], on="episode_index", how="left")
sc["scene"] = sc["subset"].astype(str) + "|" + (sc[["cam_x", "cam_y", "cam_z"]] / 0.02).round().astype("Int64") \
    .astype(str).agg(",".join, axis=1)
SCENE = sc.set_index("episode_index")["scene"]
split_p = os.environ.get("LORA_SPLIT", f"{RE}/data/lora/split.parquet")
SEEN = pd.read_parquet(split_p).set_index("episode_index")["scene_in_train"] if os.path.exists(split_p) else None


def load(path):
    """Valid parsed answers per clip; falls back to data/labels/*.parquet when the JSONL is absent."""
    return read_labels(path)


def light2(x):
    return None if x is None else {"too_dark": "too_dark", "unclear": "unclear"}.get(x, "normal")


# ---- 收集所有 "系统" 的预测 ----
SYS = {}
for m in ("Qwen3-VL-32B-Instruct-FP8", "Qwen3-VL-8B-Instruct", "Qwen3-VL-4B-Instruct"):
    short = m.split("-")[2]
    for n in (1, 2, 4, 7):
        lab = load(f"{RE}/results/labels/v1/{m}__f{n}.jsonl")
        if lab:
            SYS[f"{short} v1 f{n}"] = {e: {f: (light2(p.get(f)) if f == "lighting" else p.get(f)) for f in FIELDS}
                                      for e, p in lab.items()}
    L2 = load(f"{RE}/results/variants/{m}/L2.jsonl")
    if L2 and f"{short} v1 f4" in SYS:  # 最终方案: 主字段用 v1 4 帧, 光照用 L2
        SYS[f"{short} final"] = {e: dict(SYS[f"{short} v1 f4"].get(e, {}), lighting=light2(p.get("lighting")))
                                 for e, p in L2.items()}
if args.lora:
    main_s = load(f"{RE}/results/labels/v1/{args.lora}__f4.jsonl")
    l2_s = load(f"{RE}/results/variants/{args.lora}/L2.jsonl")
    print(f"学生模型 {args.lora}: 主字段 {len(main_s)} / 光照 {len(l2_s)}")
    SYS["4B LoRA final"] = {e: {f: p.get(f) for f in FIELDS} | {"lighting": light2(l2_s.get(e, {}).get("lighting"))}
                            for e, p in main_s.items()}


def kappa(y, p):
    labels = sorted(set(y) | set(p))
    po = np.mean(y == p)
    pe = sum(np.mean(y == c) * np.mean(p == c) for c in labels)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def bal_acc(y, p):
    cls = [c for c in np.unique(y)]
    return np.mean([np.mean(p[y == c] == c) for c in cls]) if cls else np.nan


def cluster_ci(y, p, scenes, fn):
    """按场景整体抽样的 bootstrap 95% 区间。"""
    uniq = np.unique(scenes)
    idx = {s: np.flatnonzero(scenes == s) for s in uniq}
    vals = []
    for _ in range(args.boot):
        pick = rng.choice(uniq, len(uniq))
        ii = np.concatenate([idx[s] for s in pick])
        vals.append(fn(y[ii], p[ii]))
    return tuple(np.round(np.nanpercentile(vals, [2.5, 97.5]), 3))


def score(name, field, eps=None):
    pred = SYS[name]
    h = H[field].dropna()
    h = h[h != "unclear"]
    if eps is not None:
        h = h[h.index.isin(eps)]
    common = [e for e in h.index if e in pred and pred[e].get(field) is not None]
    if len(common) < 5:
        return None
    y = h.loc[common].astype(str).to_numpy()
    p = np.array([str(pred[e][field]) for e in common])
    s = SCENE.reindex(common).fillna("?").to_numpy()
    r = {"system": name, "field": field, "n": len(common), "n_scenes": len(np.unique(s)),
         "acc": round(float(np.mean(y == p)), 3), "acc_CI": cluster_ci(y, p, s, lambda a, b: np.mean(a == b)),
         "kappa": round(float(kappa(y, p)), 3), "kappa_CI": cluster_ci(y, p, s, kappa),
         "bal_acc": round(float(bal_acc(y, p)), 3), "model_unclear": round(float(np.mean(p == "unclear")), 3)}
    for c in sorted(set(y)):
        m = y == c
        r[f"recall[{c}]"] = f"{np.mean(p[m] == c):.2f} ({int(m.sum())})"
    return r


out = ["# human300 最终评估\n", f"人工标注 {len(H)} 个片段。置信区间按场景整体抽样 ({args.boot} 次)。\n"]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)


def md(t):
    try:
        return t.to_markdown(index=False)
    except ImportError:
        return "```\n" + t.to_string(index=False) + "\n```"


# A + C: 最终方案, 各模型
order = [s for s in ["32B final", "8B final", "4B final", "4B LoRA final", "32B v1 f4", "8B v1 f4", "4B v1 f4"] if s in SYS]
for f in FIELDS:
    rows = [r for r in (score(s, f) for s in order) if r]
    t = pd.DataFrame(rows)
    print(f"\n== A/C. {f}: 各系统与人工 ==\n{t.to_string(index=False)}")
    out += [f"\n## {f}\n", md(t)]

# B: 帧数
rows = []
for m in ("32B", "8B", "4B"):
    for n in (1, 2, 4, 7):
        name = f"{m} v1 f{n}"
        if name in SYS:
            for f in FIELDS[1:]:  # 光照最终用 L2, 帧数只看主 prompt 的三个字段
                r = score(name, f)
                if r:
                    rows.append({"model": m, "frames": n, "field": f, "n": r["n"], "acc": r["acc"], "acc_CI": r["acc_CI"],
                                 "kappa": r["kappa"]})
tb = pd.DataFrame(rows)
if len(tb):
    piv = tb.pivot_table(index=["model", "field"], columns="frames", values="acc")
    print(f"\n== B. 帧数: 各字段准确率 (列 = 帧数) ==\n{piv.round(3).to_string()}")
    out += ["\n## 帧数补充验证 (准确率)\n", md(piv.round(3).reset_index())]

# E: LoRA 学生, 场景见过 / 没见过
if "4B LoRA final" in SYS and SEEN is not None:
    rows = []
    for seen in (True, False):
        eps = set(SEEN[SEEN == seen].index)
        for s in ("32B final", "4B final", "4B LoRA final"):
            for f in FIELDS:
                r = score(s, f, eps)
                if r:
                    rows.append({"scene_in_train": seen, "system": s, "field": f, "n": r["n"], "acc": r["acc"],
                                 "acc_CI": r["acc_CI"], "kappa": r["kappa"]})
    te = pd.DataFrame(rows)
    print(f"\n== E. LoRA: 场景在训练集中出现过 / 没出现过 ==\n{te.to_string(index=False)}")
    out += ["\n## LoRA：按场景是否见过分开\n", md(te)]

# F: 视角、远近 (全部 3250, 场景 bootstrap)
ORD = {"camera_elevation": ({"low_level": 0, "oblique": 1, "high_overhead": 2}, "pitch_xyz"),
       "target_reach": ({"near_robot": 0, "middle": 1, "far_reach": 2}, "reach_dist")}


def spearman(a, b):
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]) if len(a) > 10 else np.nan


rows = []
o = obj.set_index("episode_index")
for m in ("Qwen3-VL-32B-Instruct-FP8", "Qwen3-VL-8B-Instruct", "Qwen3-VL-4B-Instruct"):
    lab = load(f"{RE}/results/labels/v1/{m}__f4.jsonl")
    for f, (mp, col) in ORD.items():
        e = [k for k, p in lab.items() if p.get(f) in mp and pd.notna(o[col].get(k, np.nan))]
        a = np.array([mp[lab[k][f]] for k in e], float)
        b = o.loc[e, col].to_numpy(float)
        if len(e) < 10:
            continue
        s = SCENE.reindex(e).fillna("?").to_numpy()
        rows.append({"model": m.split("-")[2], "field": f, "n": len(e), "n_scenes": len(np.unique(s)),
                     "rho": round(spearman(a, b), 3), "rho_CI_scene": cluster_ci(a, b, s, spearman)})
tf = pd.DataFrame(rows)
print(f"\n== F. 视角/远近: VLM (v1, 4 帧) 与元数据, 场景 bootstrap ==\n{tf.to_string(index=False)}")
out += ["\n## 视角、远近：VLM 与元数据（全部 3250 个片段，场景 bootstrap）\n", md(tf)]

# G: 稳定性 (同一模型同一配置重复运行的一致率; 重复运行文件名带 _rerun 后缀)
rows = []
_reruns = sorted(glob.glob(f"{RE}/results/labels/v1/*__f*_rerun*.jsonl"))
if not _reruns and os.path.exists(f"{RE}/data/labels/vlm_labels_v1.parquet"):  # fresh clone: runs listed in the compact table
    _runs = pd.read_parquet(f"{RE}/data/labels/vlm_labels_v1.parquet", columns=["run"])["run"].astype(str).unique()
    _reruns = sorted(f"{RE}/results/labels/v1/{r}.jsonl" for r in _runs if "_rerun" in r)
for f_re in _reruns:
    base = f_re.split("_rerun")[0] + ".jsonl"
    a, b = load(base), load(f_re)
    common = [e for e in b if e in a]
    if not common:
        continue
    r = {"run": os.path.basename(f_re), "n": len(common)}
    for f in FIELDS + ["camera_elevation", "target_reach", "outcome"]:
        r[f] = round(float(np.mean([a[e].get(f) == b[e].get(f) for e in common])), 3)
    rows.append(r)
if rows:
    tg = pd.DataFrame(rows)
    print(f"\n== G. 稳定性: 重复运行与原结果的一致率 ==\n{tg.to_string(index=False)}")
    out += ["\n## 稳定性（重复运行一致率）\n", md(tg)]

# 人工的分布
dist = pd.DataFrame({f: H[f].value_counts().to_dict() for f in FIELDS}).fillna(0).astype(int)
print(f"\n== 人工标注分布 ==\n{dist.to_string()}")
out += ["\n## 人工标注分布\n", "```\n" + dist.to_string() + "\n```"]
with open(f"{RE}/results/human300/eval_human300.md", "w") as fh:
    fh.write("\n".join(out) + "\n")
print(f"\n写入: {RE}/results/human300/eval_human300.md")
