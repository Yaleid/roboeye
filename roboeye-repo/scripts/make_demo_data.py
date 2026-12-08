"""把已有结果导出成网站要用的文件 (格式见《RoboEye Demo 需求说明》), 输出到 $RE/demo/data/。
新地点 (Cosmos) 的结果、UMAP 坐标还没出来时自动跳过, 之后重跑本脚本即可补上 (会整体覆盖)。
导出内容:
  clips.parquet        每个片段一行: batch, site, collector, task_group, task_fine, instruction,
                       各工具标签 <工具>__<条件> (vlm_32b / lora_4b / clip_centered / objective), in_human300
  gaps.csv             每个 batch x 标签来源 x 条件的缺口矩阵 (规则同 gap_matrix.py)
  gap_explain.csv      原批次 32B 正式缺口的 p / q / 按地点分层 / 归类 / 原因 / 建议 / 地点构成
  accuracy.csv         人工抽查准确度 (human300), 每个字段 x 工具
  cost.csv             每种工具的速度和成本
  human300.parquet     人工标注
  agreement_new.csv    新地点上各工具与 32B 的一致率 (有才导出)
  umap.parquet         CLIP 的 UMAP 坐标和簇 (有才导出)
  thumbs/<6 位编号>/0-3.webp  缩略图, 默认 480 像素宽 (已存在的不重做, --rethumb 强制重做)
  datasets.json        各数据集在网站上显示的名称和说明
用法: python scripts/make_demo_data.py [--no-thumbs]
然后: tar -czf share/demo_data.tar.gz -C demo data   (下载到自己电脑, 解压到网站目录的 demo/data/)"""
import argparse
import ast
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cond_sources import load_sources  # noqa: E402

RE = os.environ["RE"]
ap = argparse.ArgumentParser()
ap.add_argument("--no-thumbs", action="store_true")
ap.add_argument("--thumb-size", type=int, default=480, help="缩略图宽度 (像素); 原帧是 640")
ap.add_argument("--rethumb", action="store_true", help="重新生成全部缩略图 (改了尺寸时用)")
args = ap.parse_args()
OUT = f"{RE}/demo/data"
os.makedirs(OUT, exist_ok=True)
TOOLS = ["vlm_32b", "lora_4b", "clip_centered", "objective"]
CONDS = ["lighting", "table_appearance", "distractors", "elevation", "reach"]
CONTENT = ["lighting", "table_appearance", "distractors"]

# ---------- clips ----------
h300 = set(pd.read_parquet(f"{RE}/data/human300_ids.parquet")["episode_index"].astype(int))
batches = []
specs = [("original", "task_family", "manifest", "")]
if os.path.exists(f"{RE}/data/task_family_cosmos.parquet"):
    specs.append(("new", "task_family_cosmos", "manifest_cosmos", "_cosmos"))
for batch, tf, mf, suf in specs:
    t = pd.read_parquet(f"{RE}/data/{tf}.parquet")
    m = pd.read_parquet(f"{RE}/data/{mf}.parquet").drop_duplicates("episode_index").set_index("episode_index")
    ids = t["episode_index"].astype(int).tolist()
    T = load_sources(RE, ids=ids, suffix=suf)
    keep = [f"{a}__{c}" for a in TOOLS for c in CONDS if f"{a}__{c}" in T]
    if "objective__lighting" in keep:
        keep.remove("objective__lighting")  # 客观亮度指标不可靠 (一半是深色台面), 不进网站
    t = t.assign(task_fine=t["task_fine"] if "task_fine" in t else None)
    d = t.set_index("episode_index")[["task_group", "task_fine"]].join(T[keep])
    d["site"] = m["subset"].reindex(d.index).astype(str)
    d["collector"] = m["collector_id"].reindex(d.index).astype(str)
    d["instruction"] = m["language_instruction"].reindex(d.index)
    d["batch"] = batch
    d["in_human300"] = d.index.isin(h300)
    batches.append(d.reset_index())
    print(f"{batch}: {len(d)} 个片段, 标签列 {len(keep)}")
clips = pd.concat(batches, ignore_index=True)
for c in [c for c in clips.columns if "__" in c]:
    clips[c] = clips[c].astype("object").where(clips[c].notna(), None)
clips.to_parquet(f"{OUT}/clips.parquet", index=False)


# ---------- gaps ----------
def gaps(d, src, cond, thr=0.25):
    col = f"{src}__{cond}"
    if col not in d or d[col].notna().sum() == 0:
        return []
    sub = d[d[col].notna()]
    share = sub[col].value_counts(normalize=True)
    rows = []
    for t, st in sub.groupby("task_group"):
        cnt = st[col].value_counts()
        for lvl, p in share.items():
            e = len(st) * p
            o = int(cnt.get(lvl, 0))
            rows.append({"condition": cond, "level": lvl, "task": t, "task_n": len(st), "observed": o,
                         "expected": round(e, 2), "ratio": round(o / e, 3) if e else np.nan,
                         "candidate_gap": bool(e >= 5 and o / e < thr), "source": src})
    return rows


rows = []
for batch, d in clips.groupby("batch"):
    for src in ("vlm_32b", "lora_4b", "clip_centered"):
        for c in CONTENT:
            rows += [r | {"batch": batch} for r in gaps(d, src, c)]
    for c in ("elevation", "reach"):
        rows += [r | {"batch": batch} for r in gaps(d, "objective", c)]
G = pd.DataFrame(rows)
G.to_csv(f"{OUT}/gaps.csv", index=False)
print(f"gaps.csv: {len(G)} 行, 候选缺口 {int(G.candidate_gap.sum())} 个 (按 batch x source: "
      f"{G[G.candidate_gap].groupby(['batch', 'source']).size().to_dict()})")

# ---------- gap_explain ----------
LV = {"too_dark": "太暗", "normal": "正常", "plain_light": "素色浅色桌面", "plain_dark": "素色深色桌面",
      "textured_or_patterned": "有花纹的桌面", "few": "杂物少", "some": "杂物中等", "many": "杂物多",
      "low": "低视角", "typical": "一般视角", "high": "高视角", "near": "近处", "middle": "中间", "far": "远处"}
TASK_INHERENT = {("distractors", "few", "stack"): "叠东西本来就需要好几个物体，台面上杂物少的片段天然就少"}
E = pd.read_csv(f"{RE}/results/extra/4_gaps_tested.csv")
orig = clips[clips.batch == "original"]
out = []
for r in E.itertuples(index=False):
    cond, lvl, task = r.condition, r.level, r.task
    src = "objective" if cond in ("elevation", "reach") else "vlm_32b"
    col = f"{src}__{cond}"
    share_site = orig[orig[col].notna()].groupby("site")[col].apply(lambda s: (s == lvl).mean())
    best_site = share_site.idxmax() if len(share_site) else ""
    q = float(r.q)
    if q >= 0.05:
        cat, reason, sug = "证据不够", f"校正多重比较后不显著（q = {q:.3f}）", "暂不处理，数据更多时再看"
    elif (cond, lvl, task) in TASK_INHERENT:
        cat, reason, sug = "任务本身决定", TASK_INHERENT[(cond, lvl, task)], "不需要补采"
    elif r.ratio_site >= 0.25:
        top = "、".join(x.rsplit(" ", 1)[0] for x in str(r.任务的地点构成).split(", ")[:2])
        cat = "地点造成"
        reason = (f"「{task}」的片段主要来自 {top}，这些地点很少出现「{LV.get(lvl, lvl)}」；"
                  f"按地点调整后 实际/期望 = {r.ratio_site:.2f}，地点基本能解释")
        sug = f"去「{LV.get(lvl, lvl)}」比例最高的地点（{best_site}，{share_site.max():.0%}）补采「{task}」类任务"
    else:
        cat = "真缺口"
        reason = f"按采集地点调整后仍只有期望的 {r.ratio_site:.0%}，各地点都缺这种组合"
        sug = f"在现有地点专门补采「{task} × {LV.get(lvl, lvl)}」"
    out.append({"condition": cond, "level": lvl, "task": task, "observed": r.observed, "expected": r.expected,
                "p": r.p, "q": q, "E_site": r.E_site, "ratio_site": r.ratio_site, "category": cat,
                "reason": reason, "suggestion": sug, "site_breakdown": r.任务的地点构成, "label_source": src})
X = pd.DataFrame(out)
X.to_csv(f"{OUT}/gap_explain.csv", index=False)
print("gap_explain.csv:\n" + X[["condition", "level", "task", "category"]].to_string(index=False))

# ---------- accuracy ----------
A = pd.read_csv(f"{RE}/results/clip/eval_clip.csv")
MAP = {"32B final": "vlm_32b", "4B final": "vlm_4b", "4B LoRA final": "lora_4b", "CLIP raw": "clip_raw",
       "CLIP centered": "clip_centered", "多数类": "majority"}


def ci(s):
    try:
        v = ast.literal_eval(str(s).replace("np.float64", ""))
        return float(v[0]), float(v[1])
    except Exception:  # noqa: BLE001
        return np.nan, np.nan


acc = []
for r in A.itertuples(index=False):
    lo, hi = ci(r.kappa_CI)
    acc.append({"field": r.field, "method": MAP.get(r.system, r.system), "n": r.n, "acc": r.acc, "kappa": r.kappa,
                "kappa_lo": lo, "kappa_hi": hi, "bal_acc": r.bal_acc, "note": ""})
for f, rho_v, rho_c in (("elevation", 0.066, 0.047), ("reach", 0.065, 0.043)):
    acc += [{"field": f, "method": "objective", "note": "元数据（相机外参 / 机器人状态），精确"},
            {"field": f, "method": "vlm_32b", "note": f"与元数据的相关只有 {rho_v}，不可用"},
            {"field": f, "method": "clip_centered", "note": f"与元数据的相关只有 {rho_c}，不可用"}]
pd.DataFrame(acc).to_csv(f"{OUT}/accuracy.csv", index=False)

# ---------- cost ----------
pd.DataFrame([
    {"method": "vlm_32b", "gpus": 2, "sec_per_clip": 0.766 + 0.13, "gpu_h_per_video_h": 0.107,
     "note": "主字段 4 帧 + 光照 1 帧；Qwen3-VL-32B FP8，2 张 A100"},
    {"method": "lora_4b", "gpus": 1, "sec_per_clip": 0.231 + 0.035, "gpu_h_per_video_h": 0.016,
     "note": "同上，4B LoRA，1 张 A100；约便宜 6.7 倍"},
    {"method": "clip_centered", "gpus": 1, "sec_per_clip": 0.16, "gpu_h_per_video_h": 0.0098,
     "note": "粗估（整个任务 8.9 分钟 / 3250 个片段，含模型加载）"},
]).to_csv(f"{OUT}/cost.csv", index=False)

# ---------- human300 ----------
H = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RE}/results/human300/h300_p*.csv"))],
              ignore_index=True).drop_duplicates("episode_index", keep="last")
H[["episode_index", "lighting", "table_appearance", "distractors"]].to_parquet(f"{OUT}/human300.parquet", index=False)

# ---------- 数据集名称 (网站上显示) ----------
REG = {"original": ("DROID · 6 个地点（A 批）", "403 Fairmont、Autolab、BAIR、Gates、KAIST、TRI；3000 个有任务的片段"),
       "new": ("DROID · 另 6 个地点（B 批）",
               "394 Franklin、416 W Dana St、640 Palo Alto Ave、780 Shary Ave、Penn Levine 457、RAIL；3000 个片段（来自 Cosmos3-DROID）")}
import json  # noqa: E402
json.dump([{"id": b, "name": REG.get(b, (b, ""))[0], "desc": REG.get(b, (b, ""))[1]} for b in clips["batch"].unique()],
          open(f"{OUT}/datasets.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------- optional ----------
p = f"{RE}/results/cosmos/1_agreement.csv"
if os.path.exists(p):
    pd.read_csv(p).to_csv(f"{OUT}/agreement_new.csv", index=False)
    print("agreement_new.csv: 已导出")
p = f"{RE}/data/clip_clusters.parquet"
if os.path.exists(p):
    U = pd.read_parquet(p)
    cols = [c for c in ("episode_index", "umap_x", "umap_y", "cluster_id") if c in U]
    U[cols].to_parquet(f"{OUT}/umap.parquet", index=False)
    print(f"umap.parquet: 已导出 ({cols})")

# ---------- thumbs ----------
if not args.no_thumbs:
    from PIL import Image
    n_new = 0
    for e in clips["episode_index"].astype(int):
        d = f"{OUT}/thumbs/{e:06d}"
        if os.path.exists(f"{d}/3.webp") and not args.rethumb:
            continue
        os.makedirs(d, exist_ok=True)
        for k in range(4):
            src = f"{RE}/data/frames/{e:06d}/{k}.jpg"
            if os.path.exists(src):
                im = Image.open(src).convert("RGB")
                im.thumbnail((args.thumb_size, args.thumb_size))
                im.save(f"{d}/{k}.webp", quality=82, method=4)  # webp: 同样清晰度, 体积约为 jpg 的一半
                if os.path.exists(f"{d}/{k}.jpg"):
                    os.remove(f"{d}/{k}.jpg")
        n_new += 1
    print(f"缩略图: 新做 {n_new} 个片段")
os.system(f"du -sh {OUT} {OUT}/thumbs 2>/dev/null")
print(f"完成: {OUT}")
