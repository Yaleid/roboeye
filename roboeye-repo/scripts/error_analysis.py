"""错误分析 + 案例图 (human300, 只用 CPU)。给 slides 的 "案例分析 (成功和失败)" 和 "错误分析" 用。
对光照、桌面外观、杂物三个字段:
  1. 混淆表: 人工 (行) x 32B (列) 的片段数 -> 看错误主要是哪两类之间混淆
  2. 按采集地点的错误率 -> 看错误是否集中在某个地点
  3. 拼图 (每格 = 第 2 帧 + 一行英文说明 "#编号 human=... 32B=... 地点"):
     errors_<字段>.jpg     32B 标错的片段 (最多 12 个, 按混淆类型轮流取)
     success_<字段>.jpg    少数类被 32B 标对的片段 (成功案例, 最多 8 个)
     vlm_vs_clip_<字段>.jpg  32B 对、CLIP 错的片段 (最多 8 个, 说明 CLIP 为什么不行)
  另外列出 32B 和 LoRA 都错的片段 (可能是人工标注本身有争议, 值得回看)。
输出: results/errors/ (errors.md, errors.csv, *.jpg)
用法: python scripts/error_analysis.py"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cond_sources import load_sources  # noqa: E402

RE = os.environ["RE"]
OUT = f"{RE}/results/errors"
os.makedirs(OUT, exist_ok=True)
FIELDS = ["lighting", "table_appearance", "distractors"]
SHORT = {"too_dark": "dark", "normal": "normal", "plain_light": "plain-light", "plain_dark": "plain-dark",
         "textured_or_patterned": "textured", "few": "few", "some": "some", "many": "many"}
RARE = {"lighting": ["too_dark"], "table_appearance": ["plain_dark", "textured_or_patterned"],
        "distractors": ["few", "many"]}
pd.set_option("display.width", 200)

H = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RE}/results/human300/h300_p*.csv"))],
              ignore_index=True).drop_duplicates("episode_index", keep="last").set_index("episode_index")
man = pd.read_parquet(f"{RE}/data/manifest.parquet").set_index("episode_index")
T = load_sources(RE, ids=H.index.astype(int).tolist())
LOG = ["# 错误分析 (human300)\n"]


def say(s=""):
    print(s)
    LOG.append(s)


def sheet(eps, caps, path, cols=4, w=320, h=180):
    if not eps:
        return
    rows = (len(eps) + cols - 1) // cols
    img = Image.new("RGB", (cols * w, rows * (h + 22)), "white")
    d = ImageDraw.Draw(img)
    for i, (e, c) in enumerate(zip(eps, caps)):
        x, y = (i % cols) * w, (i // cols) * (h + 22)
        p = f"{RE}/data/frames/{int(e):06d}/1.jpg"
        if os.path.exists(p):
            img.paste(Image.open(p).convert("RGB").resize((w - 4, h)), (x + 2, y))
        d.text((x + 4, y + h + 4), c, fill="black")
    img.save(path, quality=85)


rows = []
for f in FIELDS:
    h = H[f]
    d = pd.DataFrame({"human": h, "vlm_32b": T[f"vlm_32b__{f}"], "lora_4b": T[f"lora_4b__{f}"],
                      "clip": T.get(f"clip_centered__{f}")}).dropna(subset=["human", "vlm_32b"])
    d = d[d["human"] != "unclear"]
    d["site"] = man["subset"].reindex(d.index).astype(str)
    d["err32"] = d["human"] != d["vlm_32b"]
    say(f"\n## {f}  (n={len(d)}, 32B 错 {int(d.err32.sum())} 个, 错误率 {d.err32.mean():.1%})\n")
    cm = pd.crosstab(d["human"].map(SHORT), d["vlm_32b"].map(SHORT), rownames=["人工"], colnames=["32B"])
    say("混淆表 (行 = 人工, 列 = 32B):\n```\n" + cm.to_string() + "\n```")
    pairs = d[d.err32].groupby(["human", "vlm_32b"]).size().sort_values(ascending=False)
    say("最常见的错误: " + "; ".join(f"人工 {SHORT[a]} -> 32B {SHORT[b]}: {n}" for (a, b), n in pairs.head(4).items()))
    bysite = d.groupby("site")["err32"].agg(["size", "mean"]).rename(columns={"size": "n", "mean": "错误率"}).round(2)
    say("按地点:\n```\n" + bysite.sort_values("错误率", ascending=False).to_string() + "\n```")
    both = d[d.err32 & (d["lora_4b"] != d["human"]) & (d["lora_4b"] == d["vlm_32b"])]
    say(f"32B 和 LoRA 给出同一个错误答案的: {len(both)} 个 (可能是人工标注有争议, 值得回看): "
        f"{both.index.astype(int).tolist()[:15]}")
    # 拼图: 错误 (按混淆类型轮流取)
    err = d[d.err32]
    order = []
    groups = [g.index.tolist() for _, g in err.groupby(["human", "vlm_32b"])]
    groups.sort(key=len, reverse=True)
    while len(order) < 12 and any(groups):
        for g in groups:
            if g and len(order) < 12:
                order.append(g.pop(0))
    cap = lambda e: f"#{int(e)} human={SHORT[d.at[e, 'human']]} 32B={SHORT[d.at[e, 'vlm_32b']]} {d.at[e, 'site'][:12]}"  # noqa: E731
    sheet(order, [cap(e) for e in order], f"{OUT}/errors_{f}.jpg")
    ok = d[~d.err32 & d["human"].isin(RARE[f])]
    ok = ok.groupby("human", group_keys=False).apply(lambda g: g.head(4)).index.tolist()[:8]
    sheet(ok, [cap(e) for e in ok], f"{OUT}/success_{f}.jpg")
    if d["clip"].notna().any():
        vc = d[~d.err32 & (d["clip"] != d["human"]) & d["human"].isin(RARE[f])].head(8)
        sheet(vc.index.tolist(), [f"#{int(e)} human={SHORT[r.human]} 32B ok CLIP={SHORT.get(r.clip, r.clip)}"
                                  for e, r in vc.iterrows()], f"{OUT}/vlm_vs_clip_{f}.jpg")
    for e, r in d.iterrows():
        rows.append({"field": f, "episode_index": int(e), "site": r.site, "human": r.human, "vlm_32b": r.vlm_32b,
                     "lora_4b": r.lora_4b, "clip": r.clip, "err_32b": bool(r.err32)})
pd.DataFrame(rows).to_csv(f"{OUT}/errors.csv", index=False)
open(f"{OUT}/errors.md", "w").write("\n".join(LOG) + "\n")
print(f"\n写入: {OUT}/ ->", sorted(os.listdir(OUT)))
