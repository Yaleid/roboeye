"""补标光照: 用 CLIP 和 VLM 的分歧来挑 100 个片段, 只标光照 (盲标, 页面不显示任何模型结果)。
目的: 光照是最弱的一环 (human300 里只有 25 个太暗)。这次回答两个问题:
  (1) CLIP 额外判为暗、但 VLM 没判暗的片段, 到底是不是真的暗? (决定 "VLM 或 CLIP" 的混合方案值不值得用)
  (2) 两边都没判暗的片段里, 还藏着多少暗片段? (估计两种方法都漏掉的)
抽样 (分层, 不含 human300 的 300 个; 每层的总数记下来, 之后按层加权估计整体):
  CLIP 判暗 = CLIP (太暗分 - 正常分) 在 3250 个里排前 10%;  VLM 判暗 = 32B 或 LoRA 判 too_dark
  只有 CLIP 判暗 25 个 | 只有 VLM 判暗 25 个 | 两边都判暗 15 个 | 两边都没判暗 35 个 ("都没判暗" 的层最大, 多抽一些, 否则估计整体召回率时误差太大) (某层不够就全取, 差额补到 "都没判暗")
页面模板沿用 make_human300_page.py (同样的判断标准, 同样的操作), 标完导出 dark100.csv, 上传到 $RE/results/dark100/。
输出: data/dark100.html, data/dark100_ids.parquet (含分层和每层总数, 页面上不显示)
用法: python scripts/make_dark_page.py"""
import base64  # noqa: F401  (img_url 用)
import io  # noqa: F401
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from PIL import Image  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cond_sources import load_sources  # noqa: E402

RE = os.environ["RE"]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_human300_page.py"), encoding="utf-8").read()
m = re.search(r'TEMPLATE = """(.*?)"""', src, re.S)
assert m, "make_human300_page.py 里找不到 TEMPLATE"
TEMPLATE = m.group(1).replace("\\\\", "\\")
for a, b in [("re_h300_p", "re_dark100_p"), ("'h300_p' + D.page + '.csv'", "'dark100.csv'"),
             ("RoboEye human300 · 第 __PAGE__ / 3 页", "RoboEye 光照补标 (100 个)"),
             ("RoboEye human300 第 __PAGE__ 页", "RoboEye 光照补标")]:
    assert a in TEMPLATE, a
    TEMPLATE = TEMPLATE.replace(a, b)
img_url = None
exec(compile(src[src.index("def img_url"):src.index("TEMPLATE = ")], "img_url", "exec"))  # 同一个缩图函数
FIELDS = [("lighting", "光照", ["too_dark", "normal", "unclear"],
           "<b>too_dark 太暗</b>：工作区（台面和台面上的物体）有大块暗区，物体的边缘或颜色看不清。"
           "<b>normal 正常</b>：物体都看得清，包括普通阴影；深色台面或深色背景、但物体看得清，也算正常。只看台面和物体，不看墙和远处背景。")]

man = pd.read_parquet(f"{RE}/data/manifest.parquet")
ids = man["episode_index"].astype(int)
T = load_sources(RE, ids=ids.tolist())
S = pd.read_parquet(f"{RE}/data/clip_text_scores.parquet").set_index("episode_index")
score = (S["lighting__too_dark"] - S["lighting__normal"]).reindex(T.index)
clip_dark = score >= score.quantile(0.90)
vlm_dark = (T["vlm_32b__lighting"] == "too_dark") | (T["lora_4b__lighting"] == "too_dark")
h300 = set(pd.read_parquet(f"{RE}/data/human300_ids.parquet")["episode_index"].astype(int))
pool = pd.DataFrame({"cf": clip_dark, "vf": vlm_dark})
pool["stratum"] = np.select([pool.cf & ~pool.vf, ~pool.cf & pool.vf, pool.cf & pool.vf],
                            ["clip_only", "vlm_only", "both"], "neither")
pool = pool[~pool.index.isin(h300)]
N = pool["stratum"].value_counts()
print("各层总数 (不含 human300):", N.to_dict())
WANT = {"clip_only": 25, "vlm_only": 25, "both": 15, "neither": 35}
take = {s: min(n, int(N.get(s, 0))) for s, n in WANT.items()}
take["neither"] += 100 - sum(take.values())
rng = np.random.default_rng(1207)
sel = pd.concat([pool[pool.stratum == s].sample(n, random_state=rng.integers(1e9)) for s, n in take.items() if n > 0])
sel = sel.assign(N_stratum=sel["stratum"].map(N)).reset_index()[["episode_index", "stratum", "N_stratum"]]
sel = sel.sample(frac=1, random_state=7).reset_index(drop=True)
sel.to_parquet(f"{RE}/data/dark100_ids.parquet", index=False)
print("抽样:", sel["stratum"].value_counts().to_dict())
clips = [{"i": i + 1, "ep": int(e), "imgs": [img_url(int(e), k) for k in range(4)]} for i, e in enumerate(sel["episode_index"])]
html = TEMPLATE.replace("__PAGE__", "1").replace("__PAYLOAD__", json.dumps({"page": 1, "clips": clips, "fields": FIELDS}))
open(f"{RE}/data/dark100.html", "w", encoding="utf-8").write(html)
print(f"页面: data/dark100.html ({os.path.getsize(f'{RE}/data/dark100.html') / 1e6:.1f} MB)")
