"""CLIP 聚类 baseline (Lingwei 06 的 clip_clusters.py): 先按事先定好的规则选簇数, 再调用他的脚本, 最后看簇和条件对不对得上。
1. 选簇数: k 在 {5, 10, 15, 20} 里, 选 episode 嵌入上轮廓系数 (余弦距离) 最高的。只看聚类本身, 与缺口和标签无关。
2. 用选出的 k 调用 scripts/lingwei/clip_clusters.py (代码不改; 需要 umap-learn 和 scikit-learn)。
3. 簇和各种属性的对应程度 (调整互信息 AMI, 0 = 无关, 1 = 完全对应):
   采集地点、任务大类、32B 的光照 / 桌面 / 干扰物 (3250 个), 以及人工标注 (human300)。
   预期: 簇主要对应 "地点 / 场景", 而不是我们关心的条件 -> 说明聚类本身找不到条件层面的缺口。
输出: data/clip_clusters.parquet (Lingwei 的格式, 含 UMAP 坐标, demo 覆盖地图用), results/clip/clusters.md
用法: python scripts/clip_cluster_select.py"""
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cond_sources import load_sources  # noqa: E402

RE = os.environ["RE"]
E = pd.read_parquet(f"{RE}/data/clip_embeddings.parquet", columns=["episode_index", "episode_embedding"])
X = np.asarray(E["episode_embedding"].to_list(), dtype=np.float32)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


say("## 1. 选簇数 (轮廓系数, 余弦)")
sil = {}
for k in (5, 10, 15, 20):
    lab = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    sil[k] = silhouette_score(X, lab, metric="cosine")
    say(f"k={k}: 轮廓系数 {sil[k]:.3f}, 最小簇 {np.bincount(lab).min()}, 最大簇 {np.bincount(lab).max()}")
K = max(sil, key=sil.get)
say(f"选 k = {K}")

say("\n## 2. 调用 Lingwei 的 clip_clusters.py")
r = subprocess.run([sys.executable, f"{RE}/scripts/lingwei/clip_clusters.py", "--n-clusters", str(K),
                    "--embeddings", "data/clip_embeddings.parquet", "--output", "data/clip_clusters.parquet"],
                   cwd=RE, capture_output=True, text=True)
say(r.stdout.strip() or r.stderr.strip()[-500:])
if r.returncode != 0:
    say("!! 他的脚本没跑通 (多半是缺 umap-learn); 下面用同样参数的 KMeans 结果继续分析, UMAP 坐标暂缺")
    C = pd.Series(KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(X), index=E["episode_index"])
else:
    C = pd.read_parquet(f"{RE}/data/clip_clusters.parquet").set_index("episode_index")["cluster_id"]

say("\n## 3. 簇和各种属性的对应程度 (AMI)")
man = pd.read_parquet(f"{RE}/data/manifest.parquet").set_index("episode_index")
T = load_sources(RE, ids=man.index.astype(int).tolist())
tasks = pd.read_parquet(f"{RE}/data/task_family.parquet").set_index("episode_index")["task_group"]
attrs = {"采集地点": man["subset"], "任务大类": tasks, "32B 光照": T["vlm_32b__lighting"],
         "32B 桌面": T["vlm_32b__table_appearance"], "32B 干扰物": T["vlm_32b__distractors"],
         "视角 (元数据)": T["objective__elevation"], "远近 (元数据)": T["objective__reach"]}
H = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RE}/results/human300/h300_p*.csv"))],
              ignore_index=True).drop_duplicates("episode_index", keep="last").set_index("episode_index")
for f, name in [("lighting", "人工 光照"), ("table_appearance", "人工 桌面"), ("distractors", "人工 干扰物")]:
    attrs[name] = H[f][H[f] != "unclear"]
rows = []
for name, a in attrs.items():
    j = pd.concat([C.rename("c"), a.rename("a")], axis=1, join="inner").dropna()
    rows.append({"属性": name, "n": len(j), "AMI": round(adjusted_mutual_info_score(j["a"].astype(str), j["c"]), 3)})
R = pd.DataFrame(rows).sort_values("AMI", ascending=False)
say(R.to_string(index=False))
ct = pd.crosstab(C.rename("簇"), man["subset"].reindex(C.index))
say("\n簇 x 采集地点:\n" + ct.to_string())
os.makedirs(f"{RE}/results/clip", exist_ok=True)
open(f"{RE}/results/clip/clusters.md", "w").write("\n".join(LOG) + "\n")
print(f"\n写入: {RE}/results/clip/clusters.md")
