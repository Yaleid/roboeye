"""客观指标 (只用 CPU): 给光照和视角提供不依赖人工的参照。
1. 画面亮度: 每个片段 4 帧的平均亮度 (0-255)、暗像素比例 (亮度<50)。
2. 相机外参: DROID 自带的 exterior_1_left 相机位姿 (相对机器人底座, 第一帧):
   x, y, z (米) 和欧拉角; 并按 "xyz 外旋欧拉角 + 相机光轴为 +z" 的假设估算俯视角。
   (欧拉角约定未经核实: 俯视角要先抽几张图人工对照, 确认合理再用。z 高度不依赖这个假设。)
输出: data/objective_metrics.parquet"""
import glob
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image

RE = os.environ["RE"]
REPO = "XinxuanLuM/droid_360p"
COL = "camera_extrinsics.exterior_1_left"
man = pd.read_parquet(f"{RE}/data/manifest.parquet")
eps = set(man["episode_index"].astype(int))

# ---- 1. 亮度 ----
rows = []
for e in sorted(eps):
    lum, dark = [], []
    for k in range(4):
        a = np.asarray(Image.open(f"{RE}/data/frames/{e:06d}/{k}.jpg").convert("L"), dtype=np.float32)
        lum.append(a.mean())
        dark.append((a < 50).mean())
    h, w = a.shape
    c = np.asarray(Image.open(f"{RE}/data/frames/{e:06d}/0.jpg").convert("L"),
                   dtype=np.float32)[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    rows.append({"episode_index": e, "lum_mean": float(np.mean(lum)), "lum_f0": lum[0],
                 "lum_center_f0": float(c.mean()), "dark_frac": float(np.mean(dark))})
lum = pd.DataFrame(rows)
print("亮度完成:", len(lum))

# ---- 2. 外参 (第一帧) ----
p = snapshot_download(REPO, repo_type="dataset", allow_patterns=["data/**"])
parts = []
for f in sorted(glob.glob(p + "/data/**/*.parquet", recursive=True)):
    t = pq.read_table(f, columns=["episode_index", "frame_index", COL]).to_pandas()
    t = t[(t["frame_index"] == 0) & t["episode_index"].isin(eps)]
    if len(t):
        parts.append(t)
ex = pd.concat(parts, ignore_index=True)
v = np.stack(ex[COL].map(lambda x: np.asarray(x, dtype=float)).to_list())
ex = pd.DataFrame({"episode_index": ex["episode_index"].astype(int), "cam_x": v[:, 0], "cam_y": v[:, 1],
                   "cam_z": v[:, 2], "cam_r1": v[:, 3], "cam_r2": v[:, 4], "cam_r3": v[:, 5]})
try:
    from scipy.spatial.transform import Rotation as R
    axis = R.from_euler("xyz", v[:, 3:6]).apply([0, 0, 1])
    ex["cam_pitch_down_deg"] = np.degrees(np.arcsin(np.clip(-axis[:, 2], -1, 1)))
    ex["cam_dist_xy"] = np.hypot(v[:, 0], v[:, 1])
except Exception as err:  # noqa: BLE001
    print("俯视角未计算:", err)
print("外参完成:", len(ex))

out = man[["episode_index", "subset", "no_task"]].astype({"episode_index": int}) \
    .merge(lum, on="episode_index", how="left").merge(ex, on="episode_index", how="left")
out.to_parquet(f"{RE}/data/objective_metrics.parquet", index=False)
print("写入:", f"{RE}/data/objective_metrics.parquet", out.shape)
pd.set_option("display.width", 200)
print(out.groupby("subset")[["lum_mean", "dark_frac", "cam_z"] +
      (["cam_pitch_down_deg"] if "cam_pitch_down_deg" in out else [])].describe().round(2).T.to_string())

# ---- 3. 与 pilot 人工标注对照 ----
hp = f"{RE}/results/pilot/human"
for f in glob.glob(f"{hp}/*.csv"):
    h = pd.read_csv(f).merge(out, on="episode_index")
    print(f"\n== 对照 {os.path.basename(f)} ==")
    print(h.groupby("lighting")[["lum_mean", "lum_center_f0", "dark_frac"]].agg(["mean", "count"]).round(2).to_string())
    cols = ["cam_z"] + (["cam_pitch_down_deg"] if "cam_pitch_down_deg" in h else [])
    print(h.groupby("camera_height")[cols].agg(["mean", "count"]).round(2).to_string())
