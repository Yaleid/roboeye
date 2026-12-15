"""客观指标 v2 (只用 CPU)。在 v1 (objective_metrics.parquet) 的基础上补三件事:
1. 光照: 加 "工作区" (画面中间一半) 的指标和过曝比例, 4 帧都算:
   c_lum (中间区域平均亮度), c_p10 (中间区域亮度的第 10 百分位, 反映暗区),
   c_dark (中间区域 <50 的比例), sat (全画面 >245 的比例), c_sat (中间区域 >245 的比例)。
2. 视角: 同一组外参在 4 种欧拉角约定下算俯视角, 看哪种和人工标注、画面一致:
   pitch_xyz (外旋 xyz, v1 用的), pitch_XYZ (内旋), pitch_zyx, pitch_ZYX。光轴都按相机 +z。
3. 远近 / 放置: 用机器人自身状态 (末端位姿 + 夹爪) 给 target_reach / target_placement 找客观参照:
   夹爪第一次闭合 (gripper_position > 0.5) 的那一帧 = 抓取;
   reach_dist = 抓取时末端到底座的水平距离 (米); z_grasp = 抓取时末端高度;
   之后夹爪第一次张开 (< 0.3) = 松开; dz_place = 松开时高度 - 抓取时高度。
输出: data/objective_v2.parquet, 以及 data/check_pitch.jpg, data/check_light.jpg, data/check_reach.jpg
      (抽极端样本拼图, 用来人工核对指标是否靠谱)。"""
import glob
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R

RE = os.environ["RE"]
REPO = "XinxuanLuM/droid_360p"
man = pd.read_parquet(f"{RE}/data/manifest.parquet")
eps = sorted(set(man["episode_index"].astype(int)))
v1 = pd.read_parquet(f"{RE}/data/objective_metrics.parquet")


def frame(e, k):
    return f"{RE}/data/frames/{e:06d}/{k}.jpg"


# ---- 1. 光照 ----
rows = []
for e in eps:
    c_lum, c_p10, c_dark, sat, c_sat = [], [], [], [], []
    for k in range(4):
        a = np.asarray(Image.open(frame(e, k)).convert("L"), dtype=np.float32)
        h, w = a.shape
        c = a[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        c_lum.append(c.mean())
        c_p10.append(np.percentile(c, 10))
        c_dark.append((c < 50).mean())
        sat.append((a > 245).mean())
        c_sat.append((c > 245).mean())
    rows.append({"episode_index": e, "c_lum": float(np.mean(c_lum)), "c_p10": float(np.mean(c_p10)),
                 "c_dark": float(np.mean(c_dark)), "sat": float(np.mean(sat)), "c_sat": float(np.mean(c_sat))})
light = pd.DataFrame(rows)
print("光照完成:", len(light))

# ---- 2. 俯视角: 4 种约定 ----
ext = v1[["episode_index", "cam_r1", "cam_r2", "cam_r3"]].dropna()
ang = ext[["cam_r1", "cam_r2", "cam_r3"]].to_numpy()
pitch = pd.DataFrame({"episode_index": ext["episode_index"].astype(int)})
for conv in ["xyz", "XYZ", "zyx", "ZYX"]:
    axis = R.from_euler(conv, ang).apply([0, 0, 1])
    pitch[f"pitch_{conv}"] = np.degrees(np.arcsin(np.clip(-axis[:, 2], -1, 1)))
print("俯视角完成:", len(pitch))

# ---- 3. 机器人状态: 抓取时的位置 ----
GP, CP = "observation.state.gripper_position", "observation.state.cartesian_position"
p = snapshot_download(REPO, repo_type="dataset", allow_patterns=["data/**"])
pa_eps = pa.array(eps, type=pa.int64())
parts = []
for f in sorted(glob.glob(p + "/data/**/*.parquet", recursive=True)):
    t = pq.read_table(f, columns=["episode_index", "frame_index", GP, CP])
    t = t.filter(pc.is_in(t["episode_index"], value_set=pa_eps))
    if t.num_rows:
        parts.append(t.to_pandas())
st = pd.concat(parts, ignore_index=True).sort_values(["episode_index", "frame_index"])
rrows = []
for e, g in st.groupby("episode_index"):
    gp = g[GP].to_numpy(dtype=float)
    xyz = np.stack(g[CP].map(lambda x: np.asarray(x[:3], dtype=float)).to_list())
    r = {"episode_index": int(e), "n_frames": len(g), "gp_max": float(gp.max())}
    closed = np.flatnonzero(gp > 0.5)
    if len(closed):
        i = closed[0]
        r.update(has_grasp=True, grasp_t=i / len(g), reach_dist=float(np.hypot(*xyz[i, :2])),
                 z_grasp=float(xyz[i, 2]))
        opened = np.flatnonzero(gp[i:] < 0.3)
        if len(opened):
            j = i + opened[0]
            r.update(has_release=True, dz_place=float(xyz[j, 2] - xyz[i, 2]))
        else:
            r.update(has_release=False)
    else:
        r.update(has_grasp=False, has_release=False)
    rrows.append(r)
robot = pd.DataFrame(rrows)
print("机器人状态完成:", len(robot), "其中有抓取:", int(robot["has_grasp"].sum()))

out = v1.merge(light, on="episode_index", how="left").merge(pitch, on="episode_index", how="left") \
    .merge(robot, on="episode_index", how="left")
out.to_parquet(f"{RE}/data/objective_v2.parquet", index=False)
print("写入:", f"{RE}/data/objective_v2.parquet", out.shape)

# ---- 4. 统计 ----
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
q = [.01, .05, .1, .25, .5, .75, .9, .95, .99]
cols = ["c_lum", "c_p10", "c_dark", "sat", "c_sat", "pitch_xyz", "pitch_XYZ", "pitch_zyx", "pitch_ZYX",
        "reach_dist", "z_grasp", "dz_place", "grasp_t"]
print("\n== 全体分位数 ==")
print(out[cols].quantile(q).round(3).T.to_string())
print("\n== 俯视角为负 (相机朝上, 物理上不太可能) 的比例 ==")
for conv in ["xyz", "XYZ", "zyx", "ZYX"]:
    print(f"  pitch_{conv}: {(out[f'pitch_{conv}'] < 0).mean():.3f}")
print("\n== 各采集地点中位数 ==")
print(out.groupby("subset")[["c_lum", "c_p10", "c_sat", "pitch_xyz", "reach_dist", "dz_place"]].median()
      .round(3).to_string())
print("\n== 有抓取 / 有松开 的比例 (按是否失败样本) ==")
print(out.groupby("no_task")[["has_grasp", "has_release"]].mean().round(3).to_string())

for f in glob.glob(f"{RE}/results/pilot/human/*.csv"):
    h = pd.read_csv(f).merge(out, on="episode_index")
    print(f"\n== 对照 {os.path.basename(f)} (v0 字段, 只作参考) ==")
    print(h.groupby("lighting")[["c_lum", "c_p10", "c_dark", "c_sat"]].median().round(3).to_string())
    print(h.groupby("camera_height")[["pitch_xyz", "pitch_XYZ", "pitch_zyx", "pitch_ZYX"]].median()
          .round(1).to_string())


# ---- 5. 核对用拼图 ----
def sheet(groups, path, ks=(0,), tw=320):
    th = tw * 360 // 640
    ncol = max(len(v) for _, v in groups) * len(ks)
    img = Image.new("RGB", (ncol * tw, len(groups) * (th + 18)), "white")
    d = ImageDraw.Draw(img)
    for gi, (title, items) in enumerate(groups):
        y = gi * (th + 18)
        for ii, (e, label) in enumerate(items):
            for kk, k in enumerate(ks):
                x = (ii * len(ks) + kk) * tw
                img.paste(Image.open(frame(e, k)).resize((tw, th)), (x, y + 18))
                if kk == 0:
                    d.text((x + 3, y + 3), f"{title} | ep{e} {label}", fill="black")
    img.save(path, quality=85)
    print("拼图:", path)


def pick(df, col, n, asc):
    s = df.dropna(subset=[col]).sort_values(col, ascending=asc).head(n)
    return [(int(r.episode_index), f"{col}={getattr(r, col):.2f}") for r in s.itertuples()]


def mid(df, col, n):
    s = df.dropna(subset=[col]).sort_values(col)
    m = len(s) // 2
    s = s.iloc[m - n // 2: m - n // 2 + n]
    return [(int(r.episode_index), f"{col}={getattr(r, col):.2f}") for r in s.itertuples()]


sheet([("pitch LOWEST", pick(out, "pitch_xyz", 6, True)),
       ("pitch MEDIAN", mid(out, "pitch_xyz", 6)),
       ("pitch HIGHEST", pick(out, "pitch_xyz", 6, False))], f"{RE}/data/check_pitch.jpg")
sheet([("center DARKEST", pick(out, "c_p10", 6, True)),
       ("center MEDIAN", mid(out, "c_lum", 6)),
       ("most SATURATED", pick(out, "c_sat", 6, False))], f"{RE}/data/check_light.jpg")
g = out[out["has_grasp"] == True]  # noqa: E712
sheet([("reach NEAREST", pick(g, "reach_dist", 3, True)),
       ("reach MEDIAN", mid(g, "reach_dist", 3)),
       ("reach FARTHEST", pick(g, "reach_dist", 3, False)),
       ("place HIGHEST dz", pick(g, "dz_place", 3, False))], f"{RE}/data/check_reach.jpg", ks=(0, 3))
