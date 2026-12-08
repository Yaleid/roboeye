"""新地点 (Cosmos 清单) 的元数据: 相机视角 (俯仰角) 和目标远近, 口径和原数据 (objective_metrics.py + objective_v2.py) 完全一样。
来源: 官方 lerobot/droid_1.0.1 的表格数据。它的 episode 编号和我们的不同, 用 "长度 + 指令文字" 对应回我们的编号。
  - 外参: camera_extrinsics.exterior_1_left 的第 1 帧 -> cam_x..cam_r3, pitch_xyz (外旋 xyz, 光轴 +z)
  - 远近: 夹爪第一次闭合 (gripper_position > 0.5) 那一帧, 末端到底座的水平距离 reach_dist (米)
只按需读取用到的几列 (不下载整个数据集)。
**先用 40 个桥接片段核对**: 和原来 objective_v2.parquet 里同一片段的值比, 应当几乎完全一样; 不一样就说明编号对不上, 结果不能用。
输出: data/objective_cosmos.parquet (cond_sources.py 用 suffix=_cosmos 读取)
用法: python scripts/objective_cosmos.py   (在 CPU 节点上跑, 需要联网)"""
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from scipy.spatial.transform import Rotation as R

RE = os.environ["RE"]
REPO = "lerobot/droid_1.0.1"
COL, GP, CP = "camera_extrinsics.exterior_1_left", "observation.state.gripper_position", "observation.state.cartesian_position"
fs = HfFileSystem()
api = HfApi()
man = pd.read_parquet(f"{RE}/data/manifest_cosmos.parquet")
targets = set(man["episode_index"].astype(int))
bridge = set(man.loc[man["source"] == "bridge", "episode_index"].astype(int))
print(f"目标片段 {len(targets)} 个 (其中桥接 {len(bridge)} 个)")

files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset")
               if f.startswith("meta/episodes/") and f.endswith(".parquet"))
# 注意: droid_1.0.1 的 episode 编号和我们的 DROID 总表 (来自 droid_360p) 不一样 (第一次运行时长度只对上 0.2%),
# 所以和 Cosmos 一样, 用 "长度 + 指令文字" 对应: droid_1.0.1 的编号 -> 我们的编号。
import re  # noqa: E402

norm = lambda x: re.sub(r"[^a-z0-9 ]", "", str(x).lower()).strip()  # noqa: E731
schema0 = pq.read_schema(fs.open(f"datasets/{REPO}/{files[0]}", "rb"))
need = ["episode_index", "length", "data/chunk_index", "data/file_index", "tasks"]
assert all(c in schema0.names for c in need), f"episodes 元数据的列: {[c for c in schema0.names if not c.startswith('stats/')]}"
ep = pd.concat([pq.read_table(fs.open(f"datasets/{REPO}/{f}", "rb"), columns=need).to_pandas() for f in files],
               ignore_index=True).rename(columns={"episode_index": "lr_index"})
ep["task0"] = ep["tasks"].map(lambda t: norm(list(t)[0] if not isinstance(t, str) and len(t) else t))
print("droid_1.0.1 episodes:", len(ep), "| 例子:", ep[["lr_index", "length", "task0"]].head(2).to_dict("records"))
dr = pd.read_parquet(f"{RE}/data/droid360_episodes.parquet", columns=["episode_index", "length", "language_instruction"])
dr["task0"] = dr["language_instruction"].map(norm)
dr = dr[dr["episode_index"].isin(targets) & (dr["task0"] != "")]
key = ["length", "task0"]
epu = ep[ep["task0"] != ""].drop_duplicates(key, keep=False)
m = dr.merge(epu[key + ["lr_index", "data/chunk_index", "data/file_index"]], on=key, how="inner")
m = m.drop_duplicates("episode_index", keep=False)
print(f"按 长度 + 指令 对应上: {len(m)} / {len(targets)} 个目标片段 (桥接 {int(m.episode_index.isin(bridge).sum())} / {len(bridge)})")
ep = m

lr2ours = dict(zip(ep["lr_index"].astype(int), ep["episode_index"].astype(int)))
groups = ep.groupby(["data/chunk_index", "data/file_index"])["lr_index"].apply(list)
print(f"需要读取的数据文件: {len(groups)} 个")
schema = pq.read_schema(fs.open(f"datasets/{REPO}/data/chunk-{groups.index[0][0]:03d}/file-{groups.index[0][1]:03d}.parquet", "rb"))
miss = [c for c in (COL, GP, CP) if c not in schema.names]
assert not miss, f"数据里没有这些列: {miss}; 现有列: {schema.names}"
cams, robots = [], []
for i, ((c, f), eps) in enumerate(groups.items()):
    path = f"datasets/{REPO}/data/chunk-{c:03d}/file-{f:03d}.parquet"
    t = pq.read_table(fs.open(path, "rb", block_size=8 * 2**20), columns=["episode_index", "frame_index", COL, GP, CP],
                      filters=[("episode_index", "in", [int(e) for e in eps])]).to_pandas()
    for e_lr, g in t.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        e = lr2ours[int(e_lr)]  # 换回我们的编号
        v = np.asarray(g[COL].iloc[0], dtype=float)
        cams.append({"episode_index": int(e), "cam_x": v[0], "cam_y": v[1], "cam_z": v[2], "cam_r1": v[3], "cam_r2": v[4], "cam_r3": v[5]})
        gp = g[GP].map(lambda x: float(np.asarray(x).ravel()[0])).to_numpy()
        xyz = np.stack(g[CP].map(lambda x: np.asarray(x[:3], dtype=float)).to_list())
        closed = np.flatnonzero(gp > 0.5)
        r = {"episode_index": int(e), "has_grasp": bool(len(closed))}
        if len(closed):
            r.update(reach_dist=float(np.hypot(*xyz[closed[0], :2])), z_grasp=float(xyz[closed[0], 2]))
        robots.append(r)
    if (i + 1) % 10 == 0 or i + 1 == len(groups):
        print(f"  {i + 1}/{len(groups)} 个文件, 已得 {len(cams)} 个片段")
out = pd.DataFrame(cams).merge(pd.DataFrame(robots), on="episode_index", how="outer")
axis = R.from_euler("xyz", out[["cam_r1", "cam_r2", "cam_r3"]].to_numpy()).apply([0, 0, 1])
out["pitch_xyz"] = np.degrees(np.arcsin(np.clip(-axis[:, 2], -1, 1)))

old = pd.read_parquet(f"{RE}/data/objective_v2.parquet").set_index("episode_index")
b = out[out["episode_index"].isin(bridge)].set_index("episode_index")
cmp = pd.DataFrame({"cam_x": (b["cam_x"] - old["cam_x"].reindex(b.index)).abs(),
                    "pitch": (b["pitch_xyz"] - old["pitch_xyz"].reindex(b.index)).abs(),
                    "reach": (b["reach_dist"] - old["reach_dist"].reindex(b.index)).abs()})
print("\n桥接核对 (和原数据同一片段的差值绝对值; 应当都接近 0):")
print(cmp.describe().round(4).to_string())
ok = (cmp["pitch"].median() < 0.5) and (cmp["cam_x"].median() < 0.01)
print("核对结果:", "通过, 编号对得上" if ok else "!! 没通过, 编号可能对不上, 先别用这些结果, 把输出发给 Claude")
new = out[~out["episode_index"].isin(bridge)]
new.to_parquet(f"{RE}/data/objective_cosmos{'' if ok else '_UNVERIFIED'}.parquet", index=False)
print(f"\n新地点片段 {len(new)} 个 | 俯仰角 p10/p50/p90 = {np.percentile(new.pitch_xyz.dropna(), [10, 50, 90]).round(1)}"
      f" | 有抓取的 {int(new.has_grasp.sum())} 个")
print("原数据俯仰角 p10/p50/p90 =", np.percentile(old["pitch_xyz"].dropna(), [10, 50, 90]).round(1))
