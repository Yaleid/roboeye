"""prompt 实验的开发集 + 参考图 (只用 CPU, 只跑一次, 结果固定)。
1. 开发集 data/dev_ids.parquet (约 400 个): 只用来改 prompt; 最终结果在其余片段和 human300 上报告。
   - 排除 pilot (58) 和 human300 (300)。
   - 分层: 俯视角最高/最低 10%、抓取距离最远/最近 10%、中间区域最暗 5% 各取一批, 其余随机补足。
     尾部阈值按全部 3250 个片段的分位数算 (和 eval_grid.py 一致)。
   - 同一场景 (采集地点 + 相机位置取整到 2cm) 在每一层里最多取 1 个, 避免反复看同一个场景。
2. 参考图 data/refs/ (prompt 变体 E2 / R2 用): 只从 pilot 片段里挑, 开发集和测试集都不含这些片段。
   - 视角: pilot 里俯视角最高 / 居中 / 最低的片段的第 1 帧。
   - 远近: pilot 里抓取距离最近 / 居中 / 最远的片段, 取最接近抓取时刻的那一帧。
3. 核对拼图 data/check_refs.jpg: 参考图是否真的代表对应的档位, 用之前先人工看一眼。"""
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

RE = os.environ["RE"]
SEED = 11
rng = np.random.default_rng(SEED)
obj = pd.read_parquet(f"{RE}/data/objective_v2.parquet")
pilot = set(pd.read_parquet(f"{RE}/data/pilot_ids.parquet")["episode_index"].astype(int))
h300 = set(pd.read_parquet(f"{RE}/data/human300_ids.parquet")["episode_index"].astype(int))
obj["scene"] = obj["subset"].astype(str) + "|" + (obj[["cam_x", "cam_y", "cam_z"]] / 0.02).round().astype("Int64") \
    .astype(str).agg(",".join, axis=1)
print("场景数 (地点+相机位置):", obj["scene"].nunique(), "/ 片段", len(obj))

q = {"pitch_hi": obj["pitch_xyz"].quantile(0.90), "pitch_lo": obj["pitch_xyz"].quantile(0.10),
     "reach_hi": obj["reach_dist"].quantile(0.90), "reach_lo": obj["reach_dist"].quantile(0.10),
     "dark": obj["c_p10"].quantile(0.05)}
print("尾部阈值:", {k: round(float(v), 3) for k, v in q.items()})

pool = obj[~obj["episode_index"].isin(pilot | h300)].copy()
STRATA = [("pitch_hi", pool["pitch_xyz"] >= q["pitch_hi"], 50),
          ("pitch_lo", pool["pitch_xyz"] <= q["pitch_lo"], 50),
          ("reach_hi", pool["reach_dist"] >= q["reach_hi"], 50),
          ("reach_lo", pool["reach_dist"] <= q["reach_lo"], 50),
          ("dark", pool["c_p10"] <= q["dark"], 40)]
N_TOTAL = 400
chosen = {}
for name, mask, n in STRATA:
    cand = pool[mask & ~pool["episode_index"].isin(chosen)].sample(frac=1, random_state=SEED)
    one = cand.drop_duplicates("scene").head(n)  # 每个场景最多 1 个
    if len(one) < n:  # 场景不够时, 允许同一场景第 2 个
        rest = cand[~cand["episode_index"].isin(one["episode_index"])].head(n - len(one))
        one = pd.concat([one, rest])
    for e in one["episode_index"]:
        chosen[int(e)] = name
    print(f"  {name}: 候选 {int(mask.sum())}, 取 {len(one)} (不同场景 {one['scene'].nunique()})")
rest = pool[~pool["episode_index"].isin(chosen)].sample(frac=1, random_state=SEED).drop_duplicates("scene")
for e in rest["episode_index"].head(N_TOTAL - len(chosen)):
    chosen[int(e)] = "random"
dev = pool[pool["episode_index"].isin(chosen)][["episode_index", "subset", "scene"]].copy()
dev["stratum"] = dev["episode_index"].map(chosen)
dev = dev.sample(frac=1, random_state=SEED).reset_index(drop=True)
dev.to_parquet(f"{RE}/data/dev_ids.parquet", index=False)
print(f"开发集: {len(dev)} 个 -> data/dev_ids.parquet")
print(dev.groupby(["stratum", "subset"]).size().unstack(fill_value=0).to_string())

# ---- 参考图 (只用 pilot) ----
os.makedirs(f"{RE}/data/refs", exist_ok=True)
pv = obj[obj["episode_index"].isin(pilot)]
SLOT_FRAC = {0: .05, 4: .20, 1: .35, 5: .50, 2: .65, 6: .80, 3: .95}


def pick3(df, col):
    s = df.dropna(subset=[col]).sort_values(col)
    return {"low": s.iloc[0], "mid": s.iloc[len(s) // 2], "high": s.iloc[-1]}


refs = []
for lvl, r in pick3(pv, "pitch_xyz").items():
    e = int(r["episode_index"])
    Image.open(f"{RE}/data/frames/{e:06d}/0.jpg").save(f"{RE}/data/refs/elev_{lvl}.jpg", quality=90)
    refs.append((f"elev_{lvl}", e, f"pitch={r['pitch_xyz']:.1f}"))
for lvl, r in pick3(pv[pv["has_grasp"] == True], "reach_dist").items():  # noqa: E712
    e = int(r["episode_index"])
    slot = min(SLOT_FRAC, key=lambda k: abs(SLOT_FRAC[k] - r["grasp_t"]))
    Image.open(f"{RE}/data/frames/{e:06d}/{slot}.jpg").save(f"{RE}/data/refs/reach_{lvl}.jpg", quality=90)
    refs.append((f"reach_{lvl}", e, f"reach={r['reach_dist']:.2f}m slot{slot}"))
pd.DataFrame(refs, columns=["ref", "episode_index", "note"]).to_csv(f"{RE}/data/refs/refs.csv", index=False)

tw, th = 400, 225
sheet = Image.new("RGB", (3 * tw, 2 * (th + 18)), "white")
d = ImageDraw.Draw(sheet)
for i, (name, e, note) in enumerate(refs):
    x, y = (i % 3) * tw, (i // 3) * (th + 18)
    sheet.paste(Image.open(f"{RE}/data/refs/{name}.jpg").resize((tw, th)), (x, y + 18))
    d.text((x + 3, y + 3), f"{name} | ep{e} {note}", fill="black")
sheet.save(f"{RE}/data/check_refs.jpg", quality=85)
print("参考图:", refs)
print("核对拼图: data/check_refs.jpg")
