"""评估开发集上的 prompt 变体 (run_variants.py 的结果), 和 v1 完整 prompt 在同一批片段上的结果对比。
视角变体 -> 与俯视角 pitch_xyz 比; 远近变体 -> 与抓取距离 reach_dist 比 (只用有抓取的片段)。
指标 (事先定好的判断规则见 Project《实验安排》):
  rho: Spearman 相关 (档位记 0/1/2, 数字变体直接用数字) + bootstrap 95% 区间
  尾部: 全体 3250 的最高/最低 10% (与 make_devset.py 一致); 召回 = 尾部里被判成对应档位的比例,
        精确 = 被判成该档位的片段里真在尾部的比例。数字变体 (E1/R1) 按自身输出的上下 10% 当作"判成该档"。
  分布: 各档占比, unclear 比例。
达标: rho >= 0.3 且区间不含 0; 并且至少一端尾部召回 >= 0.3、精确 >= 0.5。
用法: python scripts/eval_variants.py [--model Qwen3-VL-8B-Instruct]"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_variants import VARIANTS  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
RE = os.environ["RE"]
rng = np.random.default_rng(0)
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen3-VL-8B-Instruct")
args = ap.parse_args()

obj = pd.read_parquet(f"{RE}/data/objective_v2.parquet")
dev = pd.read_parquet(f"{RE}/data/dev_ids.parquet")[["episode_index", "stratum"]]
TQ = {"elev": ("pitch_xyz", obj["pitch_xyz"].quantile(0.10), obj["pitch_xyz"].quantile(0.90)),
      "reach": ("reach_dist", obj["reach_dist"].quantile(0.10), obj["reach_dist"].quantile(0.90))}
D = dev.merge(obj, on="episode_index", how="left")


def spearman(a, b):
    a, b = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(a, b)[0, 1]) if len(a) >= 10 else np.nan


def boot(a, b, B=500):
    n = len(a)
    if n < 10:
        return (np.nan, np.nan)
    v = [spearman(a[i], b[i]) for i in (rng.integers(0, n, n) for _ in range(B))]
    return tuple(np.round(np.nanpercentile(v, [2.5, 97.5]), 3))


def evaluate(name, field, scores, labels, numeric):
    """scores: Series(episode_index -> 数值或 None); labels: Series(episode_index -> 档位字符串, 数字变体为 None)。"""
    col, lo_thr, hi_thr = TQ[field]
    d = D.set_index("episode_index").join(scores.rename("s"))
    if field == "reach":
        d = d[d["has_grasp"] == True]  # noqa: E712
    d = d.dropna(subset=[col])
    ok = d.dropna(subset=["s"])
    a, b = ok["s"].to_numpy(float), ok[col].to_numpy(float)
    r = {"variant": name, "field": field, "n": len(d), "scored": len(ok), "rho": round(spearman(a, b), 3),
         "rho_CI": boot(a, b)}
    hi_true, lo_true = d[col] >= hi_thr, d[col] <= lo_thr
    if numeric:
        s = d["s"]
        hi_said, lo_said = s >= s.quantile(0.90), s <= s.quantile(0.10)
    else:
        top = {"elev": "high_overhead", "reach": "far_reach"}[field]
        bot = {"elev": "low_level", "reach": "near_robot"}[field]
        lab = labels.reindex(d.index)
        hi_said, lo_said = lab == top, lab == bot
        vc = lab.value_counts(normalize=True)
        r["dist"] = ", ".join(f"{k} {x:.2f}" for k, x in vc.items())
    for tag, t, s_ in [("high", hi_true, hi_said), ("low", lo_true, lo_said)]:
        r[f"{tag}_recall"] = round(float(s_[t].mean()), 3) if t.any() else np.nan
        r[f"{tag}_prec"] = round(float(t[s_].mean()), 3) if s_.any() else np.nan
        r[f"{tag}_n_said"] = int(s_.sum())
    def tail_ok(tag):
        rec, pre = r[f"{tag}_recall"], r[f"{tag}_prec"]
        return bool(pd.notna(rec) and pd.notna(pre) and rec >= 0.3 and pre >= 0.5)
    r["pass"] = bool(pd.notna(r["rho"]) and r["rho"] >= 0.3 and r["rho_CI"][0] > 0 and (tail_ok("high") or tail_ok("low")))
    return r


def eval_light(name, labels):
    """光照: (1) 开发集上最暗 5% 尾部的召回/精确; (2) 和人工盲看验证比 (如果有)。"""
    thr = obj["c_p10"].quantile(0.05)
    d = D.set_index("episode_index").join(labels.rename("lab")).dropna(subset=["lab"])
    t, s_ = d["c_p10"] <= thr, d["lab"] == "too_dark"
    r = {"variant": name, "n": len(d), "dist": ", ".join(f"{k} {x:.2f}" for k, x in d["lab"].value_counts(normalize=True).items()),
         "dark5%_recall": round(float(s_[t].mean()), 3) if t.any() else np.nan,
         "dark5%_prec": round(float(t[s_].mean()), 3) if s_.any() else np.nan}
    if HUMAN is not None:
        h = HUMAN.join(labels.rename("lab"), how="inner")
        r["human_n"] = len(h)
        r["human_agree"] = round(float((h["lab"] == h["lighting"]).mean()), 3)
        ht, hs = h["lighting"] == "too_dark", h["lab"] == "too_dark"
        r["human_dark_recall"] = round(float(hs[ht].mean()), 3) if ht.any() else np.nan
        r["human_dark_prec"] = round(float(ht[hs].mean()), 3) if hs.any() else np.nan
    return r


hp = f"{RE}/results/verify/verify_light.csv"
HUMAN = None
if os.path.exists(hp):
    HUMAN = pd.read_csv(hp).dropna(subset=["lighting"]).set_index("episode_index")
    HUMAN = HUMAN[HUMAN["lighting"].astype(str).str.len() > 0]
    print(f"人工光照验证: {len(HUMAN)} 个, 分布 {HUMAN['lighting'].value_counts().to_dict()}, "
          f"勾选深色台面 {int(HUMAN['dark_surface'].sum())} 个")
light_rows = []

rows = []
# 基线: v1 完整 prompt 在同一批开发集片段上的结果 (视角用 1 帧和 4 帧, 远近用 4 帧)
for fr in (1, 4):
    p = f"{RE}/results/labels/v1/{args.model}__f{fr}.jsonl"
    if not os.path.exists(p):
        continue
    lab = {}
    for line in open(p):
        x = json.loads(line)
        if x["parsed"]:
            lab[x["episode_index"]] = x["parsed"]
    light_rows.append(eval_light(f"v1_full_f{fr}", pd.Series({e: q["lighting"] for e, q in lab.items()}, dtype=object)))
    el = pd.Series({e: q["camera_elevation"] for e, q in lab.items()})
    rows.append(evaluate(f"v1_full_f{fr}", "elev", el.map({"low_level": 0, "oblique": 1, "high_overhead": 2}),
                         el, False))
    if fr == 4:
        rc = pd.Series({e: q["target_reach"] for e, q in lab.items()})
        rows.append(evaluate("v1_full_f4", "reach", rc.map({"near_robot": 0, "middle": 1, "far_reach": 2}), rc, False))

vdir = f"{RE}/results/variants/{args.model}"
speed = {}
if os.path.exists(f"{vdir}/summary.jsonl"):
    for line in open(f"{vdir}/summary.jsonl"):
        s = json.loads(line)
        if not s.get("test"):
            speed[s["variant"]] = s["s_per_clip"]
for name, v in VARIANTS.items():
    p = f"{vdir}/{name}.jsonl"
    if not os.path.exists(p):
        continue
    sc, lb, n_bad = {}, {}, 0
    for line in open(p):
        x = json.loads(line)
        if not x["valid"]:
            n_bad += 1
            continue
        sc[x["episode_index"]] = v["to_score"](x["parsed"])
        fld = {"elev": "camera_elevation", "reach": "target_reach", "light": "lighting"}[v["field"]]
        lb[x["episode_index"]] = x["parsed"].get(fld)
    if v["field"] == "light":
        r = eval_light(name, pd.Series(lb, dtype=object))
        r["invalid"], r["s/clip"] = n_bad, speed.get(name)
        light_rows.append(r)
        continue
    numeric = name in ("E1", "R1")
    r = evaluate(name, v["field"], pd.Series(sc, dtype=float), pd.Series(lb, dtype=object), numeric)
    r["invalid"] = n_bad
    r["s/clip"] = speed.get(name)
    rows.append(r)

res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 70)
for fld in ("elev", "reach"):
    t = res[res["field"] == fld].drop(columns="field")
    print(f"\n== {'视角 (对比 pitch_xyz)' if fld == 'elev' else '远近 (对比 reach_dist, 只含有抓取的片段)'} ==")
    print(t.to_string(index=False))
if light_rows:
    print("\n== 光照 (开发集最暗 5% 尾部; human_* = 与人工盲看验证比) ==")
    print(pd.DataFrame(light_rows).to_string(index=False))
out = f"{vdir}/eval_variants.csv"
os.makedirs(vdir, exist_ok=True)
res.to_csv(out, index=False)
print(f"\n达标规则: rho >= 0.3 且区间下限 > 0, 且至少一端尾部召回 >= 0.3、精确 >= 0.5\n写入: {out}")
