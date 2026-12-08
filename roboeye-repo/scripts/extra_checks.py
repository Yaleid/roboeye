"""补充检查 (12/7 晚), 只用 CPU。四部分:
1. 光照的同误报比较: 在和各 VLM 相同的误报率下, CLIP (太暗分 - 正常分) 能抓到多少 too_dark。
   CLIP 的阈值直接在 human300 上选 (对 CLIP 有利), 所以这是 CLIP 的上限。另给 AUC 的场景 bootstrap 区间。
2. 光照的 VLM + CLIP 混合方案, 在 human300 上按场景随机分两半交叉验证 (一半选参数, 另一半测), 重复 50 次:
   CLIP-only : CLIP 分数 > t 判暗 (t 在训练半选)
   OR        : VLM 判暗 或 CLIP 分数 > t
   SCREEN    : CLIP 分数排在前 q% 的片段才交给 VLM 判, 其余直接判正常 (q 从 5/10/15/20/30% 选); 报告需要 VLM 判的比例 (成本)
   选参数的标准事先定好: 训练半上 kappa 最高。报告测试半上合并的 kappa / 召回 / 误报率 (50 次的中位数和 5%-95% 范围)。
3. 反向参照的删除实验: 用 CLIP (centered) 当参照, 看 VLM 能不能找回 "CLIP 眼中的缺口"; 再用 LoRA 当参照做一遍。
   和 removal_exp_v2 的 B 部分对照: 如果互相都找不到对方的缺口, 说明删除实验测的是 "标签是否一致", "谁更准" 只能由人工标注回答。
4. 正式缺口 (gap_matrix.py 的 32B 版) 的统计检验和原因:
   p 值 = 二项分布下 "实际数这么少或更少" 的概率; 对所有期望 >= 5 的格子做 BH 校正 (q 值)。
   按采集地点分层的期望: E_site = sum_s (该任务在地点 s 的片段数 x 该档位在地点 s 的占比)。
     若 实际/E_site 不再 < 0.25 -> 缺口可以由 "地点构成" 解释; 否则地点解释不了。
   每个缺口拼一张图: 该任务的片段 (第 1 帧) 随机 8 个 + 落在该档位的片段 (全部, 最多 8 个), 方便人工看标签对不对。
输出: results/extra/*.csv, results/extra/gap_*.jpg, results/extra/extra_checks.md
用法: python scripts/extra_checks.py"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cond_sources import load_sources  # noqa: E402

RE = os.environ["RE"]
OUT = f"{RE}/results/extra"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


tasks = pd.read_parquet(f"{RE}/data/task_family.parquet")[["episode_index", "task_group"]]
man = pd.read_parquet(f"{RE}/data/manifest.parquet")
ids = man["episode_index"].astype(int).tolist()
T = load_sources(RE, ids=ids)
site = man.set_index("episode_index")["subset"].astype(str)
obj = pd.read_parquet(f"{RE}/data/objective_v2.parquet").set_index("episode_index")
scene = (site + "|" + (obj.reindex(site.index)[["cam_x", "cam_y", "cam_z"]] / 0.02).round().astype("Int64")
         .astype(str).agg(",".join, axis=1))
S = pd.read_parquet(f"{RE}/data/clip_text_scores.parquet").set_index("episode_index")
dark_score = (S["lighting__too_dark"] - S["lighting__normal"]).rename("clip_dark")
H = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RE}/results/human300/h300_p*.csv"))],
              ignore_index=True).drop_duplicates("episode_index", keep="last").set_index("episode_index")


def kappa(y, p):
    y, p = np.asarray(y), np.asarray(p)
    po = np.mean(y == p)
    pe = sum(np.mean(y == c) * np.mean(p == c) for c in set(y) | set(p))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


# ========== 1. 光照: 同误报比较 ==========
say("# 补充检查\n\n## 1. 光照: 同样误报率下的比较 (human300)")
hl = H["lighting"].dropna()
hl = hl[hl != "unclear"]
L = pd.DataFrame({"y": (hl == "too_dark")}).join(dark_score).join(scene.rename("scene"))
for tag in ("vlm_32b", "vlm_4b", "lora_4b"):
    L[tag] = T[f"{tag}__lighting"].reindex(L.index) == "too_dark"
L = L.dropna(subset=["clip_dark"])
y = L["y"].to_numpy()
neg = L.loc[~L["y"], "clip_dark"].to_numpy()


def auc(yy, s):
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = yy.sum(), (~yy).sum()
    return (r[yy].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


uniq = L["scene"].unique()
idx = {u: np.flatnonzero(L["scene"].to_numpy() == u) for u in uniq}
boots = []
for _ in range(1000):
    ii = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
    if L["y"].to_numpy()[ii].sum() > 0:
        boots.append(auc(L["y"].to_numpy()[ii], L["clip_dark"].to_numpy()[ii]))
say(f"CLIP AUC = {auc(y, L['clip_dark'].to_numpy()):.3f}, 场景 bootstrap 95% 区间 "
    f"({np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}); n={len(L)}, 太暗 {int(y.sum())}")
rows = []
for tag in ("vlm_32b", "vlm_4b", "lora_4b"):
    p = L[tag].to_numpy()
    tpr, fpr = p[y].mean(), p[~y].mean()
    k = max(int(np.floor(fpr * len(neg))), 0)  # CLIP 允许的误报个数 <= VLM 的
    thr = np.sort(neg)[::-1][k] if k < len(neg) else -np.inf
    cp = L["clip_dark"].to_numpy() > thr
    rows.append({"VLM": tag, "VLM 召回": round(tpr, 2), "VLM 误报率": round(fpr, 3),
                 "CLIP 同误报下召回": round(cp[y].mean(), 2), "CLIP 误报率": round(cp[~y].mean(), 3),
                 "VLM kappa": round(kappa(y, p), 3), "CLIP kappa": round(kappa(y, cp), 3)})
R1 = pd.DataFrame(rows)
say(R1.to_string(index=False))
say("(CLIP 的阈值是在这 300 个上直接选的, 对 CLIP 有利, 是它的上限)")
R1.to_csv(f"{OUT}/1_light_same_fpr.csv", index=False)

# ========== 2. 光照: 混合方案, 按场景两半交叉验证 ==========
say("\n## 2. 光照: VLM + CLIP 混合 (按场景分两半, 一半选参数一半测, 重复 50 次)")
QS = [0.05, 0.10, 0.15, 0.20, 0.30]


def rule(name, df, par, base):
    s = df["clip_dark"].to_numpy()
    v = df[base].to_numpy()
    if name == "VLM only":
        return v
    if name == "CLIP only":
        return s > par
    if name == "OR":
        return v | (s > par)
    if name == "SCREEN":
        return v & (s >= par)
    raise ValueError(name)


def cands(name, df):
    s = np.sort(df["clip_dark"].to_numpy())
    if name == "VLM only":
        return [None]
    if name == "SCREEN":
        return [np.quantile(s, 1 - q) for q in QS]
    return list(np.quantile(s, np.linspace(0.5, 0.995, 60)))


res = []
for rep in range(50):
    r = np.random.default_rng(100 + rep)
    perm = r.permutation(uniq)
    halves = [set(perm[: len(perm) // 2]), set(perm[len(perm) // 2:])]
    for base in ("vlm_32b", "lora_4b"):
        for name in ("VLM only", "CLIP only", "OR", "SCREEN"):
            yt, pt, used = [], [], []
            for a in (0, 1):
                tr = L[L["scene"].isin(halves[a])]
                te = L[L["scene"].isin(halves[1 - a])]
                best = max(cands(name, tr), key=lambda c: (np.nan_to_num(kappa(tr["y"], rule(name, tr, c, base)), nan=-1)))
                if name == "SCREEN":  # 测试半用同样的比例 q, 换算成测试半自己的分位数会偷看; 这里用全体 3250 的分位数
                    q = 1 - (np.sort(tr["clip_dark"].to_numpy()) < best).mean()
                    best = dark_score.quantile(1 - q)
                    used.append((te["clip_dark"].to_numpy() >= best).mean())
                yt += list(te["y"])
                pt += list(rule(name, te, best, base))
            yt, pt = np.array(yt, bool), np.array(pt, bool)
            res.append({"base": base, "rule": name, "rep": rep, "kappa": kappa(yt, pt), "recall": pt[yt].mean(),
                        "fpr": pt[~yt].mean(), "vlm_share": np.mean(used) if used else (0.0 if name == "CLIP only" else 1.0)})
R2 = pd.DataFrame(res)
agg = R2.groupby(["base", "rule"]).agg(
    kappa=("kappa", "median"), kappa_lo=("kappa", lambda x: x.quantile(.05)), kappa_hi=("kappa", lambda x: x.quantile(.95)),
    recall=("recall", "median"), fpr=("fpr", "median"), vlm_share=("vlm_share", "median")).round(3).reset_index()
say(agg.to_string(index=False))
say("(vlm_share = 需要 VLM 判光照的片段比例; SCREEN 的意义是省掉这部分调用)")
R2.to_csv(f"{OUT}/2_light_hybrid_reps.csv", index=False)
agg.to_csv(f"{OUT}/2_light_hybrid.csv", index=False)

# ========== 3. 反向参照的删除实验 ==========
say("\n## 3. 反向参照的删除实验 (删除 100%; thr = 0.25 / 0.4)")
d = tasks.rename(columns={"task_group": "task"}).set_index("episode_index").join(T).reset_index()


def flagged(df, method, cond, thr):
    if method == "instruction":
        vc = df["task"].value_counts()
        return {(t, "*") for t, n in vc.items() if n < thr * vc.median()}
    col = f"{method}__{cond}"
    sub = df[df[col].notna()]
    share = sub[col].value_counts(normalize=True)
    out = set()
    for t, st in sub.groupby("task"):
        cnt = st[col].value_counts()
        for lvl, p in share.items():
            e = len(st) * p
            if e >= 5 and cnt.get(lvl, 0) / e < thr:
                out.add((t, lvl))
    return out


REFS = {"ref_vlm_32b": "vlm_32b", "ref_clip_centered": "clip_centered", "ref_lora_4b": "lora_4b"}
CONDS = {"table_appearance": ["plain_dark", "textured_or_patterned"], "distractors": ["few", "many"]}
ALL = ["vlm_32b", "lora_4b", "vlm_4b", "clip_centered", "clip_raw", "instruction"]
rows = []
for part, gt in REFS.items():
    for cond, lvls in CONDS.items():
        g = f"{gt}__{cond}"
        cells = []
        for lvl in lvls:
            cnt = d[d[g] == lvl].groupby("task").size()
            cells += [(t, lvl) for t, n in cnt.items() if n >= 8]
        sel = [cells[i] for i in np.random.default_rng(0).permutation(len(cells))[:20]]
        for thr in (0.25, 0.4):
            base = {m: flagged(d, m, cond, thr) for m in ALL if m != gt}
            for t, lvl in sel:
                rest = d.drop(index=d.index[(d["task"] == t) & (d[g] == lvl)])
                for m in base:
                    f = flagged(rest, m, cond, thr)
                    tgt = (t, "*") if m == "instruction" else (t, lvl)
                    rows.append({"reference": part, "condition": cond, "thr": thr, "method": m, "found": tgt in f})
R3 = pd.DataFrame(rows)
P3 = R3.pivot_table(index=["condition", "thr", "method"], columns="reference", values="found", aggfunc="mean").round(2)
say(P3.to_string())
say("(每一列: 用这个方法的标签当参照制造缺口; 每个格子: 行里的方法能找回的比例)")
R3.to_csv(f"{OUT}/3_removal_reversed.csv", index=False)

# ========== 4. 缺口的统计检验和原因 ==========
say("\n## 4. 正式缺口: p 值 (BH 校正) + 按地点分层的期望")
from math import comb, log, exp  # noqa: E402


def binom_cdf(k, n, p):
    k, n = int(k), int(n)
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    lp, lq = log(p), log(1 - p)
    return min(1.0, sum(exp(log(comb(n, i)) + i * lp + (n - i) * lq) for i in range(k + 1)))



G = pd.read_csv(f"{RE}/results/gaps/gaps_vlm_32b.csv")
G = G[G["expected"] >= 5].copy()
G["p"] = [binom_cdf(o, n, e / n) for o, n, e in zip(G["observed"], G["task_n"], G["expected"])]
m = len(G)
order = G["p"].rank(method="first").astype(int)
G["q"] = (G["p"] * m / order)
G = G.sort_values("p")
G["q"] = np.minimum.accumulate(G["q"][::-1])[::-1].clip(upper=1)
dd = tasks.set_index("episode_index").join(T).join(site.rename("site"))
rows = []
for _, r in G[G["candidate_gap"]].iterrows():
    col = f"{r['label_source']}__{r['condition']}"
    sub = dd[dd[col].notna()]
    share_site = sub.groupby("site")[col].apply(lambda s: (s == r["level"]).mean())
    n_ts = sub[sub["task_group"] == r["task"]].groupby("site").size()
    e_site = float((n_ts * share_site.reindex(n_ts.index).fillna(0)).sum())
    top = n_ts.sort_values(ascending=False)
    rows.append({"condition": r["condition"], "level": r["level"], "task": r["task"], "observed": r["observed"],
                 "expected": r["expected"], "p": f"{r['p']:.1e}", "q": round(r["q"], 3),
                 "E_site": round(e_site, 2), "ratio_site": round(r["observed"] / e_site, 3) if e_site else np.nan,
                 "地点解释得了吗": "是" if e_site and r["observed"] / e_site >= 0.25 else "否",
                 "任务的地点构成": ", ".join(f"{s} {n}" for s, n in top.items())})
R4 = pd.DataFrame(rows)
say(R4.to_string(index=False))
say(f"(共检验 {m} 个期望 >= 5 的格子; q < 0.05 表示校正多重比较后仍显著)")
R4.to_csv(f"{OUT}/4_gaps_tested.csv", index=False)

try:
    from PIL import Image, ImageDraw
    W, Hh = 160, 90
    for _, r in R4.iterrows():
        col = f"{G.loc[(G.task == r['task']) & (G.level == r['level']) & (G.condition == r['condition']), 'label_source'].iloc[0]}__{r['condition']}"
        tk = dd[dd["task_group"] == r["task"]]
        hit = tk[tk[col] == r["level"]].index.tolist()[:8]
        rest_ = tk[tk[col] != r["level"]]
        oth = rest_.sample(min(8, len(rest_)), random_state=0).index.tolist()
        sheet = Image.new("RGB", (W * 8, Hh * 2 + 30), "white")
        dr = ImageDraw.Draw(sheet)
        dr.text((4, 2), f"{r['task']} | top: labeled {r['level']} ({len(hit)} shown) | bottom: other clips of this task", fill="black")
        for row_i, eps in enumerate((hit, oth)):
            for j, e in enumerate(eps):
                p = f"{RE}/data/frames/{int(e):06d}/0.jpg"
                if os.path.exists(p):
                    sheet.paste(Image.open(p).resize((W, Hh)), (j * W, 30 + row_i * Hh))
        sheet.save(f"{OUT}/gap_{r['condition']}_{r['level']}_{r['task']}.jpg", quality=85)
    say(f"缺口示例图: {OUT}/gap_*.jpg")
except Exception as e:  # noqa: BLE001
    say("示例图没生成:", repr(e)[:200])

open(f"{OUT}/extra_checks.md", "w").write("\n".join(LOG) + "\n")
print(f"\n写入: {OUT}/")
