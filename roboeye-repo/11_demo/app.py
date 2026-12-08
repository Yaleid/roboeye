"""RoboEye: 找出机器人数据集里 "某个任务在某种条件下几乎没有数据" 的缺口, 并在数据集之间比较。
运行: streamlit run app.py   (数据在 data/, 由 scripts/make_demo_data.py 导出)
- 支持任意多个数据集: clips.parquet 的 batch 列区分数据集, 名称和说明在 data/datasets.json。
- 缺口在网页里按同一条规则现场统计 (纯计数, 不调用模型), 所以任何数据集、任何组合都能看。"""
import json
from math import comb, exp, log
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="RoboEye", layout="wide")

TOOL = {"vlm_32b": "VLM 32B", "lora_4b": "LoRA 4B（蒸馏小模型）", "clip_centered": "CLIP", "objective": "元数据"}
COND = {"lighting": "光照", "table_appearance": "桌面外观", "distractors": "杂物多少", "elevation": "相机视角",
        "reach": "目标远近"}
LV = {"too_dark": "太暗", "normal": "正常", "plain_light": "素色浅", "plain_dark": "素色深",
      "textured_or_patterned": "有花纹", "few": "少", "some": "中", "many": "多", "low": "低", "typical": "一般",
      "high": "高", "near": "近", "middle": "中", "far": "远"}
LV_ORDER = {"lighting": ["normal", "too_dark"], "table_appearance": ["plain_light", "plain_dark", "textured_or_patterned"],
            "distractors": ["few", "some", "many"], "elevation": ["low", "typical", "high"], "reach": ["near", "middle", "far"]}
GEOM = ("elevation", "reach")
CAT_COLOR = {"真缺口": "#b03a2e", "地点造成": "#ca6f1e", "任务本身决定": "#717d7e", "证据不够": "#a6acaf"}
CAT_HELP = {"真缺口": "按采集地点调整后仍然很少：各地点都缺这种组合，值得专门补采",
            "地点造成": "做这个任务的地点恰好缺这种条件：去条件常见的地点补采即可",
            "任务本身决定": "任务本身就决定了这种组合很少，不需要补采",
            "证据不够": "校正多重比较后不显著，可能是碰巧"}
TASK_INHERENT = {("distractors", "few", "stack"): "叠东西本来就需要好几个物体，台面上杂物少的片段天然就少"}
THR, MIN_E = 0.25, 5
AB_COLORS = alt.Scale(domain=["A", "B"], range=["#2e86c1", "#e67e22"])


# ---------------- 数据 ----------------
@st.cache_data
def load():
    def opt(name, reader):
        p = DATA / name
        return reader(p) if p.exists() else None
    reg = json.loads((DATA / "datasets.json").read_text(encoding="utf-8")) if (DATA / "datasets.json").exists() else []
    return dict(clips=pd.read_parquet(DATA / "clips.parquet"), reg={d["id"]: d for d in reg},
                acc=opt("accuracy.csv", pd.read_csv), cost=opt("cost.csv", pd.read_csv),
                human=opt("human300.parquet", pd.read_parquet), agree=opt("agreement_new.csv", pd.read_csv))


D = load()
CLIPS = D["clips"]
DS = CLIPS["batch"].drop_duplicates().tolist()


def ds_name(i):
    return D["reg"].get(i, {}).get("name", i)


def binom_cdf(k, n, p):
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    return min(1.0, sum(exp(log(comb(n, i)) + i * log(p) + (n - i) * log(1 - p)) for i in range(int(k) + 1)))


def col_of(cond, tool):
    return f"{'objective' if cond in GEOM else tool}__{cond}"


@st.cache_data
def gaps(ds_ids: tuple, tool: str):
    """一个数据集 (或几个合并) 的全部 任务 x 条件档位 格子: 实际、应有、比值、p、q、按地点分层、归类。"""
    C = CLIPS[CLIPS["batch"].isin(ds_ids)]
    rows = []
    for cond in COND:
        col = col_of(cond, tool)
        if col not in C or C[col].notna().sum() == 0:
            continue
        sub = C[C[col].notna()]
        share = sub[col].value_counts(normalize=True)
        share_site = sub.groupby("site")[col].value_counts(normalize=True)
        for task, stt in sub.groupby("task_group"):
            cnt = stt[col].value_counts()
            n_site = stt.groupby("site").size()
            for lvl, p in share.items():
                e = len(stt) * p
                o = int(cnt.get(lvl, 0))
                es = float(sum(n * share_site.get((s, lvl), 0.0) for s, n in n_site.items()))
                rows.append(dict(condition=cond, level=lvl, task=task, task_n=len(stt), observed=o, expected=e,
                                 ratio=o / e if e else np.nan, gap=bool(e >= MIN_E and o / e < THR),
                                 p=binom_cdf(o, len(stt), p) if e >= MIN_E else np.nan,
                                 E_site=es, ratio_site=o / es if es else np.nan,
                                 sites=", ".join(f"{s} {n}" for s, n in n_site.sort_values(ascending=False).items())))
    G = pd.DataFrame(rows)
    if G.empty:
        return G
    m = G["p"].notna()
    pv = G.loc[m, "p"].to_numpy()
    o = pv.argsort()
    q = np.empty_like(pv)
    q[o] = np.minimum.accumulate((pv[o] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
    G.loc[m, "q"] = np.clip(q, 0, 1)

    def cat(r):
        if not r.gap:
            return None
        if (r.condition, r.level, r.task) in TASK_INHERENT:
            return "任务本身决定"
        if pd.isna(r.q) or r.q >= 0.05:
            return "证据不够"
        return "地点造成" if r.ratio_site >= THR else "真缺口"
    G["category"] = G.apply(cat, axis=1)
    return G


def badge(cond, tool):
    A = D["acc"]
    if cond in GEOM:
        return "元数据（相机外参 / 机器人状态），精确"
    if A is None:
        return ""
    r = A[(A["field"] == cond) & (A["method"] == tool)]
    if r.empty or pd.isna(r.iloc[0]["kappa"]):
        return ""
    k = r.iloc[0]["kappa"]
    return f"人工抽查 kappa {k:.2f}（{'高' if k >= 0.6 else '中' if k >= 0.4 else '低'}）"


def show_frames(ep, n=4):
    for k, c in zip(range(n), st.columns(n)):
        p = DATA / "thumbs" / f"{int(ep):06d}" / f"{k}.webp"
        if not p.exists():
            p = p.with_suffix(".jpg")
        if p.exists():
            c.image(str(p), width="stretch")


# ---------------- 侧栏 ----------------
with st.sidebar:
    st.title("RoboEye")
    st.caption("机器人数据集的条件覆盖检查")
    ds = st.selectbox("数据集", DS, format_func=ds_name)
    if D["reg"].get(ds, {}).get("desc"):
        st.caption(D["reg"][ds]["desc"])
    tool = st.radio("光照 / 桌面 / 杂物 用哪种工具打标签", ["vlm_32b", "lora_4b", "clip_centered"], format_func=TOOL.get,
                    help="相机视角、目标远近始终用元数据")
    min_n = st.slider("只看片段数 ≥ 的任务", 10, 100, 30, 10)
    with st.expander("缺口是怎么算的"):
        st.markdown(f"- **应有** = 这个任务的片段数 × 这个条件档位在整个数据集里的占比\n"
                    f"- **候选缺口**：应有 ≥ {MIN_E}，且 实际 < 应有的 {THR:.0%}\n"
                    "- **显著性**：二项分布 p 值，所有格子一起做多重比较校正（q 值）\n"
                    "- **按地点调整**：先按每个采集地点的比例算应有数再相加，用来判断是不是地点造成的")

C = CLIPS[CLIPS["batch"] == ds]
G = gaps((ds,), tool)
conds = [c for c in COND if col_of(c, tool) in C and C[col_of(c, tool)].notna().any()]

t1, t2, t3, t4, t5, t6 = st.tabs(["① 数据概览", "② 缺口", "③ 缺口详情", "④ 数据集对比", "⑤ 工具可信度", "⑥ 片段浏览"])

# ---------------- ① 数据概览 ----------------
with t1:
    a, b, c3 = st.columns(3)
    a.metric("片段", f"{len(C):,}")
    b.metric("采集地点", C["site"].nunique())
    c3.metric("任务大类", C["task_group"].nunique())
    left, right = st.columns([1, 1])
    with left:
        st.markdown("**只看任务：每个任务都有不少数据**")
        vc = C["task_group"].value_counts().rename_axis("任务").reset_index(name="片段数")
        st.altair_chart(alt.Chart(vc).mark_bar(color="#5d6d7e").encode(
            x=alt.X("片段数:Q"), y=alt.Y("任务:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=13)),
            tooltip=["任务", "片段数"]).properties(height=26 * len(vc)), width="stretch")
    with right:
        st.markdown("**但这些数据是在什么条件下采的？**（每个条件下各档位的占比）")
        rows = []
        for cond in conds:
            s = C[col_of(cond, tool)].value_counts(normalize=True)
            for i, lvl in enumerate(LV_ORDER[cond]):
                if lvl in s:
                    rows.append({"条件": COND[cond], "档位": LV[lvl], "占比": float(s[lvl]), "序": i})
        cv = pd.DataFrame(rows)
        if len(cv):
            ysort = [COND[c] for c in conds]
            bars = alt.Chart(cv).mark_bar(stroke="white").encode(
                y=alt.Y("条件:N", sort=ysort, title=None, axis=alt.Axis(labelFontSize=13)),
                x=alt.X("sum(占比):Q", axis=alt.Axis(format="%"), title=None),
                color=alt.Color("序:O", scale=alt.Scale(range=["#d6eaf8", "#85c1e9", "#2e86c1"]), legend=None),
                order="序:O", tooltip=["条件", "档位", alt.Tooltip("占比:Q", format=".0%")])
            text = alt.Chart(cv).transform_stack(
                stack="占比", as_=["s0", "s1"], groupby=["条件"], sort=[alt.SortField("序")]
            ).transform_calculate(mid="(datum.s0 + datum.s1) / 2", lab="datum.档位 + ' ' + format(datum.占比, '.0%')"
            ).transform_filter("datum.占比 >= 0.06").mark_text(color="black", fontSize=12).encode(
                y=alt.Y("条件:N", sort=ysort), x="mid:Q", text="lab:N")
            st.altair_chart((bars + text).properties(height=56 * len(conds)), width="stretch")
            st.caption(f"标签来源：光照 / 桌面 / 杂物 = {TOOL[tool]}；视角 / 远近 = 元数据")
    st.info("任务数量看起来都够，但条件分布并不均匀。哪些「任务 × 条件」组合几乎没有数据？→ ②")

# ---------------- ② 缺口 ----------------
with t2:
    if G.empty:
        st.warning("这个数据集没有可用的标签")
    else:
        big = G.groupby("task")["task_n"].first()
        big = big[big >= min_n].sort_values(ascending=False).index.tolist()
        cg = G[G.gap & G.task.isin(big)].sort_values("ratio")
        st.markdown(f"#### {ds_name(ds)}：找到 {len(cg)} 个候选缺口")
        if len(cg):
            for i in range(0, len(cg), 4):
                for (_, r), col in zip(cg.iloc[i:i + 4].iterrows(), st.columns(4)):
                    with col.container(border=True):
                        st.markdown(f"**{r.task} × {COND[r.condition]}：{LV.get(r.level, r.level)}**")
                        st.markdown(f"实际 **{r.observed}** 个 / 应有约 **{r.expected:.0f}** 个")
                        st.markdown(f"<span style='color:{CAT_COLOR.get(r.category, '#888')};font-weight:600'>"
                                    f"{r.category}</span>", unsafe_allow_html=True)
            st.caption("详细原因和示例片段见 ③")
        st.divider()
        cond = st.radio("看哪个条件的完整矩阵", conds, format_func=COND.get, horizontal=True)
        st.caption(f"标签来源：**{TOOL['objective' if cond in GEOM else tool]}** · {badge(cond, tool)}")
        g = G[(G.condition == cond) & G.task.isin(big)].copy()
        order = [LV[o] for o in LV_ORDER[cond] if o in set(g.level)]
        g["档位"] = g["level"].map(LV)
        g["比值"] = g["ratio"].clip(upper=1).where(g["expected"] >= MIN_E)
        g["文字"] = g.apply(lambda r: f"{r.observed} / {r.expected:.0f}" if r.gap else f"{r.observed}", axis=1)
        base = alt.Chart(g).encode(
            x=alt.X("档位:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, orient="top", labelFontSize=14)),
            y=alt.Y("task:N", sort=big, title=None, axis=alt.Axis(labelFontSize=13)))
        heat = base.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.condition("datum.expected >= 5",
                                alt.Color("比值:Q", scale=alt.Scale(domain=[0, 0.5, 1], range=["#a93226", "#f5b7b1", "#ffffff"],
                                                                    interpolate="rgb"),
                                          legend=alt.Legend(title="实际 / 应有", format=".0%", orient="bottom")),
                                alt.value("#d5d8dc")),
            tooltip=[alt.Tooltip("task", title="任务"), "档位", alt.Tooltip("observed", title="实际"),
                     alt.Tooltip("expected", title="应有", format=".1f"), alt.Tooltip("ratio", title="实际/应有", format=".0%")])
        box = base.mark_rect(fill=None, stroke="black", strokeWidth=2.5).transform_filter("datum.gap")
        text = base.mark_text(fontSize=13).encode(text="文字:N",
                                                   color=alt.condition("datum.gap", alt.value("white"), alt.value("#333")))
        st.altair_chart((heat + box + text).properties(height=34 * len(big)), width="stretch")
        st.caption("格子里是实际片段数；颜色越红 = 比按整体比例应有的少得多（白色 = 不少于应有）；"
                   "灰色 = 应有不到 5 个，样本太少不做判断；黑框 = 候选缺口（显示 实际 / 应有）。")

# ---------------- ③ 缺口详情 ----------------
with t3:
    cg = G[G.gap].sort_values("ratio") if not G.empty else G
    if cg.empty:
        st.info("这个数据集在当前工具下没有候选缺口。")
    else:
        lab = cg.apply(lambda r: f"{r.task} × {COND[r.condition]}：{LV.get(r.level, r.level)}（{r.category}）", axis=1)
        pick = st.selectbox("选一个缺口", lab.tolist())
        r = cg.loc[lab[lab == pick].index[0]]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("实际 / 应有", f"{r.observed} / {r.expected:.1f}")
        c2.metric("校正后 q 值", "—" if pd.isna(r.q) else (f"{r.q:.3f}" if r.q >= 0.001 else "< 0.001"),
                  help="< 0.05 说明不是碰巧")
        c3.metric("按地点调整后 实际/应有", f"{r.ratio_site:.0%}", help="考虑这个任务来自哪些采集地点之后")
        c4.markdown(f"<div style='background:{CAT_COLOR[r.category]};color:white;padding:14px;border-radius:8px;"
                    f"text-align:center;font-size:20px'>{r.category}</div>", unsafe_allow_html=True)
        lvl = LV.get(r.level, r.level)
        col = col_of(r.condition, tool)
        share_site = C[C[col].notna()].groupby("site")[col].apply(lambda s: (s == r.level).mean())
        if r.category == "任务本身决定":
            reason, sug = TASK_INHERENT[(r.condition, r.level, r.task)], "不需要补采"
        elif r.category == "证据不够":
            reason, sug = f"校正多重比较后不显著（q = {r.q:.3f}）", "暂不处理，数据更多时再看"
        elif r.category == "地点造成":
            top = "、".join(x.rsplit(" ", 1)[0] for x in r.sites.split(", ")[:2])
            reason = (f"「{r.task}」的片段主要来自 {top}，这些地点很少出现「{lvl}」；"
                      f"按地点调整后为应有的 {r.ratio_site:.0%}，地点基本能解释")
            sug = f"去「{lvl}」比例最高的地点（{share_site.idxmax()}，{share_site.max():.0%}）补采「{r.task}」类任务"
        else:
            reason = f"按采集地点调整后仍只有应有的 {r.ratio_site:.0%}，各地点都缺这种组合"
            sug = f"在现有地点专门补采「{r.task} × {lvl}」"
        st.markdown(f"**原因**：{reason}")
        st.markdown(f"**建议**：{sug}")
        st.caption(CAT_HELP[r.category])
        left, right = st.columns(2)
        sb = pd.DataFrame([x.rsplit(" ", 1) for x in r.sites.split(", ")], columns=["地点", "片段数"]).astype({"片段数": int})
        left.markdown(f"**「{r.task}」的片段来自哪些地点**")
        left.altair_chart(alt.Chart(sb).mark_bar(size=20, color="#5d6d7e").encode(
            x="片段数:Q", y=alt.Y("地点:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200, labelFontSize=13)),
            tooltip=["地点", "片段数"]).properties(height=max(150, 34 * len(sb))), width="stretch")
        ss = share_site.rename_axis("地点").reset_index(name="占比")
        right.markdown(f"**各地点的片段里「{lvl}」的占比**（全部任务）")
        right.altair_chart(alt.Chart(ss).mark_bar(size=20, color="#ca6f1e").encode(
            x=alt.X("占比:Q", axis=alt.Axis(format="%")),
            y=alt.Y("地点:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200, labelFontSize=13)),
            tooltip=["地点", alt.Tooltip("占比:Q", format=".0%")]).properties(height=max(150, 34 * len(ss))), width="stretch")
        tk = C[C["task_group"] == r.task]
        hit, other = tk[tk[col] == r.level], tk[tk[col] != r.level]
        st.markdown(f"**落在这一格的片段**（{len(hit)} 个；每行一个片段的 4 帧，按时间顺序）")
        for ep in hit["episode_index"].head(3):
            show_frames(ep)
        st.markdown("**同一任务的其他片段**（随机 3 个，对比用）")
        for ep in other.sample(min(3, len(other)), random_state=0)["episode_index"]:
            show_frames(ep)

# ---------------- ④ 数据集对比 ----------------
with t4:
    if len(DS) < 2:
        st.info("只有一个数据集，无法对比。")
    else:
        a, b = st.columns(2)
        A_id = a.selectbox("数据集 A", DS, index=0, format_func=ds_name, key="cmpA")
        B_id = b.selectbox("数据集 B", DS, index=1, format_func=ds_name, key="cmpB")
        CA, CB = CLIPS[CLIPS.batch == A_id], CLIPS[CLIPS.batch == B_id]
        nAB = "A + B 合并"
        m = st.columns(4)
        m[0].metric("片段 A / B", f"{len(CA):,} / {len(CB):,}")
        m[1].metric("采集地点 A / B", f"{CA.site.nunique()} / {CB.site.nunique()}")
        m[2].metric("共同的采集地点", len(set(CA.site) & set(CB.site)))
        m[3].metric("任务大类 A / B", f"{CA.task_group.nunique()} / {CB.task_group.nunique()}")

        st.markdown("#### 1. 任务构成（各任务占本数据集的比例）")
        tt = pd.concat([CA.task_group.value_counts(normalize=True).rename("A"),
                        CB.task_group.value_counts(normalize=True).rename("B")], axis=1).fillna(0)
        tt = tt[tt.max(axis=1) >= 0.01].sort_values("A", ascending=False)
        tl = tt.reset_index(names="任务").melt("任务", var_name="数据集", value_name="占比")
        st.altair_chart(alt.Chart(tl).mark_bar().encode(
            y=alt.Y("任务:N", sort=tt.index.tolist(), title=None, axis=alt.Axis(labelFontSize=13)),
            yOffset="数据集:N", x=alt.X("占比:Q", axis=alt.Axis(format="%"), title=None),
            color=alt.Color("数据集:N", scale=AB_COLORS, legend=alt.Legend(orient="top", title=None)),
            tooltip=["任务", "数据集", alt.Tooltip("占比:Q", format=".1%")]).properties(height=34 * len(tt)), width="stretch")

        st.markdown("#### 2. 条件覆盖（各档位占比）")
        ccs = [c for c in COND if col_of(c, tool) in CLIPS and CA[col_of(c, tool)].notna().any()
               and CB[col_of(c, tool)].notna().any()]
        rows = []
        for c in ccs:
            for nm, X in (("A", CA), ("B", CB)):
                s = X[col_of(c, tool)].value_counts(normalize=True)
                for lvl in LV_ORDER[c]:
                    rows.append({"条件": COND[c], "档位": LV[lvl], "数据集": nm, "占比": float(s.get(lvl, 0.0))})
        cc = pd.DataFrame(rows)
        if len(cc):
            for c, col in zip(ccs, st.columns(len(ccs))):
                sub = cc[cc["条件"] == COND[c]]
                col.markdown(f"**{COND[c]}**")
                col.altair_chart(alt.Chart(sub).mark_bar().encode(
                    x=alt.X("档位:N", sort=[LV[l] for l in LV_ORDER[c]], title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13)),
                    xOffset="数据集:N", y=alt.Y("占比:Q", axis=alt.Axis(format="%"), title=None, scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("数据集:N", scale=AB_COLORS, legend=alt.Legend(orient="top", title=None)),
                    tooltip=["档位", "数据集", alt.Tooltip("占比:Q", format=".0%")]).properties(height=220), width="stretch")
        miss = [COND[c] for c in COND if col_of(c, tool) in CLIPS and CA[col_of(c, tool)].notna().any()
                and not CB[col_of(c, tool)].notna().any()]
        if miss:
            st.caption("B 没有的条件（缺元数据）：" + "、".join(miss))

        st.markdown("#### 3. 缺口对比：分开看 vs 合并起来看")
        GA, GB, GAB = gaps((A_id,), tool), gaps((B_id,), tool), gaps((A_id, B_id), tool)
        keys = lambda X: {(r.condition, r.level, r.task) for r in X[X.gap].itertuples()} if len(X) else set()  # noqa: E731
        kA, kB, kAB = keys(GA), keys(GB), keys(GAB)
        m = st.columns(4)
        m[0].metric("A 的缺口", len(kA))
        m[1].metric("B 的缺口", len(kB))
        m[2].metric("两边都缺", len(kA & kB))
        m[3].metric("合并后仍缺", len(kAB))
        allk = sorted(kA | kB | kAB)
        if allk:
            def look(X, k):
                if X.empty:
                    return "—"
                r = X[(X.condition == k[0]) & (X.level == k[1]) & (X.task == k[2])]
                if r.empty:
                    return "无数据"
                r = r.iloc[0]
                return f"{r.observed} / {r.expected:.0f}" + ("  ⚠" if r.gap else "")
            tab = pd.DataFrame([{"任务 × 条件": f"{k[2]} × {COND[k[0]]}：{LV.get(k[1], k[1])}",
                                 "A（实际 / 应有）": look(GA, k), "B（实际 / 应有）": look(GB, k), nAB: look(GAB, k),
                                 "结论": ("B 没有这个条件" if not CB[col_of(k[0], tool)].notna().any() else
                                        "合并后仍缺" if k in kAB else "合并后补上了")} for k in allk])
            st.dataframe(tab, hide_index=True, width="stretch")
            st.caption("⚠ = 在该数据集里是候选缺口。“合并后补上了” = 另一个数据集正好有这种组合，两边合起来就不缺了。")

        st.markdown("#### 4. 覆盖率：能判断的「任务 × 条件」组合里，不缺数据的比例")
        rows = []
        for nm, X in (("A", GA), ("B", GB), (nAB, GAB)):
            if X.empty:
                continue
            for c in COND:
                g = X[(X.condition == c) & (X.expected >= MIN_E)]
                if len(g):
                    rows.append({"数据集": nm, "条件": COND[c], "比例": f"{1 - g.gap.mean():.0%}（{len(g)} 个组合）"})
        cv = pd.DataFrame(rows)
        if len(cv):
            st.dataframe(cv.pivot_table(index="条件", columns="数据集", values="比例", aggfunc="first")
                         .reindex(index=[COND[c] for c in COND if COND[c] in set(cv.条件)],
                                  columns=[x for x in ["A", "B", nAB] if x in set(cv.数据集)]).fillna("—"), width="stretch")
        st.caption(f"A = {ds_name(A_id)}；B = {ds_name(B_id)}")

# ---------------- ⑤ 工具可信度 ----------------
with t5:
    A = D["acc"]
    if A is not None:
        st.markdown("#### 人工抽查（300 个片段）：每个条件该用哪种工具")
        a = A[A["method"].isin(list(TOOL))].copy()
        a["工具"] = a["method"].map(TOOL)
        a["显示"] = a.apply(lambda r: r["note"] if isinstance(r.get("note"), str) and r["note"] else
                            f"{r.kappa:.2f}（{r.kappa_lo:.2f}–{r.kappa_hi:.2f}）", axis=1)
        piv = a[a["field"].isin(COND)].pivot_table(index="field", columns="工具", values="显示", aggfunc="first")
        piv = piv.reindex(index=[c for c in COND if c in piv.index],
                          columns=[TOOL[t] for t in TOOL if TOOL[t] in piv.columns]).fillna("—")
        piv.index = piv.index.map(COND)
        piv.index.name = "条件"
        st.dataframe(piv, width="stretch")
        st.caption("数字为 kappa（括号内 95% 区间）：≥ 0.6 高，0.4–0.6 中，< 0.4 低。"
                   "结论：桌面、杂物用 VLM；视角、远近用元数据；CLIP 都不行。")
    if D["cost"] is not None:
        st.markdown("#### 成本")
        cst = D["cost"].assign(工具=lambda d: d["method"].map(TOOL))
        st.dataframe(cst[["工具", "gpus", "sec_per_clip", "gpu_h_per_video_h", "note"]].rename(columns={
            "gpus": "GPU 数", "sec_per_clip": "秒 / 片段", "gpu_h_per_video_h": "GPU 小时 / 每小时视频", "note": "说明"}),
            hide_index=True, width="stretch")
    if D["agree"] is not None:
        st.markdown("#### 换到另一个数据集，各工具和 32B 还一致吗（kappa）")
        ag = D["agree"].copy()
        ag = ag[ag["method"].isin(["lora_4b", "clip_centered"]) & ag["field"].isin(COND)]
        ag["工具"], ag["条件"], ag["数据集"] = ag["method"].map(TOOL), ag["field"].map(COND), ag["batch"].map(ds_name)
        st.dataframe(ag.pivot_table(index=["工具", "条件"], columns="数据集", values="kappa").round(2), width="stretch")

# ---------------- ⑥ 片段浏览 ----------------
with t6:
    c1, c2, c3 = st.columns(3)
    tg = c1.selectbox("任务", ["全部"] + C["task_group"].value_counts().index.tolist())
    fc = c2.selectbox("条件", conds, format_func=COND.get)
    lv = c3.selectbox("档位", ["全部"] + LV_ORDER.get(fc, []), format_func=lambda x: LV.get(x, x))
    only_h = st.checkbox("只看有人工标注的片段")
    F = C if tg == "全部" else C[C["task_group"] == tg]
    if lv != "全部":
        F = F[F[col_of(fc, tool)] == lv]
    if only_h:
        F = F[F["in_human300"]]
    st.caption(f"{len(F)} 个片段，显示前 8 个")
    H = D["human"].set_index("episode_index") if D["human"] is not None else None
    for _, r in F.head(8).iterrows():
        st.markdown(f"**#{int(r.episode_index)}** · {r.task_group} · {r.site} · _{r.instruction}_")
        show_frames(r.episode_index)
        lab = {COND[c]: {TOOL[t]: LV.get(r.get(f"{t}__{c}"), "—") for t in TOOL
                         if f"{t}__{c}" in r.index and (t == "objective") == (c in GEOM)} for c in conds}
        tab = pd.DataFrame(lab)
        if H is not None and r.episode_index in H.index:
            tab.loc["人工标注"] = [LV.get(H.loc[r.episode_index].get(c), "—") if c in H.columns else "—" for c in conds]
        st.dataframe(tab, width="stretch")
        st.divider()
