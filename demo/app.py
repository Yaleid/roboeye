"""RoboEye demo: find task × condition combinations a robot dataset barely covers, and compare datasets.

Run from the repository root:   streamlit run demo/app.py
- UI only. Data loading, validation and the gap rule live in src/roboeye (shared with experiments/ and tests/).
- Data: demo/data/ (shipped with the repo), or the folder given by the ROBOEYE_DATA environment variable.
- Any number of datasets: the `batch` column of clips.parquet tells them apart; names in datasets.json.
- Gaps are recomputed live in the page (pure counting, no model calls), so any dataset, labeling tool
  or merged pair can be inspected.
- Language switch (English / 中文) in the sidebar.
"""

import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from roboeye import GEOMETRY, Category, DataError, GapRule, compute_gaps, label_column, load_bundle

ROOT = Path(__file__).resolve().parent.parent

DATA = Path(os.environ.get("ROBOEYE_DATA", Path(__file__).resolve().parent / "data"))
RULE = GapRule()
st.set_page_config(page_title="RoboEye", layout="wide")

# ---------------- language ----------------
with st.sidebar:
    LANG = st.radio("Language · 语言", ["English", "中文"], horizontal=True, key="lang")
EN = LANG == "English"


def t(zh, en):
    return en if EN else zh


TOOL = {
    "vlm_32b": "VLM 32B",
    "lora_4b": t("LoRA 4B（蒸馏小模型）", "LoRA 4B (distilled)"),
    "clip_centered": "CLIP",
    "objective": t("元数据", "Metadata"),
}
COND = {
    "lighting": t("光照", "Lighting"),
    "table_appearance": t("桌面外观", "Table appearance"),
    "distractors": t("杂物多少", "Clutter"),
    "elevation": t("相机视角", "Camera viewpoint"),
    "reach": t("目标远近", "Reach"),
}
LV = {
    "too_dark": t("太暗", "too dark"),
    "normal": t("正常", "normal"),
    "plain_light": t("素色浅", "plain light"),
    "plain_dark": t("素色深", "plain dark"),
    "textured_or_patterned": t("有花纹", "patterned"),
    "few": t("少", "few"),
    "some": t("中", "some"),
    "many": t("多", "many"),
    "low": t("低", "low"),
    "typical": t("一般", "typical"),
    "high": t("高", "high"),
    "near": t("近", "near"),
    "middle": t("中", "middle"),
    "far": t("远", "far"),
}
LV_ORDER = {
    "lighting": ["normal", "too_dark"],
    "table_appearance": ["plain_light", "plain_dark", "textured_or_patterned"],
    "distractors": ["few", "some", "many"],
    "elevation": ["low", "typical", "high"],
    "reach": ["near", "middle", "far"],
}
GEOM = GEOMETRY
NX, SC, IT, NE = (
    Category.NOT_EXPLAINED_BY_SITE.value,
    Category.SITE_CAUSED.value,
    Category.IMPLIED_BY_TASK.value,
    Category.NOT_ENOUGH_EVIDENCE.value,
)
CAT_COLOR = {NX: "#b03a2e", SC: "#ca6f1e", IT: "#717d7e", NE: "#a6acaf"}
CATN = {
    NX: t("真缺口", "Not explained by site"),
    SC: t("地点造成", "Site-caused"),
    IT: t("任务本身决定", "Implied by task"),
    NE: t("证据不够", "Not enough evidence"),
}
CAT_HELP = {
    NX: t(
        "按采集地点调整后仍然很少：各地点都缺这种组合，值得专门补采",
        "Still rare after adjusting for collection site: every site lacks this combination, worth collecting on purpose",
    ),
    SC: t(
        "做这个任务的地点恰好缺这种条件：去条件常见的地点补采即可",
        "The sites that did this task happen to lack this condition: collect at a site where it is common",
    ),
    IT: t(
        "任务本身就决定了这种组合很少，不需要补采", "The task itself makes this combination rare; no need to collect"
    ),
    NE: t("校正多重比较后不显著，可能是碰巧", "Not significant after multiple-comparison correction; may be chance"),
}
TASK_INHERENT = {
    ("distractors", "few", "stack"): t(
        "叠东西本来就需要好几个物体，台面上杂物少的片段天然就少",
        "Stacking needs several objects, so clips with little clutter are naturally rare",
    )
}
NOTE_EN = {
    "元数据（相机外参 / 机器人状态），精确": "Metadata (camera extrinsics / robot state), exact",
    "与元数据的相关只有 0.066，不可用": "Correlation with metadata only 0.066, unusable",
    "与元数据的相关只有 0.047，不可用": "Correlation with metadata only 0.047, unusable",
    "与元数据的相关只有 0.065，不可用": "Correlation with metadata only 0.065, unusable",
    "主字段 4 帧 + 光照 1 帧；Qwen3-VL-32B FP8，2 张 A100": "Main fields 4 frames + lighting 1 frame; Qwen3-VL-32B FP8, 2× A100",
    "同上，4B LoRA，1 张 A100；约便宜 6.7 倍": "Same, 4B LoRA, 1× A100; about 6.7× cheaper",
    "粗估（整个任务 8.9 分钟 / 3250 个片段，含模型加载）": "Rough estimate (8.9 min for 3,250 clips, incl. model loading)",
}
DS_EN = {
    "original": (
        "DROID · 6 original sites (A)",
        "403 Fairmont, Autolab, BAIR, Gates, KAIST, TRI; 3,000 clips with tasks",
    ),
    "new": (
        "DROID · 6 new sites (B)",
        "394 Franklin, 416 W Dana St, 640 Palo Alto Ave, 780 Shary Ave, Penn Levine 457, RAIL; "
        "3,000 clips (from Cosmos3-DROID)",
    ),
}
THR, MIN_E = RULE.threshold, RULE.min_expected
AB_COLORS = alt.Scale(domain=["A", "B"], range=["#2e86c1", "#e67e22"])


def note(x):
    if not (EN and isinstance(x, str)):
        return x
    if x in NOTE_EN:
        return NOTE_EN[x]
    if x.startswith("与元数据的相关只有"):
        return "Correlation with metadata only " + x.split("只有", 1)[1].split("，")[0].strip() + ", unusable"
    return x


# ---------------- data ----------------
@st.cache_data
def load(path: str):
    b = load_bundle(path)
    return dict(
        clips=b["clips"], reg=b["registry"], acc=b["accuracy"], cost=b["cost"], human=b["human"], agree=b["agreement"]
    )


try:
    D = load(str(DATA))
except DataError as e:
    st.error(f"RoboEye could not load its data: {e}")
    st.stop()
CLIPS = D["clips"]
DS = CLIPS["batch"].drop_duplicates().tolist()


def ds_name(i):
    d = D["reg"].get(i, {})
    if EN:
        return d.get("name_en") or DS_EN.get(i, (d.get("name", i),))[0]
    return d.get("name", i)


def ds_desc(i):
    d = D["reg"].get(i, {})
    if EN:
        return d.get("desc_en") or (DS_EN[i][1] if i in DS_EN else d.get("desc", ""))
    return d.get("desc", "")


def col_of(cond, tool):
    return label_column(cond, tool)


@st.cache_data
def gaps(ds_ids: tuple, tool: str):
    """All task × condition-level cells of one dataset (or several merged); see roboeye.gaps.compute_gaps."""
    return compute_gaps(CLIPS, tool, ds_ids, RULE)


def badge(cond, tool):
    A = D["acc"]
    if cond in GEOM:
        return t("元数据（相机外参 / 机器人状态），精确", "metadata (camera extrinsics / robot state), exact")
    if A is None:
        return ""
    r = A[(A["field"] == cond) & (A["method"] == tool)]
    if r.empty or pd.isna(r.iloc[0]["kappa"]):
        return ""
    k = r.iloc[0]["kappa"]
    lvl = t("高", "high") if k >= 0.6 else t("中", "medium") if k >= 0.4 else t("低", "low")
    return t(f"人工抽查 kappa {k:.2f}（{lvl}）", f"human check: kappa {k:.2f} ({lvl})")


def show_frames(ep, n=4):
    for k, c in zip(range(n), st.columns(n)):
        p = DATA / "thumbs" / f"{int(ep):06d}" / f"{k}.webp"
        if not p.exists():
            p = p.with_suffix(".jpg")
        if p.exists():
            c.image(str(p), width="stretch")


# ---------------- sidebar ----------------
with st.sidebar:
    st.title("RoboEye")
    st.caption(t("机器人数据集的条件覆盖检查", "Condition coverage check for robot datasets"))
    ds = st.selectbox(t("数据集", "Dataset"), DS, format_func=ds_name)
    if ds_desc(ds):
        st.caption(ds_desc(ds))
    tool = st.radio(
        t("光照 / 桌面 / 杂物 用哪种工具打标签", "Labeler for lighting / table / clutter"),
        ["vlm_32b", "lora_4b", "clip_centered"],
        format_func=TOOL.get,
        help=t("相机视角、目标远近始终用元数据", "Viewpoint and reach always come from metadata"),
    )
    min_n = st.slider(t("只看片段数 ≥ 的任务", "Only tasks with at least this many clips"), 10, 100, 30, 10)
    with st.expander(t("缺口是怎么算的", "How gaps are computed")):
        st.markdown(
            t(
                f"- **应有** = 这个任务的片段数 × 这个条件档位在整个数据集里的占比\n"
                f"- **候选缺口**：应有 ≥ {MIN_E}，且 实际 < 应有的 {THR:.0%}\n"
                "- **显著性**：二项分布 p 值，所有格子一起做多重比较校正（q 值）\n"
                "- **按地点调整**：先按每个采集地点的比例算应有数再相加，用来判断是不是地点造成的",
                f"- **Expected** = clips of this task × share of this condition level in the whole dataset\n"
                f"- **Candidate gap**: expected ≥ {MIN_E} and observed < {THR:.0%} of expected\n"
                "- **Significance**: binomial p-value, corrected over all cells together (q value)\n"
                "- **Site-adjusted**: expected counts computed per collection site and summed, to tell whether the site explains it",
            )
        )

C = CLIPS[CLIPS["batch"] == ds]
G = gaps((ds,), tool)
conds = [c for c in COND if col_of(c, tool) in C and C[col_of(c, tool)].notna().any()]

t1, t2, t3, t4, t5, t6 = st.tabs(
    [
        t("① 数据概览", "① Overview"),
        t("② 缺口", "② Gaps"),
        t("③ 缺口详情", "③ Gap detail"),
        t("④ 数据集对比", "④ Dataset comparison"),
        t("⑤ 工具可信度", "⑤ Tool reliability"),
        t("⑥ 片段浏览", "⑥ Clip browser"),
    ]
)

# ---------------- ① overview ----------------
with t1:
    a, b, c3 = st.columns(3)
    a.metric(t("片段", "Clips"), f"{len(C):,}")
    b.metric(t("采集地点", "Collection sites"), C["site"].nunique())
    c3.metric(t("任务大类", "Task families"), C["task_group"].nunique())
    left, right = st.columns([1, 1])
    kT, kN = t("任务", "Task"), t("片段数", "Clips")
    with left:
        st.markdown(t("**只看任务：每个任务都有不少数据**", "**By task alone, every task has plenty of data**"))
        vc = C["task_group"].value_counts().rename_axis(kT).reset_index(name=kN)
        st.altair_chart(
            alt.Chart(vc)
            .mark_bar(color="#5d6d7e")
            .encode(
                x=alt.X(f"{kN}:Q"),
                y=alt.Y(f"{kT}:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=13)),
                tooltip=[kT, kN],
            )
            .properties(height=26 * len(vc)),
            width="stretch",
        )
    with right:
        st.markdown(
            t(
                "**但这些数据是在什么条件下采的？**（每个条件下各档位的占比）",
                "**But under which conditions was it collected?** (share of each level per condition)",
            )
        )
        kC, kL, kS = t("条件", "Condition"), t("档位", "Level"), t("占比", "Share")
        rows = []
        for cond in conds:
            s = C[col_of(cond, tool)].value_counts(normalize=True)
            for i, lvl in enumerate(LV_ORDER[cond]):
                if lvl in s:
                    rows.append({kC: COND[cond], kL: LV[lvl], kS: float(s[lvl]), "order": i})
        cv = pd.DataFrame(rows)
        if len(cv):
            ysort = [COND[c] for c in conds]
            bars = (
                alt.Chart(cv)
                .mark_bar(stroke="white")
                .encode(
                    y=alt.Y(f"{kC}:N", sort=ysort, title=None, axis=alt.Axis(labelFontSize=13)),
                    x=alt.X(f"sum({kS}):Q", axis=alt.Axis(format="%"), title=None),
                    color=alt.Color("order:O", scale=alt.Scale(range=["#d6eaf8", "#85c1e9", "#2e86c1"]), legend=None),
                    order="order:O",
                    tooltip=[kC, kL, alt.Tooltip(f"{kS}:Q", format=".0%")],
                )
            )
            text = (
                alt.Chart(cv)
                .transform_stack(stack=kS, as_=["s0", "s1"], groupby=[kC], sort=[alt.SortField("order")])
                .transform_calculate(
                    mid="(datum.s0 + datum.s1) / 2", lab=f"datum['{kL}'] + ' ' + format(datum['{kS}'], '.0%')"
                )
                .transform_filter(f"datum['{kS}'] >= 0.06")
                .mark_text(color="black", fontSize=12)
                .encode(y=alt.Y(f"{kC}:N", sort=ysort), x="mid:Q", text="lab:N")
            )
            st.altair_chart((bars + text).properties(height=56 * len(conds)), width="stretch")
            st.caption(
                t(
                    f"标签来源：光照 / 桌面 / 杂物 = {TOOL[tool]}；视角 / 远近 = 元数据",
                    f"Labels: lighting / table / clutter = {TOOL[tool]}; viewpoint / reach = metadata",
                )
            )
    st.info(
        t(
            "任务数量看起来都够，但条件分布并不均匀。哪些「任务 × 条件」组合几乎没有数据？→ ②",
            "Task counts look fine, but conditions are uneven. Which task × condition combinations have almost no data? → ②",
        )
    )

# ---------------- ② gaps ----------------
with t2:
    if G.empty:
        st.warning(t("这个数据集没有可用的标签", "No usable labels for this dataset"))
    else:
        big = G.groupby("task")["task_n"].first()
        big = big[big >= min_n].sort_values(ascending=False).index.tolist()
        cg = G[G.gap & G.task.isin(big)].sort_values("ratio")
        st.markdown(
            t(f"#### {ds_name(ds)}：找到 {len(cg)} 个候选缺口", f"#### {ds_name(ds)}: {len(cg)} candidate gaps")
        )
        if len(cg):
            for i in range(0, len(cg), 4):
                for (_, r), col in zip(cg.iloc[i : i + 4].iterrows(), st.columns(4)):
                    with col.container(border=True):
                        st.markdown(f"**{r.task} × {COND[r.condition]}: {LV.get(r.level, r.level)}**")
                        st.markdown(
                            t(
                                f"实际 **{r.observed}** 个 / 应有约 **{r.expected:.0f}** 个",
                                f"observed **{r.observed}** / expected about **{r.expected:.0f}**",
                            )
                        )
                        st.markdown(
                            f"<span style='color:{CAT_COLOR.get(r.category, '#888')};font-weight:600'>"
                            f"{CATN.get(r.category, '')}</span>",
                            unsafe_allow_html=True,
                        )
            st.caption(t("详细原因和示例片段见 ③", "Cause and example clips in ③"))
        st.divider()
        cond = st.radio(
            t("看哪个条件的完整矩阵", "Full matrix for which condition"), conds, format_func=COND.get, horizontal=True
        )
        st.caption(
            t("标签来源：", "Labels: ") + f"**{TOOL['objective' if cond in GEOM else tool]}** · {badge(cond, tool)}"
        )
        g = G[(G.condition == cond) & G.task.isin(big)].copy()
        kL = t("档位", "Level")
        order = [LV[o] for o in LV_ORDER[cond] if o in set(g.level)]
        g[kL] = g["level"].map(LV)
        g["frac"] = g["ratio"].clip(upper=1).where(g["expected"] >= MIN_E)
        g["txt"] = g.apply(lambda r: f"{r.observed} / {r.expected:.0f}" if r.gap else f"{r.observed}", axis=1)
        base = alt.Chart(g).encode(
            x=alt.X(f"{kL}:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, orient="top", labelFontSize=14)),
            y=alt.Y("task:N", sort=big, title=None, axis=alt.Axis(labelFontSize=13)),
        )
        heat = base.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.condition(
                "datum.expected >= 5",
                alt.Color(
                    "frac:Q",
                    scale=alt.Scale(domain=[0, 0.5, 1], range=["#a93226", "#f5b7b1", "#ffffff"], interpolate="rgb"),
                    legend=alt.Legend(title=t("实际 / 应有", "observed / expected"), format=".0%", orient="bottom"),
                ),
                alt.value("#d5d8dc"),
            ),
            tooltip=[
                alt.Tooltip("task", title=t("任务", "task")),
                kL,
                alt.Tooltip("observed", title=t("实际", "observed")),
                alt.Tooltip("expected", title=t("应有", "expected"), format=".1f"),
                alt.Tooltip("ratio", title=t("实际/应有", "observed/expected"), format=".0%"),
            ],
        )
        box = base.mark_rect(fill=None, stroke="black", strokeWidth=2.5).transform_filter("datum.gap")
        text = base.mark_text(fontSize=13).encode(
            text="txt:N", color=alt.condition("datum.gap", alt.value("white"), alt.value("#333"))
        )
        st.altair_chart((heat + box + text).properties(height=34 * len(big)), width="stretch")
        st.caption(
            t(
                "格子里是实际片段数；颜色越红 = 比按整体比例应有的少得多（白色 = 不少于应有）；"
                "灰色 = 应有不到 5 个，样本太少不做判断；黑框 = 候选缺口（显示 实际 / 应有）。",
                "Cells show observed clips; redder = far fewer than expected from overall shares (white = at least expected); "
                "grey = fewer than 5 expected, too few to judge; black box = candidate gap (shows observed / expected).",
            )
        )

# ---------------- ③ gap detail ----------------
with t3:
    cg = G[G.gap].sort_values("ratio") if not G.empty else G
    if cg.empty:
        st.info(
            t("这个数据集在当前工具下没有候选缺口。", "No candidate gaps for this dataset with the current labeler.")
        )
    else:
        lab = cg.apply(
            lambda r: f"{r.task} × {COND[r.condition]}: {LV.get(r.level, r.level)} ({CATN[r.category]})", axis=1
        )
        pick = st.selectbox(t("选一个缺口", "Pick a gap"), lab.tolist())
        r = cg.loc[lab[lab == pick].index[0]]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(t("实际 / 应有", "Observed / expected"), f"{r.observed} / {r.expected:.1f}")
        c2.metric(
            t("校正后 q 值", "Corrected q"),
            "—" if pd.isna(r.q) else (f"{r.q:.3f}" if r.q >= 0.001 else "< 0.001"),
            help=t("< 0.05 说明不是碰巧", "< 0.05 means unlikely to be chance"),
        )
        c3.metric(
            t("按地点调整后 实际/应有", "Site-adjusted observed/expected"),
            f"{r.ratio_site:.0%}",
            help=t("考虑这个任务来自哪些采集地点之后", "after accounting for which sites this task comes from"),
        )
        c4.markdown(
            f"<div style='background:{CAT_COLOR[r.category]};color:white;padding:14px;border-radius:8px;"
            f"text-align:center;font-size:20px'>{CATN[r.category]}</div>",
            unsafe_allow_html=True,
        )
        lvl = LV.get(r.level, r.level)
        col = col_of(r.condition, tool)
        share_site = C[C[col].notna()].groupby("site")[col].apply(lambda s: (s == r.level).mean())
        if r.category == IT:
            reason, sug = TASK_INHERENT[(r.condition, r.level, r.task)], t("不需要补采", "No need to collect")
        elif r.category == NE:
            reason = t(f"校正多重比较后不显著（q = {r.q:.3f}）", f"Not significant after correction (q = {r.q:.3f})")
            sug = t("暂不处理，数据更多时再看", "Leave for now; check again with more data")
        elif r.category == SC:
            top = ", ".join(x.rsplit(" ", 1)[0] for x in r.sites.split(", ")[:2])
            reason = t(
                f"「{r.task}」的片段主要来自 {top}，这些地点很少出现「{lvl}」；按地点调整后为应有的 {r.ratio_site:.0%}，地点基本能解释",
                f"“{r.task}” clips come mostly from {top}, where “{lvl}” is rare; site-adjusted it is "
                f"{r.ratio_site:.0%} of expected, so the site largely explains it",
            )
            sug = t(
                f"去「{lvl}」比例最高的地点（{share_site.idxmax()}，{share_site.max():.0%}）补采「{r.task}」类任务",
                f"Collect “{r.task}” tasks at the site where “{lvl}” is most common ({share_site.idxmax()}, "
                f"{share_site.max():.0%})",
            )
        else:
            reason = t(
                f"按采集地点调整后仍只有应有的 {r.ratio_site:.0%}，各地点都缺这种组合",
                f"Still only {r.ratio_site:.0%} of expected after adjusting for site: every site lacks this combination",
            )
            sug = t(
                f"在现有地点专门补采「{r.task} × {lvl}」",
                f"Collect “{r.task} × {lvl}” on purpose, or add data from other sites",
            )
        st.markdown(t("**原因**：", "**Why**: ") + reason)
        st.markdown(t("**建议**：", "**What to do**: ") + sug)
        st.caption(CAT_HELP[r.category])
        left, right = st.columns(2)
        kS, kN, kF = t("地点", "Site"), t("片段数", "Clips"), t("占比", "Share")
        sb = pd.DataFrame([x.rsplit(" ", 1) for x in r.sites.split(", ")], columns=[kS, kN]).astype({kN: int})
        left.markdown(t(f"**「{r.task}」的片段来自哪些地点**", f"**Where the “{r.task}” clips come from**"))
        left.altair_chart(
            alt.Chart(sb)
            .mark_bar(size=20, color="#5d6d7e")
            .encode(
                x=f"{kN}:Q",
                y=alt.Y(f"{kS}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200, labelFontSize=13)),
                tooltip=[kS, kN],
            )
            .properties(height=max(150, 34 * len(sb))),
            width="stretch",
        )
        ss = share_site.rename_axis(kS).reset_index(name=kF)
        right.markdown(
            t(f"**各地点的片段里「{lvl}」的占比**（全部任务）", f"**Share of “{lvl}” at each site** (all tasks)")
        )
        right.altair_chart(
            alt.Chart(ss)
            .mark_bar(size=20, color="#ca6f1e")
            .encode(
                x=alt.X(f"{kF}:Q", axis=alt.Axis(format="%")),
                y=alt.Y(f"{kS}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200, labelFontSize=13)),
                tooltip=[kS, alt.Tooltip(f"{kF}:Q", format=".0%")],
            )
            .properties(height=max(150, 34 * len(ss))),
            width="stretch",
        )
        tk = C[C["task_group"] == r.task]
        hit, other = tk[tk[col] == r.level], tk[tk[col] != r.level]
        st.markdown(
            t(
                f"**落在这一格的片段**（{len(hit)} 个；每行一个片段的 4 帧，按时间顺序）",
                f"**Clips in this cell** ({len(hit)}; each row is one clip, 4 frames in time order)",
            )
        )
        for ep in hit["episode_index"].head(3):
            show_frames(ep)
        st.markdown(
            t(
                "**同一任务的其他片段**（随机 3 个，对比用）",
                "**Other clips of the same task** (3 random, for comparison)",
            )
        )
        for ep in other.sample(min(3, len(other)), random_state=0)["episode_index"]:
            show_frames(ep)

# ---------------- ④ dataset comparison ----------------
with t4:
    if len(DS) < 2:
        st.info(t("只有一个数据集，无法对比。", "Only one dataset; nothing to compare."))
    else:
        a, b = st.columns(2)
        A_id = a.selectbox(t("数据集 A", "Dataset A"), DS, index=0, format_func=ds_name, key="cmpA")
        B_id = b.selectbox(t("数据集 B", "Dataset B"), DS, index=1, format_func=ds_name, key="cmpB")
        CA, CB = CLIPS[CLIPS.batch == A_id], CLIPS[CLIPS.batch == B_id]
        nAB = t("A + B 合并", "A + B merged")
        kD = t("数据集", "Dataset")
        m = st.columns(4)
        m[0].metric(t("片段 A / B", "Clips A / B"), f"{len(CA):,} / {len(CB):,}")
        m[1].metric(t("采集地点 A / B", "Sites A / B"), f"{CA.site.nunique()} / {CB.site.nunique()}")
        m[2].metric(t("共同的采集地点", "Shared sites"), len(set(CA.site) & set(CB.site)))
        m[3].metric(
            t("任务大类 A / B", "Task families A / B"), f"{CA.task_group.nunique()} / {CB.task_group.nunique()}"
        )

        st.markdown(
            t("#### 1. 任务构成（各任务占本数据集的比例）", "#### 1. Task mix (share of each task within its dataset)")
        )
        kT, kS = t("任务", "Task"), t("占比", "Share")
        tt = pd.concat(
            [
                CA.task_group.value_counts(normalize=True).rename("A"),
                CB.task_group.value_counts(normalize=True).rename("B"),
            ],
            axis=1,
        ).fillna(0)
        tt = tt[tt.max(axis=1) >= 0.01].sort_values("A", ascending=False)
        tl = tt.reset_index(names=kT).melt(kT, var_name=kD, value_name=kS)
        st.altair_chart(
            alt.Chart(tl)
            .mark_bar()
            .encode(
                y=alt.Y(f"{kT}:N", sort=tt.index.tolist(), title=None, axis=alt.Axis(labelFontSize=13)),
                yOffset=f"{kD}:N",
                x=alt.X(f"{kS}:Q", axis=alt.Axis(format="%"), title=None),
                color=alt.Color(f"{kD}:N", scale=AB_COLORS, legend=alt.Legend(orient="top", title=None)),
                tooltip=[kT, kD, alt.Tooltip(f"{kS}:Q", format=".1%")],
            )
            .properties(height=34 * len(tt)),
            width="stretch",
        )

        st.markdown(t("#### 2. 条件覆盖（各档位占比）", "#### 2. Condition coverage (share of each level)"))
        kC, kL = t("条件", "Condition"), t("档位", "Level")
        ccs = [
            c
            for c in COND
            if col_of(c, tool) in CLIPS and CA[col_of(c, tool)].notna().any() and CB[col_of(c, tool)].notna().any()
        ]
        rows = []
        for c in ccs:
            for nm, X in (("A", CA), ("B", CB)):
                s = X[col_of(c, tool)].value_counts(normalize=True)
                for lvl in LV_ORDER[c]:
                    rows.append({kC: COND[c], kL: LV[lvl], kD: nm, kS: float(s.get(lvl, 0.0))})
        cc = pd.DataFrame(rows)
        if len(cc):
            for c, col in zip(ccs, st.columns(len(ccs))):
                sub = cc[cc[kC] == COND[c]]
                col.markdown(f"**{COND[c]}**")
                col.altair_chart(
                    alt.Chart(sub)
                    .mark_bar()
                    .encode(
                        x=alt.X(
                            f"{kL}:N",
                            sort=[LV[lv] for lv in LV_ORDER[c]],
                            title=None,
                            axis=alt.Axis(labelAngle=0, labelFontSize=13),
                        ),
                        xOffset=f"{kD}:N",
                        y=alt.Y(f"{kS}:Q", axis=alt.Axis(format="%"), title=None, scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color(f"{kD}:N", scale=AB_COLORS, legend=alt.Legend(orient="top", title=None)),
                        tooltip=[kL, kD, alt.Tooltip(f"{kS}:Q", format=".0%")],
                    )
                    .properties(height=220),
                    width="stretch",
                )
        miss = [
            COND[c]
            for c in COND
            if col_of(c, tool) in CLIPS and CA[col_of(c, tool)].notna().any() and not CB[col_of(c, tool)].notna().any()
        ]
        if miss:
            st.caption(t("B 没有的条件（缺元数据）：", "Conditions B lacks (no metadata): ") + ", ".join(miss))

        st.markdown(t("#### 3. 缺口对比：分开看 vs 合并起来看", "#### 3. Gaps: each dataset alone vs. merged"))
        GA, GB, GAB = gaps((A_id,), tool), gaps((B_id,), tool), gaps((A_id, B_id), tool)
        keys = lambda X: {(r.condition, r.level, r.task) for r in X[X.gap].itertuples()} if len(X) else set()  # noqa: E731
        kA, kB, kAB = keys(GA), keys(GB), keys(GAB)
        m = st.columns(4)
        m[0].metric(t("A 的缺口", "Gaps in A"), len(kA))
        m[1].metric(t("B 的缺口", "Gaps in B"), len(kB))
        m[2].metric(t("两边都缺", "Missing in both"), len(kA & kB))
        m[3].metric(t("合并后仍缺", "Still missing when merged"), len(kAB))
        allk = sorted(kA | kB | kAB)
        if allk:

            def look(X, k):
                if X.empty:
                    return "—"
                r = X[(X.condition == k[0]) & (X.level == k[1]) & (X.task == k[2])]
                if r.empty:
                    return t("无数据", "no data")
                r = r.iloc[0]
                return f"{r.observed} / {r.expected:.0f}" + ("  ⚠" if r.gap else "")

            kTC, kV = t("任务 × 条件", "Task × condition"), t("结论", "Verdict")
            tab = pd.DataFrame(
                [
                    {
                        kTC: f"{k[2]} × {COND[k[0]]}: {LV.get(k[1], k[1])}",
                        t("A（实际 / 应有）", "A (observed / expected)"): look(GA, k),
                        t("B（实际 / 应有）", "B (observed / expected)"): look(GB, k),
                        nAB: look(GAB, k),
                        kV: (
                            t("B 没有这个条件", "B has no such condition")
                            if not CB[col_of(k[0], tool)].notna().any()
                            else t("合并后仍缺", "Still missing")
                            if k in kAB
                            else t("合并后补上了", "Filled by merging")
                        ),
                    }
                    for k in allk
                ]
            )
            st.dataframe(tab, hide_index=True, width="stretch")
            st.caption(
                t(
                    "⚠ = 在该数据集里是候选缺口。“合并后补上了” = 另一个数据集正好有这种组合，两边合起来就不缺了。",
                    "⚠ = candidate gap in that dataset. “Filled by merging” = the other dataset has this combination, "
                    "so together nothing is missing.",
                )
            )

        st.markdown(
            t(
                "#### 4. 覆盖率：能判断的「任务 × 条件」组合里，不缺数据的比例",
                "#### 4. Coverage: share of testable task × condition combinations with no gap",
            )
        )
        kR = t("比例", "Covered")
        rows = []
        for nm, X in (("A", GA), ("B", GB), (nAB, GAB)):
            if X.empty:
                continue
            for c in COND:
                g = X[(X.condition == c) & (X.expected >= MIN_E)]
                if len(g):
                    rows.append(
                        {
                            kD: nm,
                            kC: COND[c],
                            kR: t(
                                f"{1 - g.gap.mean():.0%}（{len(g)} 个组合）",
                                f"{1 - g.gap.mean():.0%} ({len(g)} combinations)",
                            ),
                        }
                    )
        cv = pd.DataFrame(rows)
        if len(cv):
            st.dataframe(
                cv.pivot_table(index=kC, columns=kD, values=kR, aggfunc="first")
                .reindex(
                    index=[COND[c] for c in COND if COND[c] in set(cv[kC])],
                    columns=[x for x in ["A", "B", nAB] if x in set(cv[kD])],
                )
                .fillna("—"),
                width="stretch",
            )
        st.caption(f"A = {ds_name(A_id)}; B = {ds_name(B_id)}")

# ---------------- ⑤ tool reliability ----------------
with t5:
    A = D["acc"]
    if A is not None:
        st.markdown(
            t(
                "#### 人工抽查（300 个片段）：每个条件该用哪种工具",
                "#### Human check (300 clips): which tool to trust for each condition",
            )
        )
        kTool, kC = t("工具", "Tool"), t("条件", "Condition")
        a = A[A["method"].isin(list(TOOL))].copy()
        a[kTool] = a["method"].map(TOOL)
        a["shown"] = a.apply(
            lambda r: (
                note(r["note"])
                if isinstance(r.get("note"), str) and r["note"]
                else f"{r.kappa:.2f} ({r.kappa_lo:.2f}–{r.kappa_hi:.2f})"
            ),
            axis=1,
        )
        piv = a[a["field"].isin(COND)].pivot_table(index="field", columns=kTool, values="shown", aggfunc="first")
        piv = piv.reindex(
            index=[c for c in COND if c in piv.index], columns=[TOOL[x] for x in TOOL if TOOL[x] in piv.columns]
        ).fillna("—")
        piv.index = piv.index.map(COND)
        piv.index.name = kC
        st.dataframe(piv, width="stretch")
        st.caption(
            t(
                "数字为 kappa（括号内 95% 区间）：≥ 0.6 高，0.4–0.6 中，< 0.4 低。"
                "结论：桌面、杂物用 VLM；视角、远近用元数据；CLIP 都不行。",
                "Numbers are kappa (95% interval): ≥ 0.6 high, 0.4–0.6 medium, < 0.4 low. "
                "Takeaway: VLM for table and clutter; metadata for viewpoint and reach; CLIP for neither.",
            )
        )
    if D["cost"] is not None:
        st.markdown(t("#### 成本", "#### Cost"))
        cst = D["cost"].assign(
            **{t("工具", "Tool"): lambda d: d["method"].map(TOOL), "note": lambda d: d["note"].map(note)}
        )
        st.dataframe(
            cst[[t("工具", "Tool"), "gpus", "sec_per_clip", "gpu_h_per_video_h", "note"]].rename(
                columns={
                    "gpus": t("GPU 数", "GPUs"),
                    "sec_per_clip": t("秒 / 片段", "Seconds / clip"),
                    "gpu_h_per_video_h": t("GPU 小时 / 每小时视频", "GPU hours / hour of video"),
                    "note": t("说明", "Note"),
                }
            ),
            hide_index=True,
            width="stretch",
        )
    if D["agree"] is not None:
        st.markdown(
            t(
                "#### 换到另一个数据集，各工具和 32B 还一致吗（kappa）",
                "#### On the other dataset, does each tool still agree with 32B? (kappa)",
            )
        )
        ag = D["agree"].copy()
        ag = ag[ag["method"].isin(["lora_4b", "clip_centered"]) & ag["field"].isin(COND)]
        kTool, kC, kD = t("工具", "Tool"), t("条件", "Condition"), t("数据集", "Dataset")
        ag[kTool], ag[kC], ag[kD] = ag["method"].map(TOOL), ag["field"].map(COND), ag["batch"].map(ds_name)
        st.dataframe(ag.pivot_table(index=[kTool, kC], columns=kD, values="kappa").round(2), width="stretch")

# ---------------- ⑥ clip browser ----------------
with t6:
    ALL = t("全部", "All")
    c1, c2, c3 = st.columns(3)
    tg = c1.selectbox(t("任务", "Task"), [ALL] + C["task_group"].value_counts().index.tolist())
    fc = c2.selectbox(t("条件", "Condition"), conds, format_func=COND.get)
    lv = c3.selectbox(t("档位", "Level"), [ALL] + LV_ORDER.get(fc, []), format_func=lambda x: LV.get(x, x))
    only_h = st.checkbox(t("只看有人工标注的片段", "Only clips with human labels"))
    F = C if tg == ALL else C[C["task_group"] == tg]
    if lv != ALL:
        F = F[F[col_of(fc, tool)] == lv]
    if only_h:
        F = F[F["in_human300"]]
    st.caption(t(f"{len(F)} 个片段，显示前 8 个", f"{len(F)} clips, showing the first 8"))
    H = D["human"].set_index("episode_index") if D["human"] is not None else None
    for _, r in F.head(8).iterrows():
        st.markdown(f"**#{int(r.episode_index)}** · {r.task_group} · {r.site} · _{r.instruction}_")
        show_frames(r.episode_index)
        lab = {
            COND[c]: {
                TOOL[x]: LV.get(r.get(f"{x}__{c}"), "—")
                for x in TOOL
                if f"{x}__{c}" in r.index and (x == "objective") == (c in GEOM)
            }
            for c in conds
        }
        tab = pd.DataFrame(lab)
        if H is not None and r.episode_index in H.index:
            tab.loc[t("人工标注", "Human label")] = [
                LV.get(H.loc[r.episode_index].get(c), "—") if c in H.columns else "—" for c in conds
            ]
        st.dataframe(tab, width="stretch")
        st.divider()
