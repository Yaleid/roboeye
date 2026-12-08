"""RoboEye demo: 找出机器人数据集里 "某个任务在某种条件下几乎没有数据" 的缺口。
运行: streamlit run demo/app.py   (数据在 demo/data/, 由 scripts/make_demo_data.py 导出)
只读取提前算好的文件, 不调用任何模型。"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="RoboEye", layout="wide")

TOOL = {"vlm_32b": "VLM 32B", "lora_4b": "LoRA 4B（蒸馏小模型）", "clip_centered": "CLIP", "objective": "元数据"}
COND = {"lighting": "光照", "table_appearance": "桌面外观", "distractors": "杂物", "elevation": "相机视角",
        "reach": "目标远近"}
LV = {"too_dark": "太暗", "normal": "正常", "plain_light": "素色浅", "plain_dark": "素色深",
      "textured_or_patterned": "有花纹", "few": "少", "some": "中", "many": "多", "low": "低", "typical": "一般",
      "high": "高", "near": "近", "middle": "中", "far": "远"}
LV_ORDER = {"lighting": ["too_dark", "normal"], "table_appearance": ["plain_light", "plain_dark", "textured_or_patterned"],
            "distractors": ["few", "some", "many"], "elevation": ["low", "typical", "high"], "reach": ["near", "middle", "far"]}
GEOM = ("elevation", "reach")
CAT_COLOR = {"真缺口": "#c0392b", "地点造成": "#d68910", "任务本身决定": "#7f8c8d", "证据不够": "#95a5a6"}
BATCH = {"original": "原 6 个地点", "new": "新 6 个地点"}


@st.cache_data
def load():
    def opt(name, reader):
        p = DATA / name
        return reader(p) if p.exists() else None
    return dict(clips=pd.read_parquet(DATA / "clips.parquet"), gaps=pd.read_csv(DATA / "gaps.csv"),
                explain=opt("gap_explain.csv", pd.read_csv), acc=opt("accuracy.csv", pd.read_csv),
                cost=opt("cost.csv", pd.read_csv), human=opt("human300.parquet", pd.read_parquet),
                agree=opt("agreement_new.csv", pd.read_csv), umap=opt("umap.parquet", pd.read_parquet))


D = load()
clips, gaps = D["clips"], D["gaps"]
batches = [b for b in ("original", "new") if b in set(clips["batch"])]

with st.sidebar:
    st.title("RoboEye")
    st.caption("机器人数据集的条件覆盖检查")
    batch = st.radio("数据批次", batches, format_func=BATCH.get) if len(batches) > 1 else batches[0]
    tool = st.radio("内容类条件的标签工具", ["vlm_32b", "lora_4b", "clip_centered"], format_func=TOOL.get,
                    help="光照、桌面外观、杂物用这里选的工具；相机视角、目标远近永远用元数据")
    min_n = st.slider("只显示片段数 ≥ 的任务", 5, 100, 30, 5)
    st.caption("缺口规则：期望 = 任务片段数 × 该档位整体占比；期望 ≥ 5 且 实际/期望 < 0.25")

C = clips[clips["batch"] == batch]
G = gaps[gaps["batch"] == batch]
conds = [c for c in COND if (c in GEOM and f"objective__{c}" in C and C[f"objective__{c}"].notna().any())
         or (c not in GEOM and f"{tool}__{c}" in C)]


def src_of(cond):
    return "objective" if cond in GEOM else tool


def kappa_badge(cond, method):
    A = D["acc"]
    if A is None:
        return ""
    r = A[(A["field"] == cond) & (A["method"] == method)]
    if r.empty:
        return ""
    r = r.iloc[0]
    if isinstance(r.get("note"), str) and r["note"]:
        return r["note"]
    k = r["kappa"]
    level = "高" if k >= 0.6 else ("中" if k >= 0.4 else "低")
    return f"人工抽查 kappa {k:.2f}（{level}）"


def frames(ep, n=4, width=None):
    cols = st.columns(n)
    for k, c in zip(range(n), cols):
        p = DATA / "thumbs" / f"{int(ep):06d}" / f"{k}.jpg"
        if p.exists():
            c.image(str(p), width="stretch")


t1, t2, t3, t4, t5, t6 = st.tabs(["① 只看任务", "② 缺口矩阵", "③ 缺口详情", "④ 工具对比", "⑤ 片段浏览", "⑥ 覆盖地图"])

# ---------- ① 只看任务 ----------
with t1:
    st.subheader(f"{BATCH[batch]}：{len(C)} 个片段，{C['task_group'].nunique()} 个任务大类")
    vc = C["task_group"].value_counts().rename_axis("任务").reset_index(name="片段数")
    st.altair_chart(alt.Chart(vc).mark_bar().encode(x=alt.X("片段数:Q"), y=alt.Y("任务:N", sort="-x"),
                    tooltip=["任务", "片段数"]).properties(height=28 * len(vc)), width="stretch")
    st.info("只按任务统计：每个任务都有不少数据，看起来“够了”。但这些数据是在什么条件下采的？→ ②")
    with st.expander("展开某个任务大类，看细任务"):
        tg = st.selectbox("任务大类", vc["任务"])
        st.dataframe(C[C["task_group"] == tg]["task_fine"].value_counts().head(30).rename("片段数"))

# ---------- ② 缺口矩阵 ----------
with t2:
    cond = st.radio("条件", conds, format_func=COND.get, horizontal=True)
    src = src_of(cond)
    st.caption(f"标签来源：**{TOOL[src]}** · {kappa_badge(cond, src)}")
    g = G[(G["condition"] == cond) & (G["source"] == src) & (G["task_n"] >= min_n)].copy()
    if g.empty:
        st.warning("这个组合没有数据")
    else:
        order = LV_ORDER.get(cond, sorted(g["level"].unique()))
        g["档位"] = g["level"].map(LV)
        g["比值"] = g["ratio"].clip(upper=2)
        g["标记"] = g.apply(lambda r: f"{r.observed}" + (" ⚠" if r.candidate_gap else ""), axis=1)
        tasks = g.groupby("task")["task_n"].first().sort_values(ascending=False).index.tolist()
        base = alt.Chart(g).encode(x=alt.X("档位:N", sort=[LV[o] for o in order], title=None,
                                         axis=alt.Axis(labelAngle=0, orient="top", labelFontSize=13)),
                                   y=alt.Y("task:N", sort=tasks, title="任务"))
        heat = base.mark_rect().encode(
            color=alt.Color("比值:Q", scale=alt.Scale(scheme="redyellowgreen", domain=[0, 1, 2]),
                            title="实际/期望"),
            tooltip=[alt.Tooltip("task", title="任务"), alt.Tooltip("档位"), alt.Tooltip("observed", title="实际"),
                     alt.Tooltip("expected", title="期望"), alt.Tooltip("ratio", title="实际/期望"),
                     alt.Tooltip("candidate_gap", title="候选缺口")])
        text = base.mark_text(fontSize=13).encode(text="标记:N",
                                                   color=alt.condition("datum.candidate_gap", alt.value("white"), alt.value("black")))
        st.altair_chart((heat + text).properties(height=34 * len(tasks)), width="stretch")
        cg = g[g["candidate_gap"]].sort_values("ratio")
        st.markdown(f"**候选缺口 {len(cg)} 个**（⚠）——点 ③ 看原因")
        if len(cg):
            st.dataframe(cg[["task", "档位", "observed", "expected", "ratio"]].rename(
                columns={"task": "任务", "observed": "实际", "expected": "期望", "ratio": "实际/期望"}),
                hide_index=True, width="stretch")
        if src == "clip_centered":
            st.error("CLIP 标签：人工抽查显示它在桌面外观、杂物上接近瞎猜；光照上会把近一半片段判成太暗。"
                     "所以这里的缺口和 VLM 的几乎不重叠，而且不可信。")

# ---------- ③ 缺口详情 ----------
with t3:
    X = D["explain"]
    if X is None or batch != "original":
        st.info("缺口详情目前只有原 6 个地点、32B + 元数据的正式缺口。")
    if X is not None and batch == "original":
        X = X.assign(label=X.apply(lambda r: f"{r.task} × {COND[r.condition]}：{LV.get(r.level, r.level)}（{r.category}）", axis=1))
        pick = st.selectbox("选一个缺口", X["label"])
        r = X[X["label"] == pick].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("实际 / 期望", f"{int(r.observed)} / {r.expected:.1f}")
        c2.metric("校正后 q 值", f"{r.q:.3f}" if r.q >= 0.001 else "< 0.001", help="多重比较校正后的显著性；< 0.05 说明不是碰巧")
        c3.metric("按地点调整后 实际/期望", f"{r.ratio_site:.2f}", help="考虑这个任务来自哪些采集地点之后")
        c4.markdown(f"<div style='background:{CAT_COLOR.get(r.category, '#999')};color:white;padding:14px;"
                    f"border-radius:8px;text-align:center;font-size:20px'>{r.category}</div>", unsafe_allow_html=True)
        st.markdown(f"**原因**：{r.reason}")
        st.markdown(f"**建议**：{r.suggestion}")
        sb = pd.DataFrame([x.rsplit(" ", 1) for x in str(r.site_breakdown).split(", ")], columns=["地点", "片段数"])
        sb["片段数"] = sb["片段数"].astype(int)
        st.markdown(f"**「{r.task}」的片段来自哪些地点**")
        st.altair_chart(alt.Chart(sb).mark_bar(size=22).encode(
            x=alt.X("片段数:Q"), y=alt.Y("地点:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200, labelFontSize=13)),
            tooltip=["地点", "片段数"]).properties(height=max(160, 36 * len(sb))), width="stretch")
        col = f"{r.label_source}__{r.condition}"
        tk = C[C["task_group"] == r.task]
        hit, other = tk[tk[col] == r.level], tk[tk[col] != r.level]
        st.markdown(f"**落在这一格的片段**（{len(hit)} 个，每行 4 帧，按时间顺序）")
        for ep in hit["episode_index"].head(3):
            frames(ep)
        st.markdown(f"**同一任务的其他片段**（随机 3 个，对比用）")
        for ep in other.sample(min(3, len(other)), random_state=0)["episode_index"]:
            frames(ep)

# ---------- ④ 工具对比 ----------
with t4:
    A = D["acc"]
    if A is not None:
        st.subheader("人工抽查（300 个片段）：每个条件该用哪种工具")
        a = A[A["method"].isin(["vlm_32b", "lora_4b", "clip_centered", "objective"])].copy()
        a["工具"] = a["method"].map(TOOL)
        a["显示"] = a.apply(lambda r: r["note"] if isinstance(r.get("note"), str) and r["note"] else
                            f"{r.kappa:.2f}（{r.kappa_lo:.2f}–{r.kappa_hi:.2f}）", axis=1)
        piv = a[a["field"].isin(COND)].pivot_table(index="field", columns="工具", values="显示", aggfunc="first")
        piv = piv.reindex(index=[c for c in COND if c in piv.index],
                          columns=[TOOL[t] for t in ("vlm_32b", "lora_4b", "clip_centered", "objective") if TOOL[t] in piv.columns])
        piv.index = piv.index.map(COND)
        piv.index.name = "条件"
        piv = piv.fillna("—")
        st.dataframe(piv, width="stretch")
        st.caption("数字为 kappa（括号内 95% 区间，按场景重抽样）：≥ 0.6 高，0.4–0.6 中，< 0.4 低。"
                   "结论：桌面、杂物用 VLM；视角、远近用元数据；CLIP 都不行。")
    if D["cost"] is not None:
        st.subheader("成本")
        cst = D["cost"].assign(工具=lambda d: d["method"].map(TOOL))
        st.dataframe(cst[["工具", "gpus", "sec_per_clip", "gpu_h_per_video_h", "note"]].rename(columns={
            "gpus": "GPU 数", "sec_per_clip": "秒 / 片段", "gpu_h_per_video_h": "GPU 小时 / 每小时视频", "note": "说明"}),
            hide_index=True, width="stretch")
    st.subheader("不同工具找出的缺口有多少重合")
    rows = []
    for c in [c for c in conds if c not in GEOM]:
        s = {t: set(G[(G["condition"] == c) & (G["source"] == t) & G["candidate_gap"]][["task", "level"]]
                    .itertuples(index=False, name=None)) for t in ("vlm_32b", "lora_4b", "clip_centered")}
        for t in ("lora_4b", "clip_centered"):
            u = s[t] | s["vlm_32b"]
            rows.append({"条件": COND[c], "工具": TOOL[t], "它找到的缺口": len(s[t]), "32B 找到的": len(s["vlm_32b"]),
                         "重合": len(s[t] & s["vlm_32b"]), "重合度": round(len(s[t] & s["vlm_32b"]) / len(u), 2) if u else None})
    st.dataframe(pd.DataFrame(rows).fillna("—"), hide_index=True, width="stretch")
    st.caption("重合度 = 两个工具都报出的缺口 / 任一工具报出的缺口。LoRA 和 32B 基本一致；CLIP 和 32B 几乎不重合。")
    if D["agree"] is not None:
        st.subheader("新地点上，各工具和 32B 的一致程度（kappa）")
        ag = D["agree"]
        st.dataframe(ag.pivot_table(index=["method", "field"], columns="batch", values="kappa").round(2),
                     width="stretch")

# ---------- ⑤ 片段浏览 ----------
with t5:
    c1, c2, c3 = st.columns(3)
    tg = c1.selectbox("任务", ["全部"] + C["task_group"].value_counts().index.tolist())
    fc = c2.selectbox("按条件筛选", conds, format_func=COND.get)
    fcol = f"{src_of(fc)}__{fc}"
    lv = c3.selectbox("档位", ["全部"] + LV_ORDER.get(fc, []), format_func=lambda x: LV.get(x, x))
    only_h = st.checkbox("只看有人工标注的片段（human300）")
    F = C if tg == "全部" else C[C["task_group"] == tg]
    if lv != "全部":
        F = F[F[fcol] == lv]
    if only_h:
        F = F[F["in_human300"]]
    st.caption(f"{len(F)} 个片段，显示前 10 个")
    H = D["human"].set_index("episode_index") if D["human"] is not None else None
    for _, r in F.head(10).iterrows():
        st.markdown(f"**#{int(r.episode_index)}** · {r.task_group} · {r.site} · _{r.instruction}_")
        frames(r.episode_index)
        lab = {COND[c]: {TOOL[t]: LV.get(r.get(f"{t}__{c}"), "—") for t in TOOL if f"{t}__{c}" in r.index
                         and not (t == "objective" and c not in GEOM)} for c in conds}
        tab = pd.DataFrame(lab)
        if H is not None and r.episode_index in H.index:
            tab.loc["人工标注"] = [LV.get(H.loc[r.episode_index].get(c), "—") if c in H.columns else "—" for c in conds]
        st.dataframe(tab, width="stretch")
        st.divider()

# ---------- ⑥ 覆盖地图 ----------
with t6:
    U = D["umap"]
    if U is None or "umap_x" not in U:
        st.info("覆盖地图的数据还没有（CLIP 的 UMAP 坐标）。")
    else:
        M = U.merge(C, on="episode_index")
        color_by = st.radio("上色", ["site", "task_group"] + [f"{src_of(c)}__{c}" for c in conds],
                            format_func=lambda x: {"site": "采集地点", "task_group": "任务"}.get(x, COND.get(x.split("__")[-1], x)),
                            horizontal=True)
        st.altair_chart(alt.Chart(M).mark_circle(size=12, opacity=0.6).encode(
            x=alt.X("umap_x:Q", axis=None), y=alt.Y("umap_y:Q", axis=None), color=alt.Color(f"{color_by}:N"),
            tooltip=["episode_index", "site", "task_group"]).properties(height=550), width="stretch")
        st.caption("每个点是一个片段（CLIP 向量降到二维）。按采集地点上色时分得很开，按条件上色时混在一起："
                   "CLIP 主要按“在哪里拍的”分组，而不是我们关心的条件。")
