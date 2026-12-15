"""各方法的条件标签, 统一成一张表 (供 gap_matrix.py 和 removal_exp_v2.py 共用)。
每列名为 <方法>__<条件>; 条件和档位名统一为:
  lighting: too_dark / normal
  table_appearance: plain_light / plain_dark / textured_or_patterned
  distractors: few / some / many
  elevation: low / typical / high        reach: near / middle / far
方法:
  objective  客观量 (不依赖任何模型): 光照 = 中间区域亮度第 10 百分位 c_p10 处于全体最暗 10%
             (约一半是深色台面, 对所有方法一视同仁); 视角 = 俯仰角 <10° 低, >40° 高; 远近 = 抓取距离 <0.45m 近, >0.72m 远
  vlm_32b / vlm_4b / lora_4b  VLM: 主字段用 v1 4 帧, 光照用 L2 (glare 并入 normal); 视角、远近用 v1 里的 VLM 判断 (已知不可靠)
  clip_raw / clip_centered    CLIP 文字匹配 (Lingwei 06): 每个字段取最高分; centered = 每个条件先减去全体均值
unclear 一律当缺失。"""
import json
import os

import numpy as np
import pandas as pd

LIGHT = {"too_dark": "too_dark", "normal": "normal", "too_bright_or_glare": "normal"}
EL = {"low_level": "low", "oblique": "typical", "high_overhead": "high"}
RC = {"near_robot": "near", "middle": "middle", "far_reach": "far"}
CLIP_LV = {"common": "typical", "medium": "middle"}
CLIP_F = {"camera_elevation": "elevation", "target_reach": "reach"}
CONDS = ["lighting", "table_appearance", "distractors", "elevation", "reach"]


def _load(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if r.get("valid") and r.get("parsed"):
                out[r["episode_index"]] = r["parsed"]
    return out


def load_sources(RE, lora="Qwen3-VL-4B-lora-v1", ids=None, suffix=""):
    """返回 DataFrame (index = episode_index)。suffix='_cosmos' 时读新数据的结果 (没有客观量)。"""
    if ids is None:
        ids = pd.read_parquet(f"{RE}/data/manifest.parquet")["episode_index"].astype(int).tolist()
    T = pd.DataFrame(index=pd.Index(ids, name="episode_index"))
    if not suffix:
        obj = pd.read_parquet(f"{RE}/data/objective_v2.parquet").set_index("episode_index")
        thr = obj["c_p10"].quantile(0.10)
        o = obj.reindex(T.index)
        T["objective__lighting"] = np.where(o["c_p10"].isna(), None, np.where(o["c_p10"] <= thr, "too_dark", "normal"))
        T["objective__elevation"] = pd.cut(o["pitch_xyz"], [-np.inf, 10, 40, np.inf],
                                           labels=["low", "typical", "high"]).astype(object)
        T["objective__reach"] = pd.cut(o["reach_dist"], [-np.inf, 0.45, 0.72, np.inf],
                                       labels=["near", "middle", "far"]).astype(object)
        T.loc[o["reach_dist"].isna().to_numpy(), "objective__reach"] = None
    elif os.path.exists(f"{RE}/data/objective{suffix}.parquet"):  # 新数据: 只有视角、远近 (objective_cosmos.py)
        o = pd.read_parquet(f"{RE}/data/objective{suffix}.parquet").set_index("episode_index").reindex(T.index)
        T["objective__elevation"] = pd.cut(o["pitch_xyz"], [-np.inf, 10, 40, np.inf],
                                           labels=["low", "typical", "high"]).astype(object)
        T["objective__reach"] = pd.cut(o["reach_dist"], [-np.inf, 0.45, 0.72, np.inf],
                                       labels=["near", "middle", "far"]).astype(object)
        T.loc[o["reach_dist"].isna().to_numpy(), "objective__reach"] = None
        T.loc[o["pitch_xyz"].isna().to_numpy(), "objective__elevation"] = None
    for tag, main_n, l2_n in [("vlm_32b", "Qwen3-VL-32B-Instruct-FP8", "Qwen3-VL-32B-Instruct-FP8"),
                              ("vlm_4b", "Qwen3-VL-4B-Instruct", "Qwen3-VL-4B-Instruct"),
                              ("lora_4b", lora, lora)]:
        main = _load(f"{RE}/results/labels/v1/{main_n}{suffix}__f4.jsonl")
        l2 = _load(f"{RE}/results/variants/{l2_n}{suffix}/L2.jsonl")
        if not main:
            continue
        g = lambda e, k: main.get(e, {}).get(k)  # noqa: E731
        T[f"{tag}__lighting"] = [LIGHT.get(l2.get(e, {}).get("lighting")) for e in T.index]
        for f in ("table_appearance", "distractors"):
            T[f"{tag}__{f}"] = [g(e, f) if g(e, f) not in (None, "unclear") else None for e in T.index]
        T[f"{tag}__elevation"] = [EL.get(g(e, "camera_elevation")) for e in T.index]
        T[f"{tag}__reach"] = [RC.get(g(e, "target_reach")) for e in T.index]
    sp = f"{RE}/data/clip_text_scores{suffix}.parquet"
    if os.path.exists(sp):
        S = pd.read_parquet(sp).set_index("episode_index").reindex(T.index)
        groups = {}
        for c in S.columns:
            f, lv = c.split("__")
            groups.setdefault(f, []).append(lv)
        for f, lvs in groups.items():
            name = CLIP_F.get(f, f)
            if name not in CONDS:
                continue
            m = S[[f"{f}__{lv}" for lv in lvs]].to_numpy()
            ok = ~np.isnan(m).any(1)
            names = np.array([CLIP_LV.get(lv, lv) for lv in lvs], dtype=object)
            for tag, mm in (("clip_raw", m), ("clip_centered", m - np.nanmean(m, 0, keepdims=True))):
                col = np.full(len(m), None, dtype=object)
                col[ok] = names[mm[ok].argmax(1)]
                T[f"{tag}__{name}"] = col
    return T
