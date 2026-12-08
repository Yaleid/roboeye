"""LoRA 蒸馏的训练数据: 用 32B (teacher) 的标签, 教 4B (student) 输出同样的 JSON。
两类样本, 和最终标注流程一致:
  M (主字段): 4 帧 + prompt v1 (label_prompt_v1.make_prompt(4))  -> 32B v1 4 帧的 JSON
  L (光照):   第 1 帧 + 光照 prompt L2 (prompt_variants.VARIANTS["L2"]) -> 32B L2 的 JSON (先观察, 再判断)
划分 (默认按场景, 对应 proposal 里的"按场景划分训练集和测试集"):
  - human300 的 300 个片段完全不参与训练 (它们是最终测试集)
  - 场景 = 采集地点 + 相机位置 (取整到 2cm), 和 make_devset.py 一样; 3250 个片段约 432 个场景
  - 随机留出约 15% 的场景作验证集 (同一场景的片段要么全在训练、要么全在验证)。
    "太暗" 几乎都在 403 Fairmont, 所以含 teacher 判为太暗片段的场景单独抽 15%, 保证验证集里也有太暗样本
  - --split site --holdout KAIST: 改为留出整个采集地点 (旧做法)
只用 teacher 输出合法的样本。输出 ms-swift 的标准格式 (messages + images, 每张图在文本里用 <image> 占位)。
输出: data/lora/train.jsonl, val.jsonl (训练用), train_meta / val_meta.parquet (每行对应的片段和样本类型), split.parquet
用法: python scripts/make_lora_data.py [--holdout KAIST] [--oversample-dark 1]
隐藏场景实验 (本文件): --hide-h300-frac 0.5 --out-dir data/lora_h
  human300 所在场景随机挑一半, 这些场景的所有片段都不进训练和验证 (split=hidden),
  这样约一半 human300 片段的场景是模型完全没见过的, 用来检验"换个新场景还准不准"。"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_prompt_v1 import FRAME_SETS, make_prompt  # noqa: E402
from prompt_variants import VARIANTS  # noqa: E402

RE = os.environ["RE"]
ap = argparse.ArgumentParser()
ap.add_argument("--split", default="scene", choices=["scene", "site"])
ap.add_argument("--val-frac", type=float, default=0.15, help="按场景划分时, 验证集占场景的比例")
ap.add_argument("--holdout", default="KAIST", help="--split site 时留作验证的采集地点")
ap.add_argument("--oversample-dark", type=int, default=1, help="teacher 判为 too_dark 的光照样本重复几次 (1 = 不重复)")
ap.add_argument("--teacher", default="Qwen3-VL-32B-Instruct-FP8")
ap.add_argument("--val-max", type=int, default=200, help="验证集最多保留几行 (训练中算验证 loss 用, 太多会拖慢训练)")
ap.add_argument("--hide-h300-frac", type=float, default=0.0, help="human300 所在场景中随机隐藏的比例")
ap.add_argument("--out-dir", default="data/lora", help="输出目录 (相对 $RE)")
args = ap.parse_args()
OUT = f"{RE}/{args.out_dir}"

def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["valid"] and r["parsed"]:
            out[r["episode_index"]] = r["parsed"]
    return out


main_lab = load(f"{RE}/results/labels/v1/{args.teacher}__f4.jsonl")
light_lab = load(f"{RE}/results/variants/{args.teacher}/L2.jsonl")
print(f"teacher 合法输出: 主字段 {len(main_lab)} / 光照 {len(light_lab)}")

man = pd.read_parquet(f"{RE}/data/manifest.parquet")[["episode_index", "subset"]]
obj = pd.read_parquet(f"{RE}/data/objective_v2.parquet")[["episode_index", "cam_x", "cam_y", "cam_z"]]
man = man.merge(obj, on="episode_index", how="left")
man["scene"] = man["subset"].astype(str) + "|" + (man[["cam_x", "cam_y", "cam_z"]] / 0.02).round().astype("Int64") \
    .astype(str).agg(",".join, axis=1)
man["dark"] = man["episode_index"].map(lambda e: light_lab.get(e, {}).get("lighting") == "too_dark")
h300 = set(pd.read_parquet(f"{RE}/data/human300_ids.parquet")["episode_index"].astype(int))
man["split"] = "train"
hidden_scenes = set()
if args.hide_h300_frac > 0:
    hs = man.loc[man["episode_index"].isin(h300), "scene"].drop_duplicates()
    hidden_scenes = set(hs.sample(frac=args.hide_h300_frac, random_state=1))
    man.loc[man["scene"].isin(hidden_scenes), "split"] = "hidden"
    print(f"隐藏 human300 场景: {len(hidden_scenes)} / {len(hs)} 个, 涉及片段 {int(man['scene'].isin(hidden_scenes).sum())} 个")
if args.split == "site":
    man.loc[man["subset"] == args.holdout, "split"] = "val"
else:
    sc = man[~man["episode_index"].isin(h300) & ~man["scene"].isin(hidden_scenes)].groupby("scene")["dark"].any()
    val_scenes = []
    for has_dark in (True, False):  # 有太暗的场景和其他场景分别抽, 保证验证集里两类都有
        pool = sc[sc == has_dark].index.to_series()
        val_scenes += pool.sample(frac=args.val_frac, random_state=0).tolist()
    man.loc[man["scene"].isin(val_scenes), "split"] = "val"
    print(f"场景: {man['scene'].nunique()} 个, 验证集 {len(val_scenes)} 个")
man.loc[man["episode_index"].isin(h300), "split"] = "test_human300"
# human300 的片段, 它的场景有没有出现在训练集里 (报告时分开算)
train_scenes = set(man.loc[man["split"] == "train", "scene"])
man["scene_in_train"] = man["scene"].isin(train_scenes)
os.makedirs(OUT, exist_ok=True)
man[["episode_index", "subset", "scene", "split", "scene_in_train"]].to_parquet(f"{OUT}/split.parquet", index=False)
print(man.groupby(["split", "subset"]).size().unstack(fill_value=0).to_string())
print("teacher 判为太暗:", man.groupby("split")["dark"].sum().to_dict())
h = man[man["split"] == "test_human300"]
print(f"human300 中场景在训练集出现过的: {int(h['scene_in_train'].sum())} / {len(h)}")

M_PROMPT, M_SLOTS = make_prompt(4), FRAME_SETS[4]
L = VARIANTS["L2"]


def frame(e, k):
    return f"{RE}/data/frames/{e:06d}/{k}.jpg"


def sample(e, slots, prompt, answer):
    return {"messages": [{"role": "user", "content": "<image>" * len(slots) + prompt},
                         {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}],
            "images": [frame(e, k) for k in slots]}


stats = {}
for split in ("train", "val"):
    eps = man.loc[man["split"] == split, "episode_index"].astype(int).tolist()
    rows, n_m, n_l, n_dark = [], 0, 0, 0
    for e in eps:
        if e in main_lab:
            rows.append((sample(e, M_SLOTS, M_PROMPT, main_lab[e]), {"episode_index": e, "kind": "main"}))
            n_m += 1
        if e in light_lab:
            s = (sample(e, L["frames"], L["prompt"], light_lab[e]), {"episode_index": e, "kind": "light"})
            dark = light_lab[e].get("lighting") == "too_dark"
            rep = args.oversample_dark if (dark and split == "train") else 1
            rows.extend([s] * rep)
            n_l += 1
            n_dark += dark
    if split == "val" and len(rows) > args.val_max:  # 随机取一部分, 两类样本都保留
        rows = pd.Series(range(len(rows))).sample(args.val_max, random_state=0).sort_values().map(lambda i: rows[i]).tolist()
    # 训练文件只放 messages + images (ms-swift 的格式); 每行对应哪个片段、哪类样本另存一份
    with open(f"{OUT}/{split}.jsonl", "w") as f:
        for r, _ in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pd.DataFrame([m for _, m in rows]).to_parquet(f"{OUT}/{split}_meta.parquet", index=False)
    stats[split] = dict(clips=len(eps), main=n_m, light=n_l, light_too_dark=n_dark, rows=len(rows))
print(pd.DataFrame(stats).T.to_string())
r = json.loads(open(f"{OUT}/train.jsonl").readline())
print("\n示例 (第 1 行): 图片", len(r["images"]), "张 | prompt 开头:", r["messages"][0]["content"][:80].replace("\n", " "))
print("答案:", r["messages"][1]["content"][:200])
