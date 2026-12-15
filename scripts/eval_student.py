"""学生模型 (LoRA) 和 teacher (32B) 的一致率, 按 LoRA 数据划分分开算 (data/lora/split.parquet):
  train = 训练用过的片段; val = 留出的场景 (训练时没见过); test_human300 = 测试集 (也没参与训练)。
对比: 4B 零样本 vs 4B LoRA (以及 8B 零样本作参照), 字段: 光照 (L2, 两档)、桌面外观、干扰物、放置、场景、outcome。
一致率越接近 1, 说明学生越像 teacher; 重点看 val 和 human300 (没训练过的片段)。
用法: python scripts/eval_student.py --lora Qwen3-VL-4B-lora-v1"""
import argparse
import json
import os

import numpy as np
import pandas as pd

RE = os.environ["RE"]
ap = argparse.ArgumentParser()
ap.add_argument("--lora", required=True)
args = ap.parse_args()
T = "Qwen3-VL-32B-Instruct-FP8"


def load(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if r.get("valid") and r.get("parsed"):
                out[r["episode_index"]] = r["parsed"]
    return out


def light2(x):
    return None if x is None else {"too_dark": "too_dark", "unclear": "unclear"}.get(x, "normal")


def system(name, light_name):
    main, l2 = load(f"{RE}/results/labels/v1/{name}__f4.jsonl"), load(f"{RE}/results/variants/{light_name}/L2.jsonl")
    return main, {e: light2(p.get("lighting")) for e, p in l2.items()}


SYS = {"teacher 32B": system(T, T), "4B 零样本": system("Qwen3-VL-4B-Instruct", "Qwen3-VL-4B-Instruct"),
       "4B LoRA": system(args.lora, args.lora), "8B 零样本": system("Qwen3-VL-8B-Instruct", "Qwen3-VL-8B-Instruct")}
split = pd.read_parquet(f"{RE}/data/lora/split.parquet").set_index("episode_index")["split"]
FIELDS = ["lighting", "table_appearance", "distractors", "target_placement", "scene_type", "outcome"]
tm, tl = SYS["teacher 32B"]
rows = []
for name in ("4B 零样本", "4B LoRA", "8B 零样本"):
    sm, sl = SYS[name]
    if not sm:
        continue
    for sp in ("train", "val", "test_human300"):
        eps = set(split[split == sp].index)
        r = {"system": name, "split": sp}
        for f in FIELDS:
            if f == "lighting":
                common = [e for e in eps if e in tl and e in sl]
                agree = [tl[e] == sl[e] for e in common]
            else:
                common = [e for e in eps if e in tm and e in sm]
                agree = [tm[e].get(f) == sm[e].get(f) for e in common]
            r[f] = round(float(np.mean(agree)), 3) if agree else np.nan
        r["n"] = len(common)
        rows.append(r)
t = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("== 与 teacher (32B) 的一致率 ==")
print(t.to_string(index=False))
os.makedirs(f"{RE}/results/lora", exist_ok=True)
t.to_csv(f"{RE}/results/lora/eval_student_{args.lora}.csv", index=False)
print(f"写入: results/lora/eval_student_{args.lora}.csv")
