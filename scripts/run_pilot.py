"""第 3 步 pilot: 在约 60 个片段上比较多个 VLM 的条件标注。
不带参数运行时, 依次在独立子进程里跑 MODELS 中的每个模型 (一个模型崩溃不影响下一个);
带 --model 时只跑这一个模型。结果写到 results/pilot/<版本>/<模型>.jsonl 和 summary.jsonl。"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_prompt import PROMPT, SCHEMA, VERSION  # noqa: E402

MODELS = [  # (模型, 需要的 GPU 数)
    ("Qwen/Qwen3-VL-32B-Instruct-FP8", 2),
    ("Qwen/Qwen3-VL-8B-Instruct", 1),
    ("Qwen/Qwen3-VL-4B-Instruct", 1),
    ("Qwen/Qwen3-VL-2B-Instruct", 1),
    ("Qwen/Qwen2.5-VL-3B-Instruct", 1),
]
RE = os.environ["RE"]
PILOT_IDS = f"{RE}/data/pilot_ids.parquet"
OUT_DIR = f"{RE}/results/pilot/{VERSION}"


def select_pilot(n_main=8, n_fail=2, seed=0):
    """每个子集抽 n_main 条主样本 + n_fail 条失败样本 (只抽一次, 之后固定)。"""
    if os.path.exists(PILOT_IDS):
        return pd.read_parquet(PILOT_IDS)
    man = pd.read_parquet(f"{RE}/data/manifest.parquet")
    have = man["episode_index"].map(lambda e: os.path.exists(f"{RE}/data/frames/{int(e):06d}/3.jpg"))
    man = man[have]
    parts = []
    for _, g in man.groupby("subset"):
        parts.append(g[~g["no_task"]].sample(min(n_main, (~g["no_task"]).sum()), random_state=seed))
        f = g[g["no_task"]]
        if len(f):
            parts.append(f.sample(min(n_fail, len(f)), random_state=seed))
    ids = pd.concat(parts)[["episode_index", "subset", "no_task", "is_episode_successful",
                            "language_instruction"]].reset_index(drop=True)
    ids.to_parquet(PILOT_IDS, index=False)
    print(f"pilot 片段: {len(ids)} 条 (失败 {int(ids['no_task'].sum())}) -> {PILOT_IDS}")
    return ids


def data_url(path):
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def build_messages(eps):
    msgs = []
    for e in eps:
        content = [{"type": "image_url", "image_url": {"url": data_url(f"{RE}/data/frames/{e:06d}/{k}.jpg")}}
                   for k in range(4)]
        content.append({"type": "text", "text": PROMPT})
        msgs.append([{"role": "user", "content": content}])
    return msgs


def run_one(model, tp):
    import jsonschema
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    ids = select_pilot()
    eps = ids["episode_index"].astype(int).tolist()
    msgs = build_messages(eps)
    t0 = time.time()
    llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=8192, gpu_memory_utilization=0.85,
              limit_mm_per_prompt={"image": 4}, enforce_eager=True, seed=0)
    load_s = time.time() - t0
    sp = SamplingParams(temperature=0, max_tokens=1024,
                        structured_outputs=StructuredOutputsParams(json=SCHEMA))
    t1 = time.time()
    outs = llm.chat(msgs, sampling_params=sp)
    gen_s = time.time() - t1

    os.makedirs(OUT_DIR, exist_ok=True)
    slug = model.split("/")[-1]
    n_valid = 0
    with open(f"{OUT_DIR}/{slug}.jsonl", "w") as f:
        for e, o in zip(eps, outs):
            raw = o.outputs[0].text
            try:
                parsed = json.loads(raw)
                jsonschema.validate(parsed, SCHEMA)
                ok = True
            except Exception:  # noqa: BLE001
                parsed, ok = None, False
            n_valid += ok
            f.write(json.dumps({"episode_index": e, "model": model, "prompt_version": VERSION,
                                "valid": ok, "parsed": parsed, "raw": raw,
                                "out_tokens": len(o.outputs[0].token_ids)}) + "\n")
    summ = {"model": model, "tp": tp, "prompt_version": VERSION, "n": len(eps), "valid": n_valid,
            "load_s": round(load_s, 1), "gen_s": round(gen_s, 1),
            "s_per_clip": round(gen_s / len(eps), 3), "gpu_s_per_clip": round(gen_s * tp / len(eps), 3)}
    with open(f"{OUT_DIR}/summary.jsonl", "a") as f:
        f.write(json.dumps(summ) + "\n")
    print("SUMMARY", json.dumps(summ), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--tp", type=int, default=1)
    args = ap.parse_args()
    if args.model:
        run_one(args.model, args.tp)
        return
    import torch
    n_gpu = torch.cuda.device_count()
    select_pilot()
    print(f"GPUs: {n_gpu} | prompt {VERSION} | models: {[m for m, _ in MODELS]}", flush=True)
    for model, tp in MODELS:
        if tp > n_gpu:
            print(f"SKIP {model}: needs {tp} GPUs", flush=True)
            continue
        print(f"\n===== {model} (tp={tp})", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--model", model, "--tp", str(tp)])
        print(f"===== {model} exit={r.returncode} wall={time.time()-t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
