"""全量标注: 用指定模型和当前 prompt 版本, 标注清单中的全部片段 (默认 data/manifest.parquet)。
- 分块推理, 每块写完立即落盘; 中断后重跑会跳过已完成的片段。
- 结果: results/labels/<prompt版本>/<模型>.jsonl; 速度汇总追加到同目录 summary.jsonl。
用法: python scripts/label_all.py --model Qwen/Qwen3-VL-32B-Instruct-FP8 --tp 2"""
import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_prompt import SCHEMA, VERSION  # noqa: E402
from run_pilot import build_messages  # noqa: E402

RE = os.environ["RE"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--ids", default=f"{RE}/data/manifest.parquet")
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args()

    import jsonschema
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    out_dir = f"{RE}/results/labels/{VERSION}"
    os.makedirs(out_dir, exist_ok=True)
    out = f"{out_dir}/{args.model.split('/')[-1]}.jsonl"
    done = set()
    if os.path.exists(out):
        done = {json.loads(x)["episode_index"] for x in open(out)}
    eps = [e for e in pd.read_parquet(args.ids)["episode_index"].astype(int).tolist() if e not in done]
    print(f"{args.model} | prompt {VERSION} | 已完成 {len(done)} | 待标注 {len(eps)} -> {out}", flush=True)
    if not eps:
        return

    t0 = time.time()
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=8192,
              gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 4}, seed=0)
    load_s = time.time() - t0
    sp = SamplingParams(temperature=0, max_tokens=1024, structured_outputs=StructuredOutputsParams(json=SCHEMA))
    gen_total, n_valid, n_done = 0.0, 0, 0
    for i in range(0, len(eps), args.chunk):
        part = eps[i:i + args.chunk]
        t1 = time.time()
        outs = llm.chat(build_messages(part), sampling_params=sp)
        gen_total += time.time() - t1
        with open(out, "a") as f:
            for e, o in zip(part, outs):
                raw = o.outputs[0].text
                try:
                    parsed = json.loads(raw)
                    jsonschema.validate(parsed, SCHEMA)
                    ok = True
                except Exception:  # noqa: BLE001
                    parsed, ok = None, False
                n_valid += ok
                f.write(json.dumps({"episode_index": e, "model": args.model, "prompt_version": VERSION,
                                    "valid": ok, "parsed": parsed, "raw": raw,
                                    "in_tokens": len(o.prompt_token_ids),
                                    "out_tokens": len(o.outputs[0].token_ids)}) + "\n")
        n_done += len(part)
        print(f"  {n_done}/{len(eps)} | {gen_total/n_done:.3f} s/clip | valid {n_valid}/{n_done}", flush=True)
    summ = {"model": args.model, "tp": args.tp, "prompt_version": VERSION, "n": n_done, "valid": n_valid,
            "load_s": round(load_s, 1), "gen_s": round(gen_total, 1),
            "s_per_clip": round(gen_total / n_done, 3), "gpu_s_per_clip": round(gen_total * args.tp / n_done, 3)}
    with open(f"{out_dir}/summary.jsonl", "a") as f:
        f.write(json.dumps(summ) + "\n")
    print("SUMMARY", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
