"""在开发集上跑 prompt 变体 (prompt_variants.py)。模型只加载一次, 依次跑各个变体。
结果: results/variants/<模型>/<变体>.jsonl, 速度汇总 results/variants/<模型>/summary.jsonl; 中断后重跑会跳过已完成的。
用法: python scripts/run_variants.py --model Qwen/Qwen3-VL-8B-Instruct --variants E0,E4,E3,E1,E2,R0,R3,R1,R2
      加 --limit 8 只跑每个变体的前 8 个片段 (试跑, 写到 *_test.jsonl)。"""
import argparse
import base64
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_variants import VARIANTS  # noqa: E402

RE = os.environ["RE"]


def url(path):
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def messages(eps, v):
    ref_imgs = [{"type": "image_url", "image_url": {"url": url(f"{RE}/data/refs/{r}.jpg")}} for r in v["refs"]]
    out = []
    for e in eps:
        imgs = [{"type": "image_url", "image_url": {"url": url(f"{RE}/data/frames/{e:06d}/{k}.jpg")}} for k in v["frames"]]
        out.append([{"role": "user", "content": ref_imgs + imgs + [{"type": "text", "text": v["prompt"]}]}])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--ids", default=f"{RE}/data/dev_ids.parquet")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lora-path", default="", help="LoRA checkpoint 目录 (vLLM 直接加载, 不合并)")
    ap.add_argument("--lora-name", default="", help="和 --lora-path 一起用, 作为结果目录名")
    args = ap.parse_args()
    names = args.variants.split(",")

    import jsonschema
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    eps = pd.read_parquet(args.ids)["episode_index"].astype(int).tolist()
    if args.limit:
        eps = eps[:args.limit]
    slug = args.lora_name or args.model.split("/")[-1]
    out_dir = f"{RE}/results/variants/{slug}"
    os.makedirs(out_dir, exist_ok=True)
    n_img = max(len(VARIANTS[n]["frames"]) + len(VARIANTS[n]["refs"]) for n in names)
    t0 = time.time()
    lora_kw = dict(enable_lora=True, max_lora_rank=16) if args.lora_path else {}
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=8192, gpu_memory_utilization=0.85,
              limit_mm_per_prompt={"image": n_img}, seed=0, **lora_kw)
    lreq = None
    if args.lora_path:
        from vllm.lora.request import LoRARequest
        lreq = LoRARequest(args.lora_name or "student", 1, args.lora_path)
    print(f"{args.model} | 加载 {time.time() - t0:.0f}s | 变体 {names} | 片段 {len(eps)}", flush=True)

    for name in names:
        v = VARIANTS[name]
        out = f"{out_dir}/{name}{'_test' if args.limit else ''}.jsonl"
        done = {json.loads(x)["episode_index"] for x in open(out)} if os.path.exists(out) else set()
        todo = [e for e in eps if e not in done]
        print(f"\n== {name} ({v['field']}) | 帧 {v['frames']} | 参考图 {v['refs']} | 待跑 {len(todo)}", flush=True)
        if not todo:
            continue
        sp = SamplingParams(temperature=0, max_tokens=256,
                            structured_outputs=StructuredOutputsParams(json=v["schema"]))
        t1 = time.time()
        outs = llm.chat(messages(todo, v), sampling_params=sp, lora_request=lreq)
        gen = time.time() - t1
        n_ok = 0
        with open(out, "a") as f:
            for e, o in zip(todo, outs):
                raw = o.outputs[0].text
                try:
                    p = json.loads(raw)
                    jsonschema.validate(p, v["schema"])
                    ok = True
                except Exception:  # noqa: BLE001
                    p, ok = None, False
                n_ok += ok
                f.write(json.dumps({"episode_index": e, "variant": name, "valid": ok, "parsed": p, "raw": raw,
                                    "in_tokens": len(o.prompt_token_ids)}) + "\n")
        s = {"model": args.model, "variant": name, "n": len(todo), "valid": n_ok, "s_per_clip": round(gen / len(todo), 3),
             "test": bool(args.limit)}
        with open(f"{out_dir}/summary.jsonl", "a") as f:
            f.write(json.dumps(s) + "\n")
        print("SUMMARY", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
