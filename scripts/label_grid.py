"""帧数实验 + 全量标注 (prompt v1)。一个模型只加载一次, 依次跑多个帧数配置。
- 每个配置的结果: results/labels/v1/<模型>__f<帧数>.jsonl; 速度汇总追加到 results/labels/v1/summary.jsonl。
- 分块推理, 每块写完立即落盘; 中断后重跑会跳过已完成的片段。
- 某个配置需要的帧不全 (例如 20/50/80% 还没抽), 就跳过缺帧的片段并打印数量, 不会报错退出。
用法:
  python scripts/label_grid.py --model Qwen/Qwen3-VL-32B-Instruct-FP8 --tp 2 --frames 4,2,1
  python scripts/label_grid.py --model Qwen/Qwen3-VL-8B-Instruct --frames 7 --limit 16   # 小规模试跑"""
import argparse
import base64
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_prompt_v1 import FRAME_SETS, SCHEMA, VERSION, make_prompt  # noqa: E402

RE = os.environ["RE"]


def data_url(path):
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def fpath(e, k):
    return f"{RE}/data/frames/{e:06d}/{k}.jpg"


def build_messages(eps, slots):
    prompt = make_prompt(len(slots))
    msgs = []
    for e in eps:
        content = [{"type": "image_url", "image_url": {"url": data_url(fpath(e, k))}} for k in slots]
        content.append({"type": "text", "text": prompt})
        msgs.append([{"role": "user", "content": content}])
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--frames", default="4", help="逗号分隔, 可选 " + ",".join(map(str, FRAME_SETS)))
    ap.add_argument("--ids", default=f"{RE}/data/manifest.parquet")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个片段 (试跑用, 结果写到 *_test.jsonl)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lora-path", default="", help="LoRA checkpoint 目录 (vLLM 直接加载, 不合并); 结果名用 --lora-name")
    ap.add_argument("--lora-name", default="", help="和 --lora-path 一起用, 作为结果文件名里的模型名")
    ap.add_argument("--suffix", default="", help="结果文件名后缀, 例如 _rerun1 (稳定性重复运行用, 不覆盖原结果)")
    args = ap.parse_args()
    configs = [int(x) for x in args.frames.split(",")]

    import jsonschema
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    out_dir = f"{RE}/results/labels/{VERSION}"
    os.makedirs(out_dir, exist_ok=True)
    all_eps = pd.read_parquet(args.ids)["episode_index"].astype(int).tolist()
    if args.limit:
        all_eps = all_eps[:args.limit]
    slug = args.lora_name or args.model.split("/")[-1]

    t0 = time.time()
    lora_kw = dict(enable_lora=True, max_lora_rank=16) if args.lora_path else {}
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=8192,
              gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": max(configs)}, seed=args.seed, **lora_kw)
    lreq = None
    if args.lora_path:
        from vllm.lora.request import LoRARequest
        lreq = LoRARequest(args.lora_name or "student", 1, args.lora_path)
    load_s = time.time() - t0
    sp = SamplingParams(temperature=0, max_tokens=1024, structured_outputs=StructuredOutputsParams(json=SCHEMA))
    print(f"{args.model} | prompt {VERSION} | 加载 {load_s:.0f}s | 配置 {configs}", flush=True)

    for n in configs:
        slots = FRAME_SETS[n]
        out = f"{out_dir}/{slug}__f{n}{args.suffix}{'_test' if args.limit else ''}.jsonl"
        done = {json.loads(x)["episode_index"] for x in open(out)} if os.path.exists(out) else set()
        have = [e for e in all_eps if all(os.path.exists(fpath(e, k)) for k in slots)]
        eps = [e for e in have if e not in done]
        print(f"\n== f{n} 槽位 {slots} | 已完成 {len(done)} | 缺帧跳过 {len(all_eps) - len(have)} | "
              f"待标注 {len(eps)} -> {out}", flush=True)
        if not eps:
            continue
        gen_total, n_valid, n_done, tok_in = 0.0, 0, 0, 0
        for i in range(0, len(eps), args.chunk):
            part = eps[i:i + args.chunk]
            t1 = time.time()
            outs = llm.chat(build_messages(part, slots), sampling_params=sp, lora_request=lreq)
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
                    tok_in += len(o.prompt_token_ids)
                    f.write(json.dumps({"episode_index": e, "model": args.model, "prompt_version": VERSION,
                                        "n_frames": n, "valid": ok, "parsed": parsed, "raw": raw,
                                        "in_tokens": len(o.prompt_token_ids),
                                        "out_tokens": len(o.outputs[0].token_ids)}) + "\n")
            n_done += len(part)
            print(f"  f{n} {n_done}/{len(eps)} | {gen_total / n_done:.3f} s/clip | valid {n_valid}/{n_done}",
                  flush=True)
        summ = {"model": args.model, "tp": args.tp, "prompt_version": VERSION, "n_frames": n, "n": n_done,
                "valid": n_valid, "load_s": round(load_s, 1), "gen_s": round(gen_total, 1),
                "s_per_clip": round(gen_total / n_done, 3), "gpu_s_per_clip": round(gen_total * args.tp / n_done, 3),
                "in_tokens_per_clip": round(tok_in / n_done, 1), "test": bool(args.limit) or bool(args.suffix),
                "suffix": args.suffix, "seed": args.seed}
        with open(f"{out_dir}/summary.jsonl", "a") as f:
            f.write(json.dumps(summ) + "\n")
        print("SUMMARY", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
