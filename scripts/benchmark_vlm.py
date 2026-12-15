"""System 层基准测试: 不同模型 × 帧数 × 分辨率下的吞吐、延迟、显存、每小时视频的 GPU 成本。
每个模型在独立子进程里加载一次, 依次测所有配置。结果追加到 results/bench/bench.jsonl。
用法: cd $RE && sbatch --time=01:00:00 --job-name=re-bench scripts/gpu.sbatch python scripts/benchmark_vlm.py"""
import argparse
import base64
import io
import json
import os
import subprocess
import sys
import threading
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_prompt import PROMPT, SCHEMA, VERSION  # noqa: E402

RE = os.environ["RE"]
OUT = f"{RE}/results/bench"
MODELS = ["Qwen/Qwen3-VL-4B-Instruct", "Qwen/Qwen3-VL-8B-Instruct"]
FRAME_SETS = {1: [0], 2: [0, 3], 4: [0, 1, 2, 3]}   # 1 帧=开始; 2 帧=开始+结束
SCALES = [1.0, 0.5]                                 # 1.0=原始 640x360, 0.5=320x180
N_CLIPS = 128


def clips():
    man = pd.read_parquet(f"{RE}/data/manifest.parquet")
    pilot = set(pd.read_parquet(f"{RE}/data/pilot_ids.parquet")["episode_index"].astype(int))
    man = man[~man["episode_index"].astype(int).isin(pilot)]
    return man.sample(N_CLIPS, random_state=1)


def enc(path, scale):
    from PIL import Image
    im = Image.open(path)
    if scale != 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class PeakMem:
    """后台线程每 0.2 秒读一次 nvidia-smi, 记录显存峰值 (MiB)。"""

    def __init__(self):
        self.peak, self._stop = 0, False
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                self.peak = max(self.peak, max(int(x) for x in out.split()))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self._t.join()


def run_model(model):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    df = clips()
    eps = df["episode_index"].astype(int).tolist()
    avg_clip_s = float((df["length"] / 15).mean())
    t0 = time.time()
    with PeakMem() as pm_load:
        llm = LLM(model=model, max_model_len=8192, gpu_memory_utilization=0.85,
                  limit_mm_per_prompt={"image": 4}, seed=0)
    load_s = time.time() - t0
    sp = SamplingParams(temperature=0, max_tokens=1024, structured_outputs=StructuredOutputsParams(json=SCHEMA))
    # 预热一次 (不计时)
    w = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": enc(f"{RE}/data/frames/{eps[0]:06d}/0.jpg", 1.0)}},
                                      {"type": "text", "text": PROMPT}]}]
    llm.chat([w], sampling_params=sp)
    os.makedirs(OUT, exist_ok=True)
    for nf, idx in FRAME_SETS.items():
        for sc in SCALES:
            msgs = []
            for e in eps:
                content = [{"type": "image_url", "image_url": {"url": enc(f"{RE}/data/frames/{e:06d}/{k}.jpg", sc)}}
                           for k in idx]
                content.append({"type": "text", "text": PROMPT})
                msgs.append([{"role": "user", "content": content}])
            with PeakMem() as pm:
                t1 = time.time()
                outs = llm.chat(msgs, sampling_params=sp)
                gen_s = time.time() - t1
            in_tok = sum(len(o.prompt_token_ids) for o in outs) / len(outs)
            out_tok = sum(len(o.outputs[0].token_ids) for o in outs) / len(outs)
            valid = 0
            for o in outs:
                try:
                    json.loads(o.outputs[0].text)
                    valid += 1
                except Exception:  # noqa: BLE001
                    pass
            s_per_clip = gen_s / len(outs)
            rec = {"model": model, "prompt_version": VERSION, "frames": nf, "scale": sc,
                   "res": f"{int(640*sc)}x{int(360*sc)}", "n": len(outs), "load_s": round(load_s, 1),
                   "gen_s": round(gen_s, 1), "clips_per_s": round(len(outs) / gen_s, 2),
                   "s_per_clip": round(s_per_clip, 3), "avg_in_tok": round(in_tok), "avg_out_tok": round(out_tok),
                   "json_valid": round(valid / len(outs), 3), "peak_mem_mib": pm.peak,
                   "avg_clip_video_s": round(avg_clip_s, 1),
                   "gpu_h_per_video_h": round(s_per_clip / avg_clip_s, 4)}
            with open(f"{OUT}/bench.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("BENCH", json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    args = ap.parse_args()
    if args.model:
        run_model(args.model)
        return
    for m in MODELS:
        print(f"\n===== {m}", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--model", m])
        print(f"===== {m} exit={r.returncode} wall={time.time()-t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
