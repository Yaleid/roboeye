"""在 CPU 节点上预下载冒烟测试要用的模型, 避免 GPU 任务等下载而空转。"""
import os

from huggingface_hub import snapshot_download

vlm = os.environ.get("SMOKE_VLM", "Qwen/Qwen2.5-VL-3B-Instruct")
print("VLM  ->", snapshot_download(vlm))

import open_clip  # noqa: E402

open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
print("CLIP -> ViT-L-14 (openai) cached")
print("RESULT: PASS")
