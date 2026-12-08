"""预下载 pilot 要比较的候选 VLM (在 CPU 节点上跑)。"""
from huggingface_hub import snapshot_download

MODELS = [
    "Qwen/Qwen3-VL-32B-Instruct-FP8",   # 教师候选 (双卡)
    "Qwen/Qwen3-VL-8B-Instruct",        # 教师候选 (单卡, 备选)
    "Qwen/Qwen3-VL-4B-Instruct",        # 学生候选
    "Qwen/Qwen3-VL-2B-Instruct",        # 学生候选
]
for m in MODELS:
    try:
        print("OK  ", m, "->", snapshot_download(m), flush=True)
    except Exception as e:  # noqa: BLE001
        print("FAIL", m, type(e).__name__, e, flush=True)
