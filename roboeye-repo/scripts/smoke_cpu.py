"""CPU 冒烟测试: 检查包是否齐全、torch 是否为 CUDA 版、Python 是否来自 overlay。"""
import importlib, os, sys

skip_vllm = os.environ.get("SMOKE_SKIP_VLLM") == "1"
pkgs = ["torch", "torchvision", "transformers", "open_clip", "av", "pandas", "pyarrow",
        "huggingface_hub", "sklearn", "umap", "sentence_transformers", "PIL", "plotly",
        "pytest", "dotenv", "jsonschema"]
if not skip_vllm:
    pkgs.insert(2, "vllm")
fail = []
for p in pkgs:
    try:
        m = importlib.import_module(p)
        print(f"OK    {p:22s} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL  {p:22s} {type(e).__name__}: {e}")
        fail.append(p)

import torch  # noqa: E402

print("python      ", sys.version.split()[0], "|", sys.prefix)
print("torch cuda  ", torch.version.cuda)
print("HF_HOME     ", os.environ.get("HF_HOME"))
print("NOUSERSITE  ", os.environ.get("PYTHONNOUSERSITE"))
if torch.version.cuda is None:
    fail.append("torch-is-CPU-build")
if not sys.prefix.startswith("/ext3"):
    fail.append("python-not-from-overlay")
if not os.environ.get("HF_HOME"):
    fail.append("HF_HOME-not-set")
print("RESULT:", "PASS" if not fail else f"FAIL {fail}")
sys.exit(1 if fail else 0)
