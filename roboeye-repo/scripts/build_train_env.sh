#!/bin/bash
# 在容器里运行 (train.ext3 以 :rw 挂载), 由 build_train_env.sbatch 调用, 不要手动在推理环境里运行。
# 安装 LoRA 训练环境: Miniforge -> conda 环境 /ext3/envs/tr (Python 3.12) -> torch(cu129) + ms-swift + peft 等。
# 和推理环境 infer.ext3 完全分开, 避免 vLLM 和训练框架锁定的 torch/transformers 版本互相冲突。
# 可重复运行: 已装好的步骤会跳过。
set -euo pipefail
INST=$RE/env/Miniforge3-Linux-x86_64.sh
TB=cu129   # 和推理环境同一个 CUDA 版本, 已确认驱动支持
echo "== 1 Miniforge"
[ -f "$INST" ] || curl -fL -o "$INST" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
[ -d /ext3/miniforge3 ] || bash "$INST" -b -p /ext3/miniforge3
source /ext3/miniforge3/etc/profile.d/conda.sh
echo "== 2 conda 环境 /ext3/envs/tr"
[ -d /ext3/envs/tr ] || conda create -y -p /ext3/envs/tr python=3.12
cat > /ext3/env.sh <<'EOS'
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate /ext3/envs/tr
export PYTHONNOUSERSITE=1
EOS
source /ext3/env.sh
PY=$(which python); echo "python: $PY"; python -V
python -m pip install -q -U uv
echo "== 3 torch ($TB)"
uv pip install --python "$PY" torch torchvision --torch-backend=$TB
echo "== 4 ms-swift 和训练依赖"
uv pip install --python "$PY" --torch-backend=$TB \
  ms-swift peft accelerate transformers datasets qwen-vl-utils \
  pandas pyarrow jsonschema pillow av tensorboard tqdm
echo "$TB" > /ext3/torch-backend.txt
uv pip freeze --python "$PY" > "$RE/env/train.lock.txt"
echo "== 5 检查"
python - <<'EOP'
import importlib, sys
fail = []
for p in ["torch", "torchvision", "transformers", "peft", "accelerate", "swift", "datasets", "qwen_vl_utils"]:
    try:
        m = importlib.import_module(p)
        print(f"OK    {p:15s} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL  {p:15s} {type(e).__name__}: {e}"); fail.append(p)
import torch
print("torch cuda:", torch.version.cuda, "| python:", sys.prefix)
if torch.version.cuda is None: fail.append("torch-is-CPU-build")
try:
    from transformers import Qwen3VLForConditionalGeneration  # noqa: F401
    print("OK    Qwen3-VL 模型类可导入")
except Exception as e:  # noqa: BLE001
    print("FAIL  Qwen3-VL 模型类:", e); fail.append("qwen3vl")
print("RESULT:", "PASS" if not fail else f"FAIL {fail}")
EOP
conda clean -afy >/dev/null
df -h /ext3
