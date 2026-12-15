#!/bin/bash
# 在训练环境里把 LoRA 权重合并进 4B, 得到一个普通的模型目录, 之后 vLLM 可以像加载 4B 一样加载它。
# 用法 (在 $RE 下): RE_ENV=train sbatch -J re-merge --time=00:30:00 scripts/gpu.sbatch bash scripts/merge_lora.sh v1 Qwen3-VL-4B-lora-v1
#   第 1 个参数 = 训练时的运行名 (results/lora/<运行名>/), 第 2 个 = 合并后的模型名 (存到 $RE/models/<模型名>)
# 自动选最后一个 checkpoint。
set -euo pipefail
RUN=$1; NAME=$2
export USE_HF=1 HF_HUB_OFFLINE=1
CKPT=$(ls -d "$RE"/results/lora/"$RUN"/v*/checkpoint-* | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
OUT=$RE/models/$NAME
echo "checkpoint: $CKPT"; echo "输出: $OUT"
[ -e "$OUT" ] && { echo "已存在 $OUT, 先删掉或换名字"; exit 1; }
python - <<'EOP'
import dataclasses
try:
    from swift.arguments import ExportArguments
except ImportError:
    from swift.llm import ExportArguments
names = {f.name for f in dataclasses.fields(ExportArguments)}
need = ["adapters", "merge_lora", "output_dir"]
miss = [n for n in need if n not in names]
print("export 参数检查:", "OK" if not miss else f"不认识 {miss}; 相近: {sorted(n for n in names if 'merge' in n or 'output' in n)}")
assert not miss
EOP
mkdir -p "$RE/models"
swift export --adapters "$CKPT" --merge_lora true --output_dir "$OUT"
ls -lh "$OUT"
python - <<EOP
import os, shutil
from huggingface_hub import snapshot_download
out = "$OUT"
base = snapshot_download("Qwen/Qwen3-VL-4B-Instruct", local_files_only=True)
# vLLM 需要图像预处理和对话模板等文件; 合并时如果没带上, 从原 4B 复制过来 (权重文件不复制)
copied = []
for f in os.listdir(base):
    if f.endswith((".safetensors", ".bin")) or f.startswith("model.safetensors") or os.path.exists(os.path.join(out, f)):
        continue
    shutil.copy(os.path.join(base, f), os.path.join(out, f)); copied.append(f)
print("从原 4B 补充的文件:", copied or "无")
need = ["config.json", "preprocessor_config.json", "tokenizer_config.json"]
print("文件检查:", {f: os.path.exists(os.path.join(out, f)) for f in need})
# 权重名对比: transformers 版本不同 (训练环境 5.22, 推理环境 5.19) 时, 保存的权重名可能和原模型不同, vLLM 会加载失败
import json
from safetensors import safe_open
def keys(d):
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(idx):
        return set(json.load(open(idx))["weight_map"])
    ks = set()
    for f in os.listdir(d):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(d, f), "pt") as fh:
                ks |= set(fh.keys())
    return ks
kb, ko = keys(base), keys(out)
print(f"权重名: 原模型 {len(kb)} 个, 合并后 {len(ko)} 个, 只在原模型里 {len(kb - ko)}, 只在合并后 {len(ko - kb)}")
if kb != ko:
    print("  例子 (原模型):", sorted(kb - ko)[:3]); print("  例子 (合并后):", sorted(ko - kb)[:3])
    print("  注意: 权重名不一致, vLLM 可能无法加载; student_chain 会自动改用不合并的 LoRA 方式")
EOP
