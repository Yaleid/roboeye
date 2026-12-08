#!/bin/bash
# 在训练环境里运行 (RE_ENV=train), 由 gpu.sbatch 调用:
#   RE_ENV=train sbatch -J re-lora-smoke --time=00:40:00 scripts/gpu.sbatch bash scripts/lora_train.sh smoke --max_steps 20 --eval_steps 10 --save_steps 20
# 第 1 个参数 = 本次运行的名字 (结果在 results/lora/<名字>/), 后面的参数原样传给 swift sft, 可以覆盖下面的默认值。
# 默认: Qwen3-VL-4B, LoRA rank 16, 所有线性层, 冻结视觉编码器, 1 个 epoch, 有效 batch 8, 学习率 1e-4。
set -euo pipefail
RUN=$1; shift
OUT=$RE/results/lora/$RUN
mkdir -p "$OUT"
export USE_HF=1                 # 从 Hugging Face 缓存加载 (swift 默认用 ModelScope)
export HF_HUB_OFFLINE=1         # GPU 节点离线, 模型已在 hf_cache 里
echo "run=$RUN  out=$OUT  start=$(date)"
python -c "import torch, transformers, swift; print('torch', torch.__version__, '| transformers', transformers.__version__, '| swift', swift.__version__, '| gpu', torch.cuda.get_device_name(0))"
swift sft \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --tuner_type lora --lora_rank 16 --lora_alpha 32 --target_modules all-linear \
  --freeze_vit true \
  --dataset "$RE/data/lora/train.jsonl" --val_dataset "$RE/data/lora/val.jsonl" \
  --torch_dtype bfloat16 --num_train_epochs 1 \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 --warmup_ratio 0.05 --max_length 4096 \
  --gradient_checkpointing true --dataloader_num_workers 4 \
  --logging_steps 5 --eval_steps 100 --save_steps 100 --save_total_limit 2 \
  --output_dir "$OUT" --report_to tensorboard \
  "$@" 2>&1 | tee "$OUT/train.log"
echo "end=$(date)"
