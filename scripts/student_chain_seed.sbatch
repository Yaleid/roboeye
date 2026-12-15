#!/bin/bash
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=re-chain-seed2
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# [隐藏场景实验版] 与 student_chain.sbatch 相同, 只是训练数据换成 data/lora_h (见 make_lora_data_hide.py)。
# 用法: sbatch scripts/student_chain_hide.sbatch v1h Qwen3-VL-4B-lora-v1h yes data/lora_h
# 一个任务里依次完成: (可选) LoRA 训练 -> 合并权重 -> 学生模型标注全部 3250 个片段 (主字段 4 帧 + 光照 L2)。
# 放在同一个任务里, 是为了不用 --dependency (排队到午夜的依赖任务可能被清理)。
# 用法 (在 $RE 下):
#   训练已完成:   sbatch scripts/student_chain.sbatch v1 Qwen3-VL-4B-lora-v1 no
#   需要重新训练: sbatch scripts/student_chain.sbatch v1b Qwen3-VL-4B-lora-v1b yes   (换一个新的运行名)
# 每一步已经完成就跳过, 中断后原样重提即可。
set -uo pipefail   # 不用 -e: 某一步失败时要能切换到备用方案
source "$HOME/.roboeye_env"
export HF_HUB_OFFLINE=1
RUN=${1:-v1h}; NAME=${2:-Qwen3-VL-4B-lora-v1h}; TRAIN=${3:-yes}; DATA=${4:-data/lora_h}
[ -f "$RE/$DATA/train.jsonl" ] || { echo "!! 找不到 $DATA/train.jsonl, 先跑 make_lora_data_hide.py"; exit 1; }
cd "$RE"
echo "host=$(hostname) job=$SLURM_JOB_ID run=$RUN name=$NAME train=$TRAIN start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "$TRAIN" = "yes" ]; then
  echo "== 1 训练 (数据: $DATA)"; RE_ENV=train bash scripts/in_env.sh bash scripts/lora_train.sh "$RUN" --dataset "$RE/$DATA/train.jsonl" --val_dataset "$RE/$DATA/val.jsonl" --seed 2 --data_seed 2
fi
CKPT=$(ls -d "$RE"/results/lora/"$RUN"/v*/checkpoint-* | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
echo "checkpoint: $CKPT"
[ -n "$CKPT" ] && [ -f "$CKPT/adapter_model.safetensors" ] || { echo "!! 找不到 LoRA checkpoint (训练没完成?), 停止"; exit 1; }
# 方案 A: 合并后当普通模型加载; 方案 B (A 的任何一步失败时自动切换): 不合并, vLLM 直接加载 LoRA
MODE=A
if [ ! -f "$RE/models/$NAME/config.json" ]; then
  echo "== 2 合并"
  rm -rf "$RE/models/$NAME"
  RE_ENV=train bash scripts/in_env.sh bash scripts/merge_lora.sh "$RUN" "$NAME" || { echo "!! 合并失败, 改用方案 B"; MODE=B; }
else echo "== 2 已合并, 跳过"; fi
run_label () {  # $1 = A 或 B
  if [ "$1" = A ]; then M=(--model "$RE/models/$NAME"); else M=(--model Qwen/Qwen3-VL-4B-Instruct --lora-path "$CKPT" --lora-name "$NAME"); fi
  echo "== 3 主字段 (v1, 4 帧) 方案 $1" && \
  RE_ENV=infer bash scripts/in_env.sh python scripts/label_grid.py "${M[@]}" --frames 4 && \
  echo "== 4 光照 (L2) 方案 $1" && \
  RE_ENV=infer bash scripts/in_env.sh python scripts/run_variants.py "${M[@]}" --variants L2 --ids data/manifest.parquet
}
if [ "$MODE" = A ]; then run_label A || { echo "!! 方案 A 标注失败 (多半是 vLLM 加载合并模型出错), 改用方案 B"; run_label B; }
else run_label B; fi
echo "end=$(date)"
