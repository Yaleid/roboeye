#!/bin/bash
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --job-name=re-gpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# 用法(必须在 $RE 目录下提交): cd $RE && sbatch scripts/gpu.sbatch python scripts/xxx.py
# 改时长: sbatch --time=04:00:00 scripts/gpu.sbatch ...
set -euo pipefail
source "$HOME/.roboeye_env"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"   # GPU 任务默认离线, 模型须先在 CPU 节点上预下载
echo "host=$(hostname)  job=$SLURM_JOB_ID  start=$(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
bash "$RE/scripts/in_env.sh" "$@"
echo "end=$(date)"
