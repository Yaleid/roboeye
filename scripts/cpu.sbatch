#!/bin/bash
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=re-cpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# 用法(必须在 $RE 目录下提交): cd $RE && sbatch -J 名字 scripts/cpu.sbatch python scripts/xxx.py
# CPU 任务可以联网 (抽帧要从 HF 读视频)
set -euo pipefail
source "$HOME/.roboeye_env"
echo "host=$(hostname)  job=$SLURM_JOB_ID  start=$(date)"
bash "$RE/scripts/in_env.sh" "$@"
echo "end=$(date)"
