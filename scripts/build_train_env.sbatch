#!/bin/bash
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=re-trainenv
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# 用法 (在 $RE 下提交): sbatch scripts/build_train_env.sbatch
# 以读写方式挂载 train.ext3 并安装训练环境。运行期间不要在别处打开 train.ext3。
set -euo pipefail
source "$HOME/.roboeye_env"
mkdir -p "/tmp/singularity-cache-$USER"
echo "host=$(hostname)  job=$SLURM_JOB_ID  start=$(date)"
$SING exec $SING_BIND --overlay "$RE/env/train.ext3:rw" "$SIF" /bin/bash "$RE/scripts/build_train_env.sh"
echo "end=$(date)"
