#!/bin/bash
# 用法: bash $RE/scripts/in_env.sh <命令> [参数...]
# 作用: 以只读方式挂载环境, 在容器里运行一条命令。有 GPU 时自动加 --nv。
# 默认用推理环境 infer.ext3; 设 RE_ENV=train 时用训练环境 train.ext3 (例: RE_ENV=train sbatch scripts/gpu.sbatch ...)
set -euo pipefail
source "$HOME/.roboeye_env"
mkdir -p "/tmp/singularity-cache-$USER"
OVL="$RE/env/${RE_ENV:-infer}.ext3"
NV=""
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then NV="--nv"; fi
exec $SING exec $NV $SING_BIND --overlay "$OVL:ro" "$SIF" \
  /bin/bash -c 'source /ext3/env.sh; cd "$RE"; exec "$@"' _ "$@"
