#!/bin/bash
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=re-clip-cosmos
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# 新数据 (Cosmos 3000 个片段) 上跑 Lingwei 的 CLIP baseline, 代码不改 (scripts/lingwei/)。
# 帧已链接到 data/frames/<6 位>; 这里再给新编号建不补零的链接 data/frames_by_id/<编号>。
# 输出: data/clip_embeddings_cosmos.parquet, data/clip_text_scores_cosmos.parquet (cond_sources.py 用 suffix=_cosmos 读取)
# 用法 (在 $RE 下): sbatch scripts/clip_cosmos.sbatch
set -euo pipefail
source "$HOME/.roboeye_env"
export HF_HUB_OFFLINE=1
cd "$RE"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
bash scripts/in_env.sh python -c "
import os, pandas as pd
n = 0
for e in pd.read_parquet('data/ids_cosmos_new.parquet').episode_index.astype(int):
    dst = f'data/frames_by_id/{e}'
    if not os.path.exists(dst):
        os.symlink(os.path.abspath(f'data/frames/{e:06d}'), dst); n += 1
print('新建链接', n)
"
bash scripts/in_env.sh python scripts/lingwei/clip_embeddings.py --frames-root data/frames_by_id \
    --manifest data/ids_cosmos_new.parquet --output data/clip_embeddings_cosmos.parquet
bash scripts/in_env.sh python scripts/lingwei/clip_text_scores.py \
    --embeddings data/clip_embeddings_cosmos.parquet --output data/clip_text_scores_cosmos.parquet
echo "end=$(date)"
