#!/bin/bash
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=re-clip
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# 在集群上跑 Lingwei 的 CLIP baseline (06_baselines, 代码不改), 然后和 VLM 在 human300 上对比。
# Lingwei 的脚本放在 scripts/lingwei/ (原样从 clip-baselines 分支复制)。
# 唯一的适配: 他的脚本按 <frames-root>/<episode_index>/k.jpg 读帧 (编号不补零),
#   我们的帧在 data/frames/<6 位补零>/k.jpg, 所以先建一个不补零的链接目录 data/frames_by_id/。
# 用法 (在 $RE 下): sbatch scripts/clip_run.sbatch
set -euo pipefail
source "$HOME/.roboeye_env"
export HF_HUB_OFFLINE=1
cd "$RE"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
bash scripts/in_env.sh python -c "
import os, pandas as pd
os.makedirs('data/frames_by_id', exist_ok=True)
n = 0
for e in pd.read_parquet('data/manifest.parquet').episode_index.astype(int):
    dst = f'data/frames_by_id/{e}'
    if not os.path.exists(dst):
        os.symlink(os.path.abspath(f'data/frames/{e:06d}'), dst); n += 1
print('新建链接', n)
"
echo "== 1 CLIP 嵌入 (3250 x 4 帧)"
[ -f data/clip_embeddings.parquet ] || bash scripts/in_env.sh python scripts/lingwei/clip_embeddings.py --frames-root data/frames_by_id
echo "== 2 文字匹配分数"
bash scripts/in_env.sh python scripts/lingwei/clip_text_scores.py
echo "== 3 与 VLM 对比"
bash scripts/in_env.sh python scripts/eval_clip.py
echo "end=$(date)"
