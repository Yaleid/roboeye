#!/bin/bash
# 把 slides 需要的结果、图片和全部脚本打包成一个文件, 方便下载后上传 GitHub。
# 只打包小文件 (每个 < 20 MB): 结果表格、日志、图片、脚本; 不打包帧、模型、嵌入向量、标注 jsonl。
# 不会碰 .hf_token 和任何 token / 密钥文件。
# 用法 (在 $RE 下): bash scripts/pack_results.sh   -> share/roboeye_results_<日期时间>.tar.gz
set -euo pipefail
cd "$RE"
TS=$(date +%Y%m%d_%H%M)
OUT=share/pack_$TS
mkdir -p "$OUT"
copy() {  # 按相对路径复制, 跳过大文件
  for f in "$@"; do
    [ -f "$f" ] || continue
    [ "$(stat -c %s "$f")" -lt 20000000 ] || { echo "跳过大文件: $f"; continue; }
    mkdir -p "$OUT/$(dirname "$f")"; cp "$f" "$OUT/$f"
  done
}
shopt -s nullglob globstar
# 1. 结果: 表格、markdown、日志、图片
copy results/*.txt results/*.md
copy results/human300/*.md results/human300/*.csv
copy results/clip/*.md results/clip/*.csv results/clip/*.txt
copy results/gaps/*.csv results/gaps/*.png
copy results/removal/*.csv results/removal_v2/*.csv
copy results/extra/*.csv results/extra/*.md results/extra/*.jpg
copy results/analysis/** results/cosmos/*.csv results/cosmos/*.md results/cosmos/*.txt
copy results/lora/*.csv results/lora/**/logging.jsonl results/lora/**/images/*.png
copy results/verify/*.csv results/variants/**/*eval*.csv results/variants/*.csv results/labels/v1/summary.jsonl
copy results/dark100/*.csv
copy results/errors/*.md results/errors/*.csv results/errors/*.jpg
# 2. 小的数据表 (清单、任务表、客观指标), 不含帧和标注明细
copy data/manifest*.parquet data/task_table.parquet data/task_family*.parquet data/objective_v2.parquet \
     data/human300_ids.parquet data/dev_ids.parquet data/cosmos_droid_map.parquet data/ids_cosmos_new.parquet
copy data/frames_preview*.jpg
# 3. 全部脚本 (含 Lingwei 原版)
copy scripts/*.py scripts/*.sh scripts/*.sbatch scripts/lingwei/*.py
# 安全检查: 不能带 token
if grep -rIl --exclude='*.parquet' --exclude='*.jpg' --exclude='*.png' -E 'hf_[A-Za-z0-9]{30,}' "$OUT" 2>/dev/null; then
  echo "!! 上面的文件里像是有 HF token, 已停止打包, 把文件名发给 Claude"; exit 1
fi
find "$OUT" -type f | sed "s#^$OUT/##" | sort > "$OUT/FILES.txt"
tar -czf "share/roboeye_results_$TS.tar.gz" -C "$OUT" .
echo "文件数: $(wc -l < "$OUT/FILES.txt") | 打包: share/roboeye_results_$TS.tar.gz ($(du -h "share/roboeye_results_$TS.tar.gz" | cut -f1))"
echo "按目录统计:"; sed 's#/[^/]*$##' "$OUT/FILES.txt" | sort | uniq -c
