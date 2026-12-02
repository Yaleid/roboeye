# 01 环境与数据

- **负责**：Yifei
- **状态**：✅

## 作用
NYU HPC Cloud Bursting 上的推理环境（vLLM + Qwen3-VL）；从 `XinxuanLuM/droid_360p` 抽取 3250 个片段（6 个采集地点 × 500 个主样本，另有 250 个失败样本），每个片段取 exterior_1_left 相机的 4 帧（5/35/65/95%）。

## 输入
HF 数据集 `XinxuanLuM/droid_360p`

## 输出
`data/manifest.parquet`（片段清单）+ 校验和；`data/frames/<episode>/0-3.jpg`（不进仓库，用脚本复现）

## 代码和结果
（定稿后放在这里）
