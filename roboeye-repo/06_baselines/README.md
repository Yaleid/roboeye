# 06 Baselines

- **负责**：Lingwei
- **状态**：⏳ 已用模拟输入分别跑脚本，仍然需要使用真实获取的帧来跑

## 作用

CLIP 聚类和 CLIP 文字匹配共用一套 episode 嵌入。模型为 `ViT-L-14-quickgelu`，默认使用 `openai` 权重。详见 [分工说明](../docs/division_lingwei.md)。

## 输入

- `data/manifest.parquet` 提供要处理的 `episode_index`。
- 默认从 `pictures/<episode_index>/` 读取 `0.jpg`、`1.jpg`、`2.jpg`、`3.jpg`，使用和 VLM 相同的片段及帧。如果帧在其他目录，给第一条命令加 `--frames-root "实际目录"`。

## 运行

在仓库根目录激活 Python 环境后安装依赖。

```powershell
python -m pip install open_clip_torch torch torchvision pillow numpy pyarrow scikit-learn "umap-learn>=0.6"
```

按顺序运行下面三条命令。第一条处理 manifest 中的全部 episode，后两条读取生成的嵌入。

```powershell
python 06_baselines/clip_embeddings.py
python 06_baselines/clip_text_scores.py
python 06_baselines/clip_clusters.py --n-clusters 3
```

小样本联调时，可给第一条加 `--limit 12`，三条命令都使用 `--output` 指定测试文件，后两条用 `--embeddings` 指向测试嵌入。示例中的 `3` 是联调用的簇数。正式实验前，在 episode 嵌入上试几组簇数，比较轮廓系数和簇大小，然后固定 `--n-clusters`。

## 输出

| 文件 | 内容 |
| --- | --- |
| `data/clip_embeddings.parquet` | 每个 episode 的四帧嵌入与聚合后的 episode 嵌入 |
| `data/clip_text_scores.parquet` | 每个 episode 的 17 个条件相似度分数 |
| `data/clip_clusters.parquet` | 每个 episode 的 `cluster_id` 和 UMAP 坐标 `umap_x`、`umap_y` |

全量运行后，三张表的 `episode_index` 应与 manifest 一一对应。

## 09 删除实验接口

[`baseline_interface.py`](baseline_interface.py) 的 `load_baseline(parquet_path, remaining_episode_ids)` 可读取 04 的任务表、CLIP 文字分数表或聚类表，返回保留的记录和缺失的 episode ID。各 baseline 的缺口判定规则待与 Yifei 确认后，在正式删除实验前固定。

## 代码和结果
（定稿后放在这里）
