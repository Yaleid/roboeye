# Lingwei 的进度

> 最新的写在最上面。每条：做了什么 / 结果在哪 / 卡在哪 / 下一步。
> 负责的部分：[04 任务归并](../04_task_parsing/)、[05 分类体系（工具）](../05_taxonomy/)、[06 Baselines](../06_baselines/)。要求见 [docs/division_lingwei.md](../docs/division_lingwei.md)。

## 12/7

- **完成**：
  - 写好 06 的 CLIP 嵌入、文字匹配和 K-Means 聚类脚本。两条 baseline 共用同一套嵌入，聚类表包含 UMAP 二维坐标。
  - 用 1 个模拟图像 episode 跑通嵌入和 17 项条件打分，用 12 条模拟嵌入跑通聚类和 UMAP。为 09 加了统一读取接口，可按 `episode_index` 筛选保留的记录并报告缺失的 ID。
- **结果在**：[06 README](../06_baselines/README.md) 记录了运行命令。输入默认从 `pictures/` 读取，三个 Parquet 默认写到 `data/`。
- **卡在**：本地还没有与 VLM 一致的真实抽帧，尚未跑全量。09 的缺口判定规则待确认。
- **下一步**：先用少量真实 episode 联调，再跑 manifest 中的 3,250 个 episode，核对三张表的 ID 与 manifest 一致，并在正式删除实验前选定簇数。
- **需要 Yifei**：提供 VLM 使用的四帧数据目录或共享路径，一起确认 09 中各 baseline 的缺口判定规则。或者直接在你的电脑上跑脚本，我没有抽帧的图片。跑的时候记得改clip_embeddings.py里获取文件的路径，已用comment标明。

## 模板（复制到下面使用）

```
## 12/x
- 完成：
- 结果在：
- 卡在：
- 下一步：
- 需要 Yifei：
```
