# Lingwei 的进度

> 最新的写在最上面。每条：做了什么 / 结果在哪 / 卡在哪 / 下一步。
> 负责的部分：[04 任务归并](../04_task_parsing/)、[05 分类体系（工具）](../05_taxonomy/)、[06 Baselines](../06_baselines/)。要求见 [docs/division_lingwei.md](../docs/division_lingwei.md)。

## 12/6

- **完成**：跑完 04 指令解析。3,000 个 episode 的 ID 与 manifest 对齐，2,465 条（82.2%）归入 680 个任务组，535 条标为 `needs_review`。
- **评估**：在同一批 50 条留出指令上，spaCy 与参考标签精确匹配 32/50（64%），Qwen2.5-1.5B-Instruct 为 23/50（46%）。参考标签由 AI 辅助标注，待人工复核。当前联调使用 spaCy 任务表。
- **结果**：[解析脚本](../04_task_parsing/parse.py)和[任务表](../04_task_parsing/task_table.parquet)。
- **下一步**：按 `episode_index` 将任务表与 02 的条件标签对齐，联调 07 的任务 × 条件矩阵。

## 模板（复制到下面使用）

```
## 12/x
- 完成：
- 结果在：
- 卡在：
- 下一步：
- 需要 Yifei：
```
