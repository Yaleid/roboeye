# 04 指令解析 / 任务归并

- **负责**：Lingwei
- **状态**：⬜

## 作用
把 DROID 的语言指令归并成任务组，例如 "open drawer"。它既是缺口矩阵的"任务"那一维，也是 instruction-parsing baseline（只能发现任务层面的缺口）。详见 [分工说明](../docs/division_lingwei.md)。

## 输入
`manifest.parquet` 里的 `language_instruction`（`no_task=True` 的失败样本跳过）

## 输出
`task_table.parquet`：`episode_index, verb, object, task_group`，另附一页说明

## 代码和结果
（定稿后放在这里）
