# 04 指令解析 / 任务归并

- **负责**：Lingwei
- **状态**：🟡（任务表可用于联调，缺口规则待确认）

## 作用

把 DROID 指令归并成「动作 + 物体」任务组，例如 `open drawer`。按 `episode_index` 和 02 的条件标签关联，供 07 统计任务 × 条件覆盖。 [分工说明](../docs/division_lingwei.md)

## 输入

[`data/instructions.csv`](../data/instructions.csv) 中的 `language_instruction`。跳过 250 条 `no_task=True`。

## 运行

在仓库根目录激活 Python 虚拟环境。首次运行时安装依赖并下载 spaCy 英文模型。

```powershell
python -m pip install spacy pyarrow
python -m spacy download en_core_web_sm
```

运行指令归并脚本。

```powershell
python .\04_task_parsing\parse.py
```

脚本会生成或覆盖 `data/task_table.parquet`，并在终端打印待复核条数。

## 输出

[`data/task_table.parquet`](../data/task_table.parquet) 共 3,000 行，列顺序为 `episode_index, verb, object, task_group`。2,465 条（82.2%）归入 680 个任务组，其中 424 组只有一条样本。另有 535 条标为 `needs_review`。

## 代码和结果
（定稿后放在这里）

