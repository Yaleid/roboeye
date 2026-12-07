# data：片段清单

整个项目用的是同一份片段清单：从 DROID（HF 数据集 `XinxuanLuM/droid_360p`）中抽出的 3250 个片段。抽帧、VLM 标注、客观指标、人工标注都基于它。生成脚本 `make_manifest.py`（11/30，随机种子 0），之后没有改动。

| 文件 | 内容 |
|---|---|
| `manifest.parquet` | 完整清单，3250 行 × 31 列 |
| `manifest.sha256` | 校验值。核对：在本目录运行 `sha256sum -c manifest.sha256`，应输出 `manifest.parquet: OK` |
| `instructions.csv` | 只含任务归并要用的列，Excel 可直接打开：`episode_index, subset, no_task, is_episode_successful, language_instruction, language_instruction_2, language_instruction_3` |

校验值：`4b8a1cc51c9543b72de286becb51ee65007ea3a7043bdb14ac55be04b39aca56`

## 怎么抽的

1. 过滤：有外部相机 exterior_1_left 视频、长度 ≥ 3 秒（45 帧）、采集地点已知。
2. 主样本：有指令的片段最多的 6 个采集地点（TRI、KAIST、Gates、BAIR、Autolab、403 Fairmont），每个随机 500 个，共 3000 个（`no_task=False`）。
3. 失败样本：5 个地点各 50 个失败片段，共 250 个（`no_task=True`）。DROID 只给成功片段标了指令，所以**失败样本没有指令**；403 Fairmont 没有失败片段。
4. `null_split_1/2`：主样本随机对半拆分（A/B），作噪声对照。

## 主要的列

| 列 | 含义 |
|---|---|
| `episode_index` | DROID 片段编号，所有结果文件都用它对应 |
| `subset` / `building` | 采集地点 |
| `language_instruction`（`_2`、`_3`） | 任务指令，同一片段最多 3 种写法。主样本都有第 1 条 |
| `no_task` | True = 失败样本，没有指令，不进入任务 × 条件的缺口矩阵 |
| `is_episode_successful` | DROID 自带的成功标签 |
| `null_split_1`, `null_split_2` | A / B / -（失败样本为 -） |
| `chunk`, `file`, `from_ts`, `to_ts` | 片段在 exterior_1_left 视频文件中的位置（抽帧用） |

## 用于任务归并（04）

- 输入：`no_task=False` 的 3000 行的指令。
- 输出：`data/task_table.parquet`，每行 `episode_index, verb, object, task_group`。要求见 [docs/division_lingwei.md](../docs/division_lingwei.md)。

## 注意

- 每个地点等量抽样，不代表 DROID 的自然分布；缺口统计是"这份样本里"的。
- 3250 个片段只有约 432 个不同场景（地点 + 相机位置）。
