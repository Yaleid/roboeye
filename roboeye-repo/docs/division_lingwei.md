# Lingwei 负责的部分：04 任务归并、05 分类体系（工具）、06 Baselines

这些部分直接采用别人已有的方法，不是我们的创新点，所以**要按原作者的做法实现**。baseline 越忠实于原作者，我们的结论越有说服力，也能回应"是不是故意把 baseline 做弱了"这类质疑。另外，由方法提出者以外的人来实现 baseline，本身也更公平，这一点会写进报告。

每个 baseline"怎样算发现了缺口"，都要在跑实验之前定下来：你先提出规则草案，Yifei 审定，然后定死。

## 顺序

| 批次 | 内容 | 能否立即开始 | 原因 |
|---|---|---|---|
| **第 1 批** | **04 指令解析 / 任务归并** | 能 | 它是缺口矩阵的"任务"那一维，处在关键路径上 |
| **第 1 批** | **06 CLIP 聚类 + CLIP 文字匹配** | 能 | 两个 baseline 共用同一套 CLIP 嵌入 |
| 第 2 批 | 06 统一接口：每个 baseline 包装成同一种函数 | 第 1 批之后 | 09 删除实验要调用 |
| 第 2 批 | 05 分类体系的工具部分 | 等 02 的物体列表 | — |
| 第 3 批 | Embedding Atlas 能否接入 demo 当覆盖地图 | 能，但不急 | 11 Demo |
| 第 3 批 | CLIP–VLM 混合方案 | 最后做 | 属于 extension |

具体日期两人商量后填在这里。

## 04 指令解析 / 任务归并

- **主要参考：DROID 论文本身的做法**（https://arxiv.org/abs/2403.12945）。论文先从指令中抽取动词，再用 GPT 去重合并，得到 86 种 tasks/verbs。我们的任务组应尽量和它的口径一致。
- 其他参考：
  - Open X-Embodiment 用 PaLM 从指令中抽取物体和技能（https://arxiv.org/abs/2310.08864，Fig. 2(d)(e)）。
  - BridgeData V2 对 task 和 skill 做了区分。
  - spaCy 依存句法分析：https://spacy.io/usage/linguistic-features#dependency-parse
- **我们的版本**：用开源 LLM 代替 GPT 或 PaLM。另外用 spaCy 做一个规则版本作为对照。
- **输入**：`manifest.parquet` 里的 `language_instruction`。其中 3000 条主样本有指令；250 条失败样本没有指令（`no_task=True`），跳过。
- **输出**：
  - `task_table.parquet`：每个 episode 一行，字段为 `episode_index, verb, object, task_group`。
  - 一页说明：任务组的数量分布、归并规则、LLM 用的 prompt、抽查 50 条的准确率。
- **注意**：task_group 的粒度直接决定缺口矩阵的样子。太细，每个格子都很少；太粗，又看不出区别。建议先按动词归并，再看是否需要加上物体。
- **作为 baseline 的含义**：它只能发现任务层面的缺口，比如"开抽屉"整体偏少，但看不出"暗光下开抽屉"偏少。

## 06 CLIP 聚类 + CLIP 文字匹配

- **聚类**：参考 FiftyOne 在 Open X-Embodiment 上做的数据地图（CLIP 嵌入 + UMAP）。需要找到它的 demo notebook，确认 CLIP 版本、帧、UMAP 参数和聚类算法。博客：https://voxel51.com/blog/open-x-embodiment-fiftyone-data-curation
- **文字匹配**：用 CLIP 原论文的 zero-shot 做法（https://arxiv.org/abs/2103.00020），工具用 open_clip（https://github.com/mlfoundations/open_clip）。
- **硬性要求**：
  1. 模型用 `ViT-L-14-quickgelu`，权重为 `pretrained="openai"`。不要用 `ViT-L-14`，否则嵌入有偏差，baseline 会被削弱。
  2. 输入和 VLM 完全一致：同样的 3250 个片段、同样的帧。多帧怎么合成一个嵌入要说明理由，每一帧的嵌入也要保存。
  3. 文字匹配的条件描述要覆盖我们的字段（见 [fields_v1.md](fields_v1.md)），每个条件写 3–5 种措辞，取平均。
- **输出**：
  - `clip_embeddings`：每个片段的向量，加上每一帧的向量。
  - `clip_text_scores`：片段 × 条件描述的相似度矩阵。
  - `clip_clusters`：每个片段的簇编号和 UMAP 二维坐标。
  - 规则草案：两个 baseline 分别"怎样算发现了缺口"。
- 背景：FAKTUAL（https://arxiv.org/abs/2603.11634）报告 ViT 嵌入区分不出光照条件，这是我们主假设的依据之一。

## 数据怎么拿：自己下载

1. 数据集：HF 上的 `XinxuanLuM/droid_360p`，需要你自己的 HF token。
2. 片段清单：Yifei 提供 `manifest.parquet` 和它的校验和。拿到后先核对校验和，保证我们用的是同一批片段。
3. 帧：用和 Yifei 相同的抽帧脚本，取 exterior_1_left 相机、片段时长 5/35/65/95% 处的 4 帧。脚本定稿后放进 [01_env_data](../01_env_data/)。

> 说明：`building` 字段是 DROID 元数据里的**采集地点**名称，比如 TRI、KAIST、BAIR，不一定是一栋楼。

## 同步

- 每做完一件事，在 [progress/lingwei.md](../progress/lingwei.md) 顶部记一条，并更新 README 表格里你那几行的状态。
