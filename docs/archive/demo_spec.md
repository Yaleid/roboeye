# Demo 说明（给 11_demo，12/6 起草）

> presentation 共 15 分钟，demo 在其中，约 **2.5 分钟**；presentation 和 demo **分开评分**。
> 课程要求：**强烈偏好现场运行**（录屏只作备份，得分更低）；界面**简单、稳定、响应快**；**功能多不等于分高**。

## 1. demo 要讲清楚的一句话

> 只看任务标签，"开抽屉"有几百条，看起来够了；加上 VLM 标出的条件后，才发现"暗光下开抽屉"几乎没有。只看指令的方法发现不了这种缺口。

## 2. 界面（按讲解顺序；前 4 个是 12/9 必须的）

| # | 界面 | 内容 | 必须 |
|---|---|---|---|
| 1 | 只看任务 | 任务组的片段数柱状图（指令解析 baseline 的视角）："看起来都够" | ✅ |
| 2 | 缺口矩阵 | 任务组 × 条件的热力图；下拉选条件（光照 / 视角 / 远近 / 桌面外观 / 干扰物）；候选缺口标红 | ✅ |
| 3 | 缺口详情 | 点一个格子：实际片段数 vs 期望片段数；该条件下的示例片段（4 帧缩略图）；这些片段来自哪些采集地点（小柱状图）；一句根据统计数字写的原因 | ✅ |
| 4 | 删除模拟器 | 选 "任务组 × 条件档位"，滑块选删除比例（0–100%），按钮"检测"：并排显示 **我们的方法 / 只看指令** 能否报出这个缺口（有 CLIP 结果就加一列） | ✅ 最重要 |
| 5 | 片段浏览 | 按条件筛选，看 4 帧 + 标签；在 human300 里的片段同时显示人工标注 | 可选 |
| 6 | 覆盖地图 | CLIP 嵌入 + UMAP 散点图，按条件上色 | 可选 |

## 3. 技术要求

- Streamlit 单页面（标签页分开），在笔记本上**离线**运行，不连集群、不调用模型。
- 所有数据提前算好放在 `demo/data/`；启动命令：`streamlit run demo/app.py`。
- 数据量：缩略图 3250 个片段 × 4 帧，256 像素宽，约 100–150 MB。
- 准备一段完整操作的录屏作备份。

## 4. 数据接口（先用假数据搭框架，最晚 12/8 换成真实数据）

| 文件 | 列 | 说明 |
|---|---|---|
| `conditions.parquet` | `episode_index, subset, task_group, lighting, elevation, reach, table_appearance, distractors` | 每个片段一行（3000 个有指令的主样本）。lighting: too_dark / normal；elevation: low / typical / high；reach: near / middle / far / unclear；table_appearance: plain_light / plain_dark / textured_or_patterned；distractors: few / some / many |
| `conditions_baseline.parquet` | `episode_index, method, lighting, elevation, reach` | 其他方法（4B、CLIP 等）的预测，删除模拟器对比用 |
| `human300.parquet` | `episode_index, lighting, table_appearance, distractors` | 人工标注（界面 5） |
| `gaps.csv` | `condition, level, task, task_n, observed, expected, ratio, candidate_gap` | 缺口矩阵（界面 2、3） |
| `causes.csv` | `condition, level, n, top_site, top_site_share, ...` | 原因分析（界面 3） |
| `thumbs/<episode_index 6 位>/0-3.jpg` | — | 缩略图 |

**缺口判定规则**（界面 2、4 都用这一条）：某个 "任务 × 档位"，期望 = 该任务片段数 × 该档位在全体中的占比；**期望 ≥ 5 且 实际 / 期望 < 0.25** 记为候选缺口。删除模拟器就是删掉片段后按这条规则重新算。
"只看指令"的方法只知道任务：任务片段数 < 所有任务中位数的 25% 才报警。

## 5. 时间

- 12/7：框架搭好（用假数据，界面 1–4 能点）。
- 12/8：换真实数据，排练，录备份视频。
- 12/9：presentation。
