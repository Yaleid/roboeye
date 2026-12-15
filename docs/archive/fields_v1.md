# RoboEye 条件字段定义 v1.2（12/1 v1 → 12/3 v1.1 → 12/4 v1.2）

> 修订记录（依据见 [exp_frames_fields.md](exp_frames_fields.md)）：
> - **v1.2（12/4）**：光照删除"过亮/反光"档，只留两档；视角、远近不再由 VLM 判断，改用元数据（相机外参、机器人状态）；光照改为 32B 单独一次调用、先写观察再判断。
> - **v1.1（12/3）**：远近改为"手臂伸多长"；放置的客观参照定为抓取高度；光照与 prompt 的写法统一；视角改为相对标准；outcome 不再优化。
>
> 定义原则：不追求分得细，而是抓住**对机器人真正有影响的那个点**；每档要能从画面直接看出来；能算的用客观指标检验。判断依据原样写进模型 prompt 和人工标注页面。

## 通用规则

- 每个字段都有 `unclear`。
- **目标物体**：第 1 帧和最后一帧相比，位置或状态发生了变化的物体（模型看不到指令）。
- 某一档占比超过 90% 的字段没有区分度。
- prompt 只在开发集（400 个）上调；最终结果在 human300 上报告。
- 每个片段用 exterior_1_left 相机的 4 帧（5/35/65/95%）。

## 一、条件字段（进入缺口矩阵）

| 字段 | 来源 | 档位 | 判断依据 / 计算方式 |
|---|---|---|---|
| 光照 `lighting` | **VLM**（32B，单独调用，先写观察） | `too_dark` / `normal` | 太暗：工作区有大块暗区，物体边缘或颜色看不清。深色台面或背景、但物体清楚，算正常。只看台面和物体，不看墙和背景 |
| 视角 `camera_elevation` | **元数据**：外参俯仰角 `pitch_xyz` | 低 < 10° ≤ 常见 ≤ 40° < 高 | 分界 = 全体第 10 / 90 百分位；欧拉角约定为外旋 xyz（已用图片核对） |
| 远近 `target_reach` | **元数据**：夹爪第一次闭合时末端到底座的水平距离 `reach_dist` | 近 < 0.45 m ≤ 中 ≤ 0.72 m < 远 | 分界 = 第 10 / 90 百分位；没有抓取动作的片段（推、擦）为 unclear |
| 放置 `target_placement` | VLM | `on_surface` / `in_container` / `elevated` | 目标物体开始时：平放在台面 / 在碗、锅、抽屉、篮子、盒子、水槽里 / 在架子、吊柜里或叠在别的物体上。"在高处"可用抓取高度 `z_grasp` 检验 |
| 干扰物 `distractors` | VLM | `few` 0–2 / `some` 3–6 / `many` 7+ | 第 1 帧中除目标外的可移动物体数；不算机器人、固定家电、墙 |
| 桌面外观 `table_appearance` | VLM | `plain_light` / `plain_dark` / `textured_or_patterned` | 纯色浅色 / 纯色深色（黑、深灰、深木色）/ 明显木纹、大理石纹、桌布图案、格子 |

光照、放置、干扰物、桌面外观的最终准确率用 human300 人工标注报告。

## 二、附带字段（VLM 输出，不单独人工评测）

- `objects`：第 1 帧所有可移动物体（名称、颜色、材质 ordinary / transparent / reflective / deformable、是否被移动）。用于分类体系归纳（05）和干扰物自洽检查。
- `target_object`：目标物体名称，或 none。
- `scene_type`：kitchen（含茶水间）/ office_or_lab / home_other / other。
- `attempted_task`、`outcome`：outcome 与 DROID 成功标签对比，只报告（32B balanced accuracy 0.51）。
- `other_notes`：20 词以内的其他条件。

## 三、删除的字段和档位

| 内容 | 理由 |
|---|---|
| 光照"过亮/反光"档 | 人工 45 个里 0 个，模型 1–3% |
| VLM 判断视角、远近 | 所有 prompt 变体都不达标（见实验记录 2.2、2.3），改用元数据 |
| v0 的 `surface`、`lighting_issue`、`robot_base_in_image`、`clutter` | 意义不大、无信息量，或已被新字段替代 |
