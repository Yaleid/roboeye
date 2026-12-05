# 02 VLM 条件标注

- **负责**：Yifei
- **状态**：🟡（字段和帧数已定，见 [实验记录](../docs/exp_frames_fields.md)；光照全量标注在跑）

## 作用
按 [字段定义 v1](../docs/fields_v1.md) 写 prompt，由 Qwen3-VL-32B（teacher）给每个片段打条件标签。模型看不到指令，避免泄露成功与否。

## 输入
manifest + 帧

## 输出
每个片段一行 JSON 标签：lighting、camera_elevation、target_reach / target_placement、distractors、table_appearance，以及附带字段

## 代码和结果
（定稿后放在这里）
