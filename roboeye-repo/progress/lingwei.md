# Lingwei 的进度

> 最新的写在最上面。每条：做了什么 / 结果在哪 / 卡在哪 / 下一步。
> 负责的部分：[04 任务归并](../04_task_parsing/)、[05 分类体系（工具）](../05_taxonomy/)、[06 Baselines](../06_baselines/)。要求见 [docs/division_lingwei.md](../docs/division_lingwei.md)。

## 模板（复制到下面使用）

```
## 12/x
- 完成：
- 结果在：
- 卡在：
- 下一步：
- 需要 Yifei：
```

## 12/8
- 下午：按 12/8 新框架把 slides 改成 10 页 + demo（图多字少），换上 12/8 的 figC、figD，加入新地点元数据、LoRA 第二个种子和错误分析（杂物混淆矩阵）。PDF / PPTX / 讲稿已更新到 [12_report/slides/](../12_report/slides/)。还差：第 7 页换网站缺口矩阵截图（Yifei）。
- 完成：12/9 presentation 的 slides 草稿（17 页，英文，每页有讲稿和建议用时，按 15 分钟、其中 demo 2.5 分钟安排）。结构：问题 → 数据 → 打标签的工具（Qwen3-VL 32B/8B/4B、LoRA 4B、CLIP、几何用元数据）→ human300 准确率 → LoRA 和 32B 对比 → 缺口矩阵 → 关键缺口“开 × 高视角” → 删除实验 → 新地点重复验证 → 成本 → 结论和局限 → demo。
- 结果在：[12_report/slides/](../12_report/slides/)（PDF 和 PPTX 快照、大纲和讲稿）；在线可编辑版本的链接写在那里的 README 里。
- 卡在：figC、figD 用的是 `results/figures_pre/` 的 12/7 版本；README 说 12/8 会更新（figC 的 open × high 一行、figD 的 seed2 区间），还没推上来。
- 下一步：等新图替换后定稿；彩排计时；之后写最终报告（12/15）。
- 需要 Yifei：推更新后的 figC、figD；确认 demo 的演示顺序（slides 最后一页的讲稿里写了建议：缺口矩阵 → 缺口详情 → 覆盖地图）。

