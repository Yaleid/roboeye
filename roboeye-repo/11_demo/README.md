# 11 Demo / 界面

- **负责**：Yifei
- **状态**：🟡 初版可运行，等最终数据（12/8）

## 作用
展示“工具”：数据集维护者用它找出“某个任务在某种条件下几乎没有数据”的缺口，看原因和补采建议。
只读取提前算好的文件，不调用任何模型。功能说明见《RoboEye Demo 需求说明》。

| 标签页 | 内容 |
|---|---|
| ① 只看任务 | 17 个任务大类的数量 |
| ② 缺口矩阵 | 任务 × 条件档位热力图；可切换标签工具（32B / LoRA / CLIP）和数据批次；显示人工抽查准确度 |
| ③ 缺口详情 | 实际 / 期望、q 值、按地点调整、归类（真缺口 / 地点造成 / 任务本身决定 / 证据不够）、原因、建议、示例片段 |
| ④ 工具对比 | 人工抽查准确度、成本、各工具找出的缺口重合度、新地点上的一致率 |
| ⑤ 片段浏览 | 按任务 / 条件筛选，看 4 帧和各工具标签（含人工标注） |
| ⑥ 覆盖地图 | CLIP 向量的 UMAP（有数据时） |

## 运行
```bash
cd roboeye-repo/11_demo
pip install -r requirements.txt
streamlit run app.py
```

## 数据
放在 `11_demo/data/`（不进仓库，见下）。在集群上导出：
```bash
bash scripts/in_env.sh python scripts/make_demo_data.py
tar -czf share/demo_data.tar.gz -C demo data
```
下载后解压到 `11_demo/`（得到 `11_demo/data/`）。文件格式见 `scripts/make_demo_data.py` 开头的说明。
