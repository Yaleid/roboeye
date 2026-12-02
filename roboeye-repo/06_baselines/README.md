# 06 Baselines

- **负责**：Lingwei
- **状态**：⬜

## 作用
CLIP 聚类、CLIP 文字匹配两个 baseline（模型用 `ViT-L-14-quickgelu`，权重 `openai`），最后和 04 一起包装成统一接口，供 09 删除实验调用。详见 [分工说明](../docs/division_lingwei.md)。

## 输入
manifest + 帧（和 VLM 用同样的片段和帧）

## 输出
`clip_embeddings`、`clip_text_scores`、`clip_clusters`（含 UMAP 坐标）+ 每个 baseline"怎样算发现缺口"的规则

## 代码和结果
（定稿后放在这里）
