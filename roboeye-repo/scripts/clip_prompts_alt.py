"""CLIP 换一套提示词再打分, 检验 "CLIP 输是不是因为 Lingwei 的提示词写得不好"。
新的一套用 CLIP 原论文的做法: 简短的类别名 x 多个通用模板 ("a photo of a {}." 等, 不含明暗字眼), 全部取平均。
图像向量直接用已经算好的 data/clip_embeddings.parquet (同一模型 ViT-L-14-quickgelu / openai), 只需要编码文字, CPU 就行。
输出列名和 Lingwei 的 clip_text_scores.parquet 完全一样, 可以直接给 eval_clip.py --scores 用。
输出: data/clip_text_scores_alt.parquet (加 --suffix _cosmos 则读写新数据的文件)
用法: python scripts/clip_prompts_alt.py"""
import argparse
import os

import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn.functional as F

RE = os.environ["RE"]
ap = argparse.ArgumentParser()
ap.add_argument("--suffix", default="")
args = ap.parse_args()
TEMPLATES = ["a photo of a {}.", "a photo of the {}.", "a blurry photo of a {}.", "a cropped photo of the {}.",
             "a low resolution photo of a {}.", "a close-up photo of a {}."]
CLASSES = {
    "lighting__too_dark": ["dark room", "dimly lit scene", "poorly lit table", "dark workspace"],
    "lighting__normal": ["well-lit room", "brightly lit scene", "well-lit table", "bright workspace"],
    "camera_elevation__low": ["table seen from the side", "table at eye level"],
    "camera_elevation__common": ["table seen at an angle", "table seen from slightly above"],
    "camera_elevation__high": ["table seen from above", "top-down view of a table"],
    "target_reach__near": ["object right next to a robot arm", "object close to the robot"],
    "target_reach__medium": ["object at arm's length from a robot", "object in the middle of the table"],
    "target_reach__far": ["object far from the robot arm", "object at the far end of the table"],
    "target_placement__on_surface": ["object lying on a table", "item on a tabletop"],
    "target_placement__in_container": ["object inside a bowl", "object inside a box", "object in a drawer"],
    "target_placement__elevated": ["object on a shelf", "object stacked on another object"],
    "distractors__few": ["nearly empty table", "clean tidy table", "table with one object"],
    "distractors__some": ["table with a few objects", "table with several items"],
    "distractors__many": ["cluttered table", "messy table with many objects", "table covered with items"],
    "table_appearance__plain_light": ["white table", "light-colored table", "light gray table"],
    "table_appearance__plain_dark": ["black table", "dark table", "dark gray table"],
    "table_appearance__textured_or_patterned": ["wooden table", "table with wood grain", "marble table",
                                                "patterned tablecloth"],
}
E = pd.read_parquet(f"{RE}/data/clip_embeddings{args.suffix}.parquet", columns=["episode_index", "episode_embedding"])
img = F.normalize(torch.tensor(np.asarray(E["episode_embedding"].to_list(), dtype=np.float32)), dim=-1)
model = open_clip.create_model("ViT-L-14-quickgelu", pretrained="openai", device="cpu").eval()
tok = open_clip.get_tokenizer("ViT-L-14-quickgelu")
out = {"episode_index": E["episode_index"].to_numpy()}
with torch.inference_mode():
    for label, names in CLASSES.items():
        prompts = [t.format(n) for n in names for t in TEMPLATES]
        txt = F.normalize(model.encode_text(tok(prompts)).float(), dim=-1)
        out[label] = (img @ txt.T).mean(1).numpy().astype(np.float32)
        print(f"{label}: {len(prompts)} 句")
path = f"{RE}/data/clip_text_scores_alt{args.suffix}.parquet"
pd.DataFrame(out).to_parquet(path, index=False)
print("写入:", path)
