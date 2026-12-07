import argparse
from pathlib import Path

import numpy as np
import open_clip
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F


MODEL = "ViT-L-14-quickgelu"

PROMPTS = {
    "lighting__too_dark": (
        "a dimly lit robot workspace",
        "a tabletop with deep shadows obscuring objects",
        "an underexposed work area where object edges are hard to see",
    ),
    "lighting__normal": (
        "a normally lit robot workspace",
        "a tabletop with clearly visible objects",
        "a work area where object colors and edges are clearly visible",
    ),
    "camera_elevation__low": (
        "a low side view of a robot workspace",
        "a near-horizontal view across a tabletop",
        "a robot workspace seen from just above table height",
    ),
    "camera_elevation__common": (
        "an oblique view of a robot workspace",
        "a tabletop seen from a moderately raised camera",
        "a robot work area seen at a moderate downward angle",
    ),
    "camera_elevation__high": (
        "a high overhead view of a robot workspace",
        "a steep downward view of a tabletop",
        "a robot work area viewed from far above",
    ),
    "target_reach__near": (
        "a robot grasping an object close to its base",
        "a short reach to a nearby object",
        "a robot arm reaching a target just in front of its base",
    ),
    "target_reach__medium": (
        "a robot grasping an object at a moderate distance from its base",
        "a robot arm reaching partway across its workspace",
        "a target at an intermediate reach distance from the robot base",
    ),
    "target_reach__far": (
        "a robot grasping an object far from its base",
        "a long reach across a robot workspace",
        "a robot arm extending to grasp a distant target",
    ),
    "target_placement__on_surface": (
        "a target object resting flat on the tabletop",
        "a robot handling an item on the table surface",
        "an object initially sitting directly on the work surface",
    ),
    "target_placement__in_container": (
        "a target object inside a container",
        "a robot handling an item inside a bowl or box",
        "an object initially located inside a tray, bin, or drawer",
    ),
    "target_placement__elevated": (
        "a target object initially resting on a raised shelf",
        "an object raised above the tabletop",
        "a target object initially stacked on top of another object",
    ),
    "distractors__few": (
        "a robot workspace with at most two other movable objects",
        "a mostly clear tabletop around the target object",
        "a robot work surface with almost no other movable items",
    ),
    "distractors__some": (
        "a robot workspace with three to six other movable objects",
        "a tabletop with a moderate number of objects around the target",
        "a robot work surface with several other movable items",
    ),
    "distractors__many": (
        "a robot workspace with seven or more other movable objects",
        "a crowded tabletop with many objects around the target",
        "a cluttered robot work surface full of movable items",
    ),
    "table_appearance__plain_light": (
        "a light-colored, plain tabletop",
        "a uniformly pale work surface",
        "a solid light-colored table with no visible pattern",
    ),
    "table_appearance__plain_dark": (
        "a dark-colored, plain tabletop",
        "a uniformly dark work surface",
        "a solid dark-colored table with no visible pattern",
    ),
    "table_appearance__textured_or_patterned": (
        "a tabletop with a visible pattern",
        "a work surface with prominent wood grain",
        "a tabletop with marble veining, checks, or patterned cloth",
    ),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embeddings", type=Path, default=Path("data/clip_embeddings.parquet")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/clip_text_scores.parquet")
    )
    parser.add_argument("--weights", default="openai")
    args = parser.parse_args()

    table = pq.read_table(
        args.embeddings, columns=["episode_index", "episode_embedding"]
    )
    if not table.num_rows:
        parser.error("The embeddings file contains no episodes")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = open_clip.create_model(MODEL, pretrained=args.weights, device=device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(MODEL)
    labels = list(PROMPTS)

    images = torch.as_tensor(
        np.asarray(table["episode_embedding"].to_pylist(), dtype=np.float32),
        device=device,
    )
    prompts = [prompt for label in labels for prompt in PROMPTS[label]]
    tokens = tokenizer(prompts).to(device)

    with torch.inference_mode():
        images = F.normalize(images, dim=-1)
        text = F.normalize(model.encode_text(tokens).float(), dim=-1)
        scores = (images @ text.T).reshape(table.num_rows, len(labels), 3)
        mean_scores = scores.mean(dim=-1).cpu().numpy()

    columns = {"episode_index": table["episode_index"]}
    for index, label in enumerate(labels):
        columns[label] = pa.array(mean_scores[:, index], type=pa.float32())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), args.output)
    print(f"Saved {table.num_rows} episode(s) x {len(labels)} scores to {args.output}")


if __name__ == "__main__":
    main()