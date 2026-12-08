import argparse
from pathlib import Path

import numpy as np
import open_clip
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-root", type=Path, default=Path("pictures")) # Change the default path to your frames directory
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/clip_embeddings.parquet"))
    parser.add_argument("--weights", default="openai")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    manifest = pq.read_table(args.manifest, columns=["episode_index"])
    episode_ids = manifest["episode_index"].to_pylist()[:args.limit]
    if not episode_ids:
        parser.error("The manifest contains no episodes")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14-quickgelu",
        pretrained=args.weights,
        device=device,
    )
    model.eval()

    frame_vectors = []
    episode_vectors = []

    for episode_id in episode_ids:
        images = []
        for index in range(4):
            path = args.frames_root / str(episode_id) / f"{index}.jpg"
            if not path.is_file():
                raise FileNotFoundError(f"Episode {episode_id}: missing {path}")

            with Image.open(path) as image:
                images.append(preprocess(image.convert("RGB")))

        batch = torch.stack(images).to(device)
        with torch.inference_mode():
            frames = F.normalize(model.encode_image(batch).float(), dim=-1)
            episode = F.normalize(frames.mean(dim=0), dim=0)

        frame_vectors.append(frames.cpu().numpy())
        episode_vectors.append(episode.cpu().numpy())

    frame_array = np.stack(frame_vectors)
    episode_array = np.stack(episode_vectors)
    embedding_dim = frame_array.shape[-1]

    frame_lists = pa.FixedSizeListArray.from_arrays(
        pa.array(frame_array.reshape(-1), type=pa.float32()),
        embedding_dim,
    )
    episode_lists = pa.FixedSizeListArray.from_arrays(
        pa.array(episode_array.reshape(-1), type=pa.float32()),
        embedding_dim,
    )

    table = pa.table({
        "episode_index": pa.array(episode_ids, type=pa.int64()),
        "frame_embeddings": pa.FixedSizeListArray.from_arrays(frame_lists, 4),
        "episode_embedding": episode_lists,
    })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.output)
    print(f"Saved {table.num_rows} episode(s) to {args.output}")


if __name__ == "__main__":
    main()
