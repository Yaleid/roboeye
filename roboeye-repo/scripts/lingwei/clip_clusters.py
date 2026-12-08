import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import KMeans
from umap import UMAP


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, default=Path("data/clip_embeddings.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/clip_clusters.parquet"))
    parser.add_argument("--n-clusters", type=int, required=True)
    args = parser.parse_args()

    table = pq.read_table(args.embeddings, columns=["episode_index", "episode_embedding"])
    if table.num_rows < 3:
        parser.error("At least 3 episodes are required")
    if not 2 <= args.n_clusters <= table.num_rows:
        parser.error("--n-clusters must be between 2 and the number of episodes")

    features = np.asarray(table["episode_embedding"].to_pylist(), dtype=np.float32)
    cluster_ids = KMeans(
        n_clusters=args.n_clusters,
        n_init=10,
        random_state=42,
    ).fit_predict(features)

    coordinates = UMAP(
        n_components=2,
        n_neighbors=min(15, table.num_rows - 1),
        min_dist=0.1,
        metric="cosine",
        init="random",
        random_state=42,
        n_jobs=1,
        compatibility_layout=True,
    ).fit_transform(features)

    result = pa.table({
        "episode_index": table["episode_index"],
        "cluster_id": pa.array(cluster_ids, type=pa.int32()),
        "umap_x": pa.array(coordinates[:, 0], type=pa.float32()),
        "umap_y": pa.array(coordinates[:, 1], type=pa.float32()),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(result, args.output)
    print(f"Saved {result.num_rows} episode(s) to {args.output}")


if __name__ == "__main__":
    main()