import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def load_baseline(parquet_path, remaining_episode_ids):
    """Return the selected baseline rows and any missing episode IDs."""
    table = pq.read_table(parquet_path)
    ids = table["episode_index"].to_pylist()
    available = set(ids)
    if None in available or len(ids) != len(available):
        raise ValueError(f"{parquet_path}: episode_index must be unique and non-null")

    remaining = list(dict.fromkeys(remaining_episode_ids))
    selected = pa.array(remaining, type=table.schema.field("episode_index").type)
    rows = table.filter(pc.is_in(table["episode_index"], value_set=selected))
    missing = [episode_id for episode_id in remaining if episode_id not in available]
    return rows, missing