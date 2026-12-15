"""Agreement metrics used to check labels against human labels."""

import numpy as np
import pandas as pd


def cohen_kappa(a, b) -> float:
    """Cohen's kappa between two label sequences; pairs where either side is missing are dropped."""
    df = pd.DataFrame({"a": list(a), "b": list(b)}).dropna()
    if df.empty:
        return float("nan")
    po = (df["a"] == df["b"]).mean()
    pa, pb = df["a"].value_counts(normalize=True), df["b"].value_counts(normalize=True)
    pe = sum(pa.get(k, 0) * pb.get(k, 0) for k in set(pa.index) | set(pb.index))
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def bootstrap_ci(a, b, groups, stat=cohen_kappa, n_boot: int = 1000, seed: int = 0, level: float = 0.95):
    """Cluster bootstrap CI: resample whole groups (e.g. scenes), since clips of one scene are not independent."""
    df = pd.DataFrame({"a": list(a), "b": list(b), "g": list(groups)})
    keys = df["g"].unique()
    by = {k: d for k, d in df.groupby("g")}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        s = pd.concat([by[k] for k in rng.choice(keys, size=len(keys), replace=True)])
        vals.append(stat(s["a"], s["b"]))
    lo, hi = np.nanpercentile(vals, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)
