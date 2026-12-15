"""Gap statistics: one rule, used by the demo, the reproduction script and the tests.

For every task x condition-level cell of a dataset:
    expected   = clips of the task  x  share of the level in the whole dataset
    candidate  = expected >= min_expected  and  observed / expected < threshold
    p          = one-sided binomial P(X <= observed | n = task clips, p = level share)
    q          = Benjamini-Hochberg over all testable cells (expected >= min_expected)
    E_site     = sum over sites of (task clips at site x level share at that site)
A candidate gap is then classified (schema.Category):
    implied_by_task        listed in schema.TASK_INHERENT
    not_enough_evidence    q >= alpha
    site_caused            observed / E_site >= threshold (the site mix explains it)
    not_explained_by_site  otherwise
"""

from dataclasses import dataclass
from math import comb, exp, log

import numpy as np
import pandas as pd

from .schema import CONDITIONS, TASK_INHERENT, Category, label_column


@dataclass(frozen=True)
class GapRule:
    threshold: float = 0.25  # observed / expected below this is a candidate gap
    min_expected: float = 5.0  # cells expecting fewer clips are not judged
    alpha: float = 0.05  # BH-corrected significance level

    def __post_init__(self):
        if not 0 < self.threshold < 1:
            raise ValueError("threshold must be in (0, 1)")
        if self.min_expected <= 0:
            raise ValueError("min_expected must be positive")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), computed in log space (no scipy needed)."""
    if n < 0 or k < 0:
        raise ValueError("n and k must be non-negative")
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    k = min(int(k), n)
    return min(1.0, sum(exp(log(comb(n, i)) + i * log(p) + (n - i) * log(1 - p)) for i in range(k + 1)))


def bh_qvalues(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), same order as the input."""
    p = np.asarray(p, dtype=float)
    if p.size == 0:
        return p
    if np.isnan(p).any() or (p < 0).any() or (p > 1).any():
        raise ValueError("p-values must be in [0, 1] without NaN")
    order = p.argsort()
    ranked = p[order] * p.size / np.arange(1, p.size + 1)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1]
    return np.clip(q, 0, 1)


def compute_gaps(clips: pd.DataFrame, tool: str = "vlm_32b", batches=None, rule: GapRule = GapRule()) -> pd.DataFrame:
    """All task x condition-level cells of ``clips`` (optionally restricted to ``batches``, merged).

    Returns one row per cell with columns: condition, level, task, task_n, observed, expected, ratio,
    gap, p, q, E_site, ratio_site, sites, category (None unless gap).
    """
    C = clips if batches is None else clips[clips["batch"].isin(list(batches))]
    rows = []
    for cond in CONDITIONS:
        col = label_column(cond, tool)
        if col not in C or C[col].notna().sum() == 0:
            continue
        sub = C[C[col].notna()]
        share = sub[col].value_counts(normalize=True)
        share_site = sub.groupby("site")[col].value_counts(normalize=True)
        for task, stt in sub.groupby("task_group"):
            cnt = stt[col].value_counts()
            n_site = stt.groupby("site").size()
            for lvl, p in share.items():
                e = len(stt) * p
                o = int(cnt.get(lvl, 0))
                es = float(sum(n * share_site.get((s, lvl), 0.0) for s, n in n_site.items()))
                testable = e >= rule.min_expected
                rows.append(
                    dict(
                        condition=cond,
                        level=lvl,
                        task=task,
                        task_n=len(stt),
                        observed=o,
                        expected=e,
                        ratio=o / e if e else np.nan,
                        gap=bool(testable and o / e < rule.threshold),
                        p=binom_cdf(o, len(stt), p) if testable else np.nan,
                        E_site=es,
                        ratio_site=o / es if es else np.nan,
                        sites=", ".join(f"{s} {n}" for s, n in n_site.sort_values(ascending=False).items()),
                    )
                )
    G = pd.DataFrame(rows)
    if G.empty:
        return G
    m = G["p"].notna()
    G["q"] = np.nan
    G.loc[m, "q"] = bh_qvalues(G.loc[m, "p"].to_numpy())

    def classify(r):
        if not r.gap:
            return None
        if (r.condition, r.level, r.task) in TASK_INHERENT:
            return Category.IMPLIED_BY_TASK.value
        if pd.isna(r.q) or r.q >= rule.alpha:
            return Category.NOT_ENOUGH_EVIDENCE.value
        return Category.SITE_CAUSED.value if r.ratio_site >= rule.threshold else Category.NOT_EXPLAINED_BY_SITE.value

    G["category"] = G.apply(classify, axis=1)
    return G
