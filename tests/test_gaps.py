"""Unit tests for the gap rule (src/roboeye/gaps.py) on small synthetic datasets with known answers."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from roboeye import Category, GapRule, bh_qvalues, binom_cdf, compute_gaps


# ---------- binomial tail ----------
@pytest.mark.parametrize("k,n,p", [(0, 10, 0.1), (1, 107, 0.107), (5, 50, 0.3), (50, 50, 0.5), (3, 3, 0.9)])
def test_binom_cdf_matches_scipy(k, n, p):
    assert binom_cdf(k, n, p) == pytest.approx(stats.binom.cdf(k, n, p), rel=1e-9, abs=1e-12)


def test_binom_cdf_edge_probabilities():
    assert binom_cdf(0, 10, 0.0) == 1.0
    assert binom_cdf(9, 10, 1.0) == 0.0
    assert binom_cdf(10, 10, 1.0) == 1.0


def test_binom_cdf_rejects_negative():
    with pytest.raises(ValueError):
        binom_cdf(-1, 10, 0.5)


# ---------- Benjamini-Hochberg ----------
def test_bh_matches_scipy():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert np.allclose(bh_qvalues(p), stats.false_discovery_control(p, method="bh"))


def test_bh_keeps_order_and_bounds():
    p = np.array([0.5, 0.01, 0.2])
    q = bh_qvalues(p)
    assert q.shape == p.shape and (q >= p - 1e-12).all() and (q <= 1).all()
    assert q[1] == q.min()


def test_bh_empty_and_invalid():
    assert bh_qvalues([]).size == 0
    with pytest.raises(ValueError):
        bh_qvalues([0.1, np.nan])
    with pytest.raises(ValueError):
        bh_qvalues([1.2])


# ---------- rule parameters ----------
@pytest.mark.parametrize("kw", [dict(threshold=0), dict(threshold=1.5), dict(min_expected=0), dict(alpha=1)])
def test_gap_rule_rejects_bad_parameters(kw):
    with pytest.raises(ValueError):
        GapRule(**kw)


# ---------- compute_gaps on synthetic data ----------
def make_clips(rows):
    """rows: (site, task, table_level, n). Geometry is filled with a constant level."""
    out, ep = [], 0
    for site, task, lvl, n in rows:
        for _ in range(n):
            out.append(
                dict(
                    episode_index=ep,
                    batch="toy",
                    site=site,
                    task_group=task,
                    vlm_32b__table_appearance=lvl,
                    objective__elevation="typical",
                )
            )
            ep += 1
    return pd.DataFrame(out)


def cell(G, task, level, cond="table_appearance"):
    r = G[(G.task == task) & (G.level == level) & (G.condition == cond)]
    assert len(r) == 1
    return r.iloc[0]


def test_expected_is_task_size_times_overall_share():
    # 100 clips overall, 20% patterned; task "open" has 50 clips -> expected 10
    C = make_clips(
        [("A", "open", "plain_light", 50), ("A", "pick", "plain_light", 30), ("A", "pick", "textured_or_patterned", 20)]
    )
    r = cell(compute_gaps(C, "vlm_32b"), "open", "textured_or_patterned")
    assert r.expected == pytest.approx(10.0)
    assert r.observed == 0 and r.gap


def test_gap_not_explained_by_site():
    # Both sites have patterned tables for other tasks, but "open" never gets them -> real gap.
    rows = []
    for s in ("A", "B"):
        rows += [
            (s, "open", "plain_light", 40),
            (s, "pick", "plain_light", 40),
            (s, "pick", "textured_or_patterned", 40),
        ]
    r = cell(compute_gaps(make_clips(rows), "vlm_32b"), "open", "textured_or_patterned")
    assert r.gap and r.q < 0.05
    assert r.category == Category.NOT_EXPLAINED_BY_SITE.value


def test_gap_caused_by_site():
    # "press" happens only at site A, which rarely has patterned tables; site B is mostly patterned.
    C = make_clips(
        [
            ("A", "press", "plain_light", 58),
            ("A", "press", "textured_or_patterned", 2),
            ("A", "pick", "plain_light", 55),
            ("A", "pick", "textured_or_patterned", 5),
            ("B", "pick", "textured_or_patterned", 120),
        ]
    )
    r = cell(compute_gaps(C, "vlm_32b"), "press", "textured_or_patterned")
    assert r.gap and r.q < 0.05
    assert r.ratio_site >= 0.25
    assert r.category == Category.SITE_CAUSED.value


def test_small_cells_are_not_judged():
    C = make_clips(
        [("A", "hang", "plain_light", 8), ("A", "pick", "plain_light", 50), ("A", "pick", "textured_or_patterned", 50)]
    )
    r = cell(compute_gaps(C, "vlm_32b"), "hang", "textured_or_patterned")
    assert r.expected < 5 and not r.gap and np.isnan(r.p)


def test_not_enough_evidence_when_not_significant():
    # below the threshold, but not significant at a very strict alpha -> "not enough evidence"
    rows = [("A", f"t{i}", "plain_light", 40) for i in range(30)] + [("A", "pick", "textured_or_patterned", 200)]
    rows += [("A", "rare", "plain_light", 58), ("A", "rare", "textured_or_patterned", 2)]
    G = compute_gaps(make_clips(rows), "vlm_32b", rule=GapRule(alpha=1e-6))
    r = cell(G, "rare", "textured_or_patterned")
    assert r.gap and r.category == Category.NOT_ENOUGH_EVIDENCE.value


def test_task_inherent_combination():
    out = []
    for i in range(120):
        out.append(
            dict(
                episode_index=i,
                batch="toy",
                site="A",
                task_group="stack" if i < 40 else "pick",
                vlm_32b__distractors="many" if i < 40 else ("few" if i % 2 else "some"),
            )
        )
    r = cell(compute_gaps(pd.DataFrame(out), "vlm_32b"), "stack", "few", cond="distractors")
    assert r.gap and r.category == Category.IMPLIED_BY_TASK.value


def test_batches_filter_and_merge():
    A = make_clips([("A", "open", "plain_light", 50), ("A", "pick", "textured_or_patterned", 50)])
    B = make_clips([("B", "open", "textured_or_patterned", 50), ("B", "pick", "plain_light", 50)])
    B["episode_index"] += 1000
    B["batch"] = "toy2"
    C = pd.concat([A, B])
    assert cell(compute_gaps(C, "vlm_32b", ["toy"]), "open", "textured_or_patterned").gap
    assert not cell(compute_gaps(C, "vlm_32b", ["toy", "toy2"]), "open", "textured_or_patterned").gap


def test_unknown_tool_is_rejected():
    with pytest.raises(ValueError):
        compute_gaps(make_clips([("A", "open", "plain_light", 10)]), "gpt")
