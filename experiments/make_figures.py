"""Regenerate the four presentation figures from the result files in this repository (CPU, seconds).

    python experiments/make_figures.py                 # writes results/figures/
    python experiments/make_figures.py --out DIR

Figure            Source files
figA_accuracy     demo/data/accuracy.csv (kappa vs 300 human labels), results/extra/1_light_same_fpr.csv
figB_removal      results/removal_v2/summary.csv (removal test, reference = 32B labels, whole cell removed)
figC_replication  demo/data/clips.parquet through src/roboeye (gap ratios at original vs new sites)
figD_lora         demo/data/accuracy.csv, results/human300/eval_human300{,_seed2}.md, demo/data/cost.csv

The slide versions (results/figures_pre/) were drawn from the same numbers; these are the scripted versions.
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from roboeye import DataError, GapRule, compute_gaps, load_bundle

ROOT = Path(__file__).resolve().parent.parent

NICE = {
    ("elevation", "high"): "high viewpoint",
    ("table_appearance", "textured_or_patterned"): "patterned table",
    ("distractors", "many"): "heavy clutter",
    ("distractors", "few"): "little clutter",
    ("reach", "far"): "far reach",
    ("lighting", "too_dark"): "too dark",
}
DARK, LIGHT, PALE, GREY, RED = "#1f4e89", "#4a90d9", "#a9c8ec", "#8c8c8c", "#b03a2e"
plt.rcParams.update(
    {"font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"}
)


def _labels(ax, bars, fmt="{:.2f}", color="black"):
    for b in bars:
        ax.annotate(
            fmt.format(b.get_height()),
            (b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=12,
            color=color,
        )


def _kappa(acc, field, method):
    r = acc[(acc["field"] == field) & (acc["method"] == method)]
    if r.empty:
        raise DataError(f"accuracy table has no row for {field} / {method}")
    return float(r["kappa"].iloc[0])


def fig_accuracy(acc, light, out):
    """Content: VLM >> CLIP (kappa); lighting: share of dark clips caught at equal false-alarm rate."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})
    fields, names = ["table_appearance", "distractors"], ["Table\nappearance", "Clutter"]
    for i, (m, c, lab) in enumerate(
        [("vlm_32b", DARK, "VLM 32B"), ("lora_4b", LIGHT, "VLM 4B LoRA"), ("clip_centered", GREY, "CLIP")]
    ):
        _labels(
            a,
            a.bar(
                [x + (i - 1) * 0.27 for x in range(2)], [_kappa(acc, f, m) for f in fields], 0.27, color=c, label=lab
            ),
        )
    a.set_xticks(range(2), names)
    a.set_ylabel("Agreement with human\n(Cohen's κ)")
    a.set_ylim(0, 0.9)
    a.set_title("Content: VLM ≫ CLIP", loc="left")
    a.legend(frameon=False)
    light = light.set_index("VLM")
    rows = [("vlm_32b", "32B", DARK), ("lora_4b", "4B LoRA", LIGHT), ("vlm_4b", "4B", PALE)]
    for i, (m, _lab, c) in enumerate(rows):
        _labels(b, b.bar(i - 0.18, light.loc[m].iloc[0] * 100, 0.36, color=c), "{:.0f}")
        _labels(b, b.bar(i + 0.18, light.loc[m].iloc[2] * 100, 0.36, color=GREY), "{:.0f}")
    b.set_xticks(range(3), [r[1] for r in rows])
    b.set_ylabel("Too-dark clips caught (%)")
    b.set_ylim(0, 100)
    b.set_title("Lighting: VLM ≥ CLIP", loc="left")
    b.text(
        0.02,
        0.97,
        "blue = VLM, grey = CLIP at\nthe VLM's false-alarm rate",
        transform=b.transAxes,
        va="top",
        fontsize=11,
        color="#555",
    )
    fig.savefig(out / "figA_accuracy_human300.png")
    plt.close(fig)


def fig_removal(summ, out):
    """Removal test: share of removed cells each labeler finds again, by gap threshold."""
    s = summ[(summ["part"] == "B_ref32b") & (summ["frac"] == 1.0)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, cond, title in zip(axes, ["table_appearance", "distractors"], ["Table appearance", "Clutter"]):
        c = s[s["condition"] == cond]
        lora = c[c["method"] == "lora_4b"].sort_values("thr")
        clip_max = c[c["method"].str.startswith("clip")]["recall"].max() * 100
        ax.axhspan(0, clip_max, color="#e3e3e3", zorder=0)
        ax.text(
            0.98,
            0.02,
            f"CLIP: ≤{clip_max:.0f}%, any threshold",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=12,
            color="#444",
        )
        ax.plot(lora["thr"], lora["recall"] * 100, "o-", color=LIGHT, lw=2.5, ms=8)
        for x, y in zip(lora["thr"], lora["recall"] * 100):
            ax.annotate(f"{y:.0f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center", color=LIGHT)
        ax.set_title(f"{title} (n = {int(lora['trials'].iloc[0])} cells)", loc="left")
        ax.set_xticks(sorted(lora["thr"].unique()))
        ax.set_xlabel("Gap threshold (obs. / exp.)")
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("Removed cells found (%)")
    axes[0].text(0.03, 0.95, "VLM 4B LoRA", transform=axes[0].transAxes, color=LIGHT, fontweight="bold", va="top")
    fig.savefig(out / "figB_removal_experiment.png")
    plt.close(fig)


def fig_replication(clips, out, rule):
    """Original gaps: ratio at the original sites vs at the 6 new sites (cells testable at both)."""
    key = ["condition", "level", "task"]
    A = compute_gaps(clips, "vlm_32b", ["original"], rule).set_index(key)
    B = compute_gaps(clips, "vlm_32b", ["new"], rule).set_index(key)
    rows = []
    for k, r in A[A["gap"]].iterrows():
        if k in B.index and B.loc[k, "expected"] >= rule.min_expected:
            cond = NICE.get((k[0], k[1]), f"{k[0]}: {k[1]}".replace("_", " "))
            verdict = (r["category"] or "").replace("_", " ").replace("site caused", "site-caused")
            rows.append((f"{k[2]} × {cond}\n({verdict})", r["ratio"], B.loc[k, "ratio"]))
    rows.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(12, 1.1 * len(rows) + 1.5))
    ax.axvspan(0, rule.threshold, color=RED, alpha=0.1)
    ax.text(
        rule.threshold / 2, -0.5, f"gap zone\n(< {rule.threshold})", ha="center", va="bottom", color=RED, fontsize=11
    )
    ax.axvline(1, ls=":", color=GREY)
    for i, (_lab, a, b) in enumerate(reversed(rows)):
        ax.plot([a, b], [i, i], color="#bbb", lw=2, zorder=1)
        ax.scatter(
            [a],
            [i],
            s=90,
            facecolor="white",
            edgecolor=DARK,
            lw=2,
            zorder=2,
            label="original 6 sites" if i == 0 else None,
        )
        ax.scatter([b], [i], s=90, color=DARK, zorder=2, label="6 new sites" if i == 0 else None)
        ax.annotate(f"{b:.2f}", (b, i), xytext=(10, 0), textcoords="offset points", va="center", fontsize=11)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=12)
    ax.set_xlabel("Observed / expected clips")
    ax.set_xlim(0, max(1.2, max(r[2] for r in rows) + 0.2))
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_title(f"No original gap remains at the 6 new sites ({len(rows)} gaps testable there)", loc="left")
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(out / "figC_gap_replication.png")
    plt.close(fig)


def _md_kappas(path, system="4B LoRA final"):
    """Kappa per field for one system from an eval_human300*.md table."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) > 6 and cells[0] == system and re.fullmatch(r"-?\d+(\.\d+)?", cells[6]):
            out.setdefault(cells[1], float(cells[6]))
    return out


def fig_lora(acc, cost, seed1, seed2, out):
    """RQ (a): same accuracy as 32B, 6.7x cheaper."""
    fields, names = ["table_appearance", "distractors", "lighting"], ["Table\nappearance", "Clutter", "Lighting"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.4, 1]})
    k32 = [_kappa(acc, f, "vlm_32b") for f in fields]
    seeds = [(seed1[f], seed2[f]) for f in fields]
    _labels(a, a.bar([x - 0.18 for x in range(3)], k32, 0.36, color=DARK, label="VLM 32B"))
    _labels(a, a.bar([x + 0.18 for x in range(3)], [sum(s) / 2 for s in seeds], 0.36, color=LIGHT, label="VLM 4B LoRA"))
    for x, s in enumerate(seeds):
        a.scatter([x + 0.12, x + 0.24], s, color="black", s=18, zorder=3)
    a.set_xticks(range(3), names)
    a.set_ylabel("Agreement with human\n(Cohen's κ)")
    a.set_ylim(0, 1)
    a.set_title("Same accuracy…", loc="left")
    a.legend(frameon=False, ncol=2, loc="upper left")
    a.text(0.98, 0.83, "dots = 2 LoRA training seeds", transform=a.transAxes, ha="right", fontsize=11, color="#555")
    c = cost.set_index("method")["gpu_h_per_video_h"]
    _labels(b, b.bar([0, 1], [c["vlm_32b"], c["lora_4b"]], 0.6, color=[DARK, LIGHT]), "{:.3f}")
    b.set_xticks([0, 1], ["32B", "4B LoRA"])
    b.set_ylim(0, c["vlm_32b"] * 1.2)
    b.set_ylabel("GPU hours per\nhour of video")
    b.set_title(f"…{c['vlm_32b'] / c['lora_4b']:.1f}× cheaper", loc="left")
    fig.savefig(out / "figD_lora_vs_32b.png")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "figures")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        b = load_bundle(ROOT / "demo" / "data")
        if b["accuracy"] is None or b["cost"] is None:
            raise DataError("demo/data/accuracy.csv and cost.csv are needed")
        fig_accuracy(b["accuracy"], pd.read_csv(ROOT / "results" / "extra" / "1_light_same_fpr.csv"), a.out)
        fig_removal(pd.read_csv(ROOT / "results" / "removal_v2" / "summary.csv"), a.out)
        fig_replication(b["clips"], a.out, GapRule())
        fig_lora(
            b["accuracy"],
            b["cost"],
            _md_kappas(ROOT / "results" / "human300" / "eval_human300.md"),
            _md_kappas(ROOT / "results" / "human300" / "eval_human300_seed2.md"),
            a.out,
        )
    except (DataError, FileNotFoundError, KeyError) as e:
        sys.exit(f"error: {e}")
    print(f"wrote 4 figures to {a.out}")


if __name__ == "__main__":
    main()
