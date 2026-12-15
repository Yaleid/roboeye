"""Reproduce the main gap-analysis results on a CPU, from the label tables shipped in demo/data/.

    python experiments/reproduce.py                  # writes results/repro/
    python experiments/reproduce.py --data DIR --out DIR --config configs/gaps.yaml

What it reproduces (all numbers in docs/RESULTS.md and the slides come from the same rule):
  1. candidate gaps in the original 6 sites with the reference labeler (VLM 32B) and their verdicts
  2. gap lists with each labeler (VLM 32B / LoRA 4B / CLIP) and their overlap on content conditions
  3. replication: how the original gaps look at the 6 new sites
  4. merging: which gaps of A are filled by adding B, and what is still missing
  5. agreement with the 300 human labels on the clips present in the bundle (approximate check;
     the official kappas with scene-bootstrap CIs come from the cluster run, results/human300/)
What it cannot reproduce on a CPU: running the VLMs, CLIP or LoRA training (see docs/REPRODUCE.md).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from roboeye import TOOLS, DataError, GapRule, compute_gaps, load_bundle
from roboeye.metrics import cohen_kappa

ROOT = Path(__file__).resolve().parent.parent

CONTENT = ("lighting", "table_appearance", "distractors")
KEY = ["condition", "level", "task"]


def load_rule(path: Path) -> GapRule:
    cfg = yaml.safe_load(path.read_text())["gap_rule"]
    return GapRule(
        threshold=float(cfg["threshold"]), min_expected=float(cfg["min_expected"]), alpha=float(cfg["alpha"])
    )


def gap_keys(G, content_only=False):
    g = G[G["gap"]]
    if content_only:
        g = g[g["condition"].isin(CONTENT)]
    return set(map(tuple, g[KEY].to_numpy()))


def fmt(G):
    cols = ["task", "condition", "level", "observed", "expected", "q", "ratio_site", "category"]
    g = G[G["gap"]].sort_values("ratio")[cols].copy()
    g["expected"], g["q"], g["ratio_site"] = g["expected"].round(1), g["q"].round(4), g["ratio_site"].round(2)
    return g.to_markdown(index=False)


def run(data_dir: Path, out_dir: Path, rule: GapRule) -> dict:
    b = load_bundle(data_dir)
    clips = b["clips"]
    out_dir.mkdir(parents=True, exist_ok=True)
    md, summary = (
        [
            "# RoboEye: CPU reproduction of the gap analysis",
            "",
            f"Data: `{data_dir}` ({len(clips)} clips). Rule: threshold {rule.threshold}, "
            f"expected >= {rule.min_expected}, BH alpha {rule.alpha}.",
            "",
        ],
        {},
    )

    # all gap tables
    tables = {}
    for batches, name in [(("original",), "original"), (("new",), "new"), (("original", "new"), "merged")]:
        for tool in TOOLS:
            G = compute_gaps(clips, tool, batches, rule)
            G.to_csv(out_dir / f"gaps_{name}_{tool}.csv", index=False)
            tables[name, tool] = G

    # 1. reference gaps in A
    A = tables["original", "vlm_32b"]
    summary["gaps_original_vlm_32b"] = int(A["gap"].sum())
    summary["categories_original_vlm_32b"] = A.loc[A["gap"], "category"].value_counts().to_dict()
    md += ["## 1. Candidate gaps, original 6 sites, VLM 32B labels", "", fmt(A), ""]

    # 2. labeler comparison on content conditions
    ref = gap_keys(A, content_only=True)
    md += [
        "## 2. Does the labeler change the gap list? (content conditions, original sites)",
        "",
        "| Labeler | Content gaps | Shared with VLM 32B |",
        "| --- | --- | --- |",
    ]
    for tool in TOOLS:
        k = gap_keys(tables["original", tool], content_only=True)
        summary[f"content_gaps_{tool}"] = len(k)
        summary[f"shared_with_vlm_32b_{tool}"] = len(k & ref)
        md.append(f"| {tool} | {len(k)} | {len(k & ref)} |")
    md.append("")

    # 3. replication at new sites
    Bn = tables["new", "vlm_32b"].set_index(KEY)
    rows = []
    for key in sorted(gap_keys(A)):
        if key in Bn.index:
            r = Bn.loc[key]
            testable = r["expected"] >= rule.min_expected
            rows.append(
                dict(
                    task=key[2],
                    condition=key[0],
                    level=key[1],
                    ratio_original=round(A.set_index(KEY).loc[key, "ratio"], 2),
                    ratio_new=round(r["ratio"], 2),
                    testable_new=bool(testable),
                    gap_new=bool(r["gap"]),
                )
            )
        else:
            rows.append(
                dict(
                    task=key[2],
                    condition=key[0],
                    level=key[1],
                    ratio_original=None,
                    ratio_new=None,
                    testable_new=False,
                    gap_new=False,
                )
            )
    R = pd.DataFrame(rows)
    R.to_csv(out_dir / "replication_new_sites.csv", index=False)
    summary["original_gaps_still_gaps_at_new_sites"] = int((R["testable_new"] & R["gap_new"]).sum())
    summary["original_gaps_testable_at_new_sites"] = int(R["testable_new"].sum())
    md += ["## 3. Original gaps at the 6 new sites (VLM 32B / metadata)", "", R.to_markdown(index=False), ""]

    # 4. merging A + B
    M = tables["merged", "vlm_32b"]
    gA, gB, gM = gap_keys(A), gap_keys(tables["new", "vlm_32b"]), gap_keys(M)
    summary.update(
        gaps_A=len(gA),
        gaps_B=len(gB),
        shared_A_B=len(gA & gB),
        A_gaps_filled_by_merge=len(gA - gM),
        gaps_after_merge=len(gM),
    )
    md += [
        "## 4. Merging the two datasets",
        "",
        f"- Gaps in A: {len(gA)}; in B: {len(gB)}; in both: {len(gA & gB)}",
        f"- Gaps of A filled after merging: {len(gA - gM)} of {len(gA)}",
        f"- Gaps in the merged data: {len(gM)}: " + ", ".join(f"{t} x {c}={lv}" for c, lv, t in sorted(gM)),
        "",
    ]

    # 5. human agreement (approximate)
    if b["human"] is not None:
        H = b["human"].set_index("episode_index").replace("unclear", pd.NA)
        C = clips.set_index("episode_index")
        md += [
            "## 5. Agreement with human labels (clips present in the bundle; approximate)",
            "",
            "| Condition | Labeler | n | kappa |",
            "| --- | --- | --- | --- |",
        ]
        for cond in CONTENT:
            for tool in TOOLS:
                j = H[[cond]].join(C[f"{tool}__{cond}"], how="inner").dropna()
                k = cohen_kappa(j[cond], j[f"{tool}__{cond}"])
                summary[f"kappa_{cond}_{tool}"] = round(k, 3)
                md.append(f"| {cond} | {tool} | {len(j)} | {k:.2f} |")
        md += [
            "",
            "Official values (all 300 clips, scene-bootstrap 95% CI): `results/human300/eval_human300.md`, "
            "also shown in the demo's Tool reliability tab. The bundle holds only clips with a parsed task, so n is "
            "smaller here and kappas differ slightly; the ranking (VLM >> CLIP on table and clutter) is the same.",
            "",
        ]

    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    pd.Series(summary, dtype=object).to_json(out_dir / "summary.json", indent=1)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=ROOT / "demo" / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "repro")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "gaps.yaml")
    a = ap.parse_args(argv)
    try:
        s = run(a.data, a.out, load_rule(a.config))
    except DataError as e:
        sys.exit(f"error: {e}")
    print(f"wrote {a.out}/summary.md")
    for k in [
        "gaps_original_vlm_32b",
        "content_gaps_vlm_32b",
        "content_gaps_clip_centered",
        "shared_with_vlm_32b_clip_centered",
        "gaps_A",
        "gaps_B",
        "shared_A_B",
        "A_gaps_filled_by_merge",
    ]:
        print(f"  {k}: {s[k]}")


if __name__ == "__main__":
    main()
