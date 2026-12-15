"""Re-evaluate the VLM labels against the 300 human labels on a CPU, from files in this repository.

    python experiments/eval_human_labels.py            # writes results/repro/human_eval.md

Inputs
    data/labels/vlm_labels_v1.parquet   per-clip answers of every main-prompt run (32B / 8B / 4B x 1/2/4/7 frames,
                                        LoRA seed 1 / seed 2 / hidden-scenes, reruns), compacted from the cluster's
                                        results/labels/v1/*.jsonl by scripts/compact_labels.py
    results/human300/h300_p*.csv        human labels (one annotator, blind)
    data/manifest.parquet, data/objective_v2.parquet   scene id = site + camera position (2 cm grid)

Reproduces, with the same definitions as scripts/eval_human300.py (the cluster script):
    A. kappa / accuracy vs human for table appearance, clutter (distractors) and target placement
    B. the frame-count ablation (accuracy with 1 / 2 / 4 / 7 frames)
    C. run-to-run stability (same inputs labeled twice)
Point estimates match results/human300/eval_human300.md exactly; 95% CIs use the same scene bootstrap but a
different random stream, so they can differ in the third decimal.
Lighting as finally used (separate "L2" prompt), CLIP and the seen/unseen-scene split are covered by rerunning the
cluster scripts on a CPU: RE=$PWD python scripts/eval_human300.py / eval_clip.py (docs/REPRODUCE.md).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from roboeye.metrics import bootstrap_ci, cohen_kappa

ROOT = Path(__file__).resolve().parent.parent

FIELDS = ["table_appearance", "distractors", "target_placement"]
SYSTEMS = {  # display name -> run name
    "32B, 4 frames": "Qwen3-VL-32B-Instruct-FP8__f4",
    "8B, 4 frames": "Qwen3-VL-8B-Instruct__f4",
    "4B, 4 frames": "Qwen3-VL-4B-Instruct__f4",
    "4B LoRA (seed 1)": "Qwen3-VL-4B-lora-v1__f4",
    "4B LoRA (seed 2)": "Qwen3-VL-4B-lora-v1s2__f4",
    "4B LoRA (half the human300 scenes hidden)": "Qwen3-VL-4B-lora-v1h__f4",
}


def scenes(root: Path) -> pd.Series:
    """Scene id per clip, as in scripts/eval_human300.py: site subset + camera position rounded to 2 cm."""
    man = pd.read_parquet(root / "data" / "manifest.parquet")[["episode_index", "subset"]]
    obj = pd.read_parquet(root / "data" / "objective_v2.parquet")[["episode_index", "cam_x", "cam_y", "cam_z"]]
    sc = man.merge(obj, on="episode_index", how="left")
    cam = (sc[["cam_x", "cam_y", "cam_z"]] / 0.02).round().astype("Int64").astype(str).agg(",".join, axis=1)
    return pd.Series((sc["subset"].astype(str) + "|" + cam).to_numpy(), index=sc["episode_index"])


def human(root: Path) -> pd.DataFrame:
    files = sorted((root / "results" / "human300").glob("h300_p*.csv"))
    if not files:
        sys.exit("error: results/human300/h300_p*.csv not found")
    H = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates("episode_index", keep="last")
    return H.set_index("episode_index")


def score(H, L, field, scene, n_boot):
    h = H[field].dropna()
    h = h[h != "unclear"]
    pred = L[field].dropna()
    common = [e for e in h.index if e in pred.index]
    y, p = h.loc[common].astype(str).to_numpy(), pred.loc[common].astype(str).to_numpy()
    lo, hi = bootstrap_ci(y, p, scene.reindex(common).fillna("?").to_numpy(), n_boot=n_boot)
    return dict(
        n=len(common),
        acc=round(float(np.mean(y == p)), 3),
        kappa=round(cohen_kappa(y, p), 3),
        kappa_CI=f"{lo:.2f} - {hi:.2f}",
    )


def run(root: Path, out: Path, n_boot: int = 1000) -> dict:
    D = pd.read_parquet(root / "data" / "labels" / "vlm_labels_v1.parquet")
    D = D[D["valid"]]
    H, S = human(root), scenes(root)
    lab = {r: g.set_index("episode_index") for r, g in D[D["batch"] == "original"].groupby("run", observed=True)}
    res, md = (
        {},
        [
            "# Human-label evaluation (CPU reproduction)",
            "",
            f"{len(H)} human-labeled clips; 95% CIs resample whole scenes ({n_boot} draws). "
            "Definitions as in `scripts/eval_human300.py`.",
            "",
        ],
    )

    md += [
        "## A. Agreement with human labels (main prompt)",
        "",
        "| System | Field | n | Accuracy | Kappa | Kappa 95% CI |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in SYSTEMS.items():
        for f in FIELDS:
            s = score(H, lab[r], f, S, n_boot)
            res[f"{r}|{f}"] = s
            md.append(f"| {name} | {f} | {s['n']} | {s['acc']:.3f} | {s['kappa']:.3f} | {s['kappa_CI']} |")

    md += [
        "",
        "## B. Frame-count ablation (accuracy vs human)",
        "",
        "| Model | Field | 1 frame | 2 frames | 4 frames | 7 frames |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for m, prefix in [
        ("32B", "Qwen3-VL-32B-Instruct-FP8"),
        ("8B", "Qwen3-VL-8B-Instruct"),
        ("4B", "Qwen3-VL-4B-Instruct"),
    ]:
        for f in FIELDS:
            accs = []
            for n in (1, 2, 4, 7):
                s = score(H, lab[f"{prefix}__f{n}"], f, S, 10)  # accuracy only; CI not needed here
                res[f"{prefix}__f{n}|{f}|acc"] = s["acc"]
                accs.append(f"{s['acc']:.3f}")
            md.append(f"| {m} | {f} | " + " | ".join(accs) + " |")

    md += [
        "",
        "## C. Stability: same inputs labeled twice",
        "",
        "| Model | Clips | lighting | table_appearance | distractors | target_placement |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for m, prefix in [("32B", "Qwen3-VL-32B-Instruct-FP8"), ("4B", "Qwen3-VL-4B-Instruct")]:
        a, b = lab[f"{prefix}__f4"], lab[f"{prefix}__f4_rerun1"]
        ids = a.index.intersection(b.index)
        ag = {f: float((a.loc[ids, f].astype(str) == b.loc[ids, f].astype(str)).mean()) for f in ["lighting"] + FIELDS}
        res.update({f"{prefix}|rerun|{f}": round(v, 3) for f, v in ag.items()})
        md.append(f"| {m} | {len(ids)} | " + " | ".join(f"{ag[f]:.3f}" for f in ["lighting"] + FIELDS) + " |")

    md += [
        "",
        "Lighting as finally used comes from a separate prompt (L2) and CLIP from its own pipeline; their "
        "evaluation is in `results/human300/eval_human300.md` and `results/clip/`.",
        "",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "human_eval.md").write_text("\n".join(md), encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "repro")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    r = run(ROOT, a.out, a.boot)
    print(f"wrote {a.out}/human_eval.md")
    for k in [
        "Qwen3-VL-32B-Instruct-FP8__f4|table_appearance",
        "Qwen3-VL-32B-Instruct-FP8__f4|distractors",
        "Qwen3-VL-4B-lora-v1__f4|table_appearance",
    ]:
        print(f"  {k}: kappa {r[k]['kappa']}")


if __name__ == "__main__":
    main()
