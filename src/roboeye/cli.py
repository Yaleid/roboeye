"""Command-line entry point, installed as ``roboeye`` by ``pip install -e .``.

    roboeye demo                 # streamlit run demo/app.py
    roboeye reproduce [args]     # python experiments/reproduce.py [args]
    roboeye figures [args]       # python experiments/make_figures.py [args]
    roboeye eval-labels [args]   # python experiments/eval_human_labels.py [args]

The demo and experiments live next to the package in the repository (they read the data bundle shipped there),
so the command needs an editable install from a clone of the repository.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

COMMANDS = {
    "demo": ("demo/app.py", "launch the Streamlit demo"),
    "reproduce": ("experiments/reproduce.py", "regenerate the main gap results into results/repro/"),
    "figures": ("experiments/make_figures.py", "regenerate the main figures into results/figures/"),
    "eval-labels": ("experiments/eval_human_labels.py", "score the VLM labels against the 300 human labels"),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="roboeye", description="RoboEye: find the conditions a robot dataset barely covers."
    )
    ap.add_argument("command", choices=COMMANDS, help=", ".join(f"{k}: {v[1]}" for k, v in COMMANDS.items()))
    ap.add_argument("args", nargs=argparse.REMAINDER, help="passed on to the underlying script")
    ns = ap.parse_args(argv)

    script = ROOT / COMMANDS[ns.command][0]
    if not script.exists():
        ap.error(f"{script} not found: install with `pip install -e .` from a clone of the repository")
    if ns.command == "demo":
        cmd = [sys.executable, "-m", "streamlit", "run", str(script), *ns.args]
    else:
        cmd = [sys.executable, str(script), *ns.args]
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
