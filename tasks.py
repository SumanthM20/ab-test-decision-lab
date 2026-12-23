"""Cross-platform task runner (works without make): python tasks.py <task>

setup     create .venv and install requirements
data      download the Hillstrom CSV into data/raw and validate it
analyze   design checks, effects, peeking, uplift, decision, targeting (writes reports/*.csv)
figures   draw reports/figures/*.png from the CSVs
notebook  re-execute notebooks/walkthrough.ipynb (after all)
test      ruff + pytest
all       data, analyze, figures
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PY = str(VENV_PY if VENV_PY.exists() else sys.executable)


def run(*args: str) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def setup() -> None:
    run(sys.executable, "-m", "venv", ".venv")
    run(str(VENV_PY), "-m", "pip", "install", "-r", "requirements.txt")


STEPS = {
    "data": [["src.data"]],
    "analyze": [["src.design"], ["src.effects"], ["src.peeking"], ["src.uplift"], ["src.decision"], ["src.targeting"]],
    "figures": [["src.figures"]],
    # Not "jupyter nbconvert": that launches the first jupyter-nbconvert on PATH, which may be outside .venv
    "notebook": [["nbconvert", "--to", "notebook", "--execute", "--inplace", "notebooks/walkthrough.ipynb"]],
    "test": [["ruff", "check", "."], ["pytest", "-q"]],
}
STEPS["all"] = STEPS["data"] + STEPS["analyze"] + STEPS["figures"]

if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) == 2 else ""
    if task == "setup":
        setup()
    elif task in STEPS:
        for step in STEPS[task]:
            run(PY, "-m", *step)
    else:
        sys.exit(__doc__)
