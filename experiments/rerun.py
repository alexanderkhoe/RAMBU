"""Runs an experiment again in a new folder; the stored run is not touched.
Usage: python experiments/rerun.py <run id> [output folder]      example: python experiments/rerun.py EXP-048-R001 my_runs/EXP-048-R001
The setting and the script are read from runs/<run id>/run_metadata.json. Forecasting runs need requirements-forecast.txt and take hours."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    run = sys.argv[1]
    meta = json.loads((ROOT / "runs" / run / "run_metadata.json").read_text(encoding="utf-8"))
    out = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "my_runs" / run).resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, RW_CONFIG=str(ROOT / meta["config"]), RW_RUN_DIR=str(out), RW_SEED=str(meta["seed"]))
    sys.exit(subprocess.run([sys.executable, str(ROOT / meta["script"])], cwd=ROOT / "experiments", env=env).returncode)
