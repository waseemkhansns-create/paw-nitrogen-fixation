"""Run the notebooks of the pipeline locally, in order, each in a fresh Python process.

Databricks notebooks in source format are plain Python files (markdown and ``%pip`` lines are
comments), so they run unchanged outside Databricks.

    python scripts/run_pipeline.py                 # all notebooks
    python scripts/run_pipeline.py 02 03           # only these (prefix match)
    python scripts/run_pipeline.py --skip 07 08    # everything except the PI-CNN
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.py"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("only", nargs="*", help="notebook number prefixes to run (default: all)")
    ap.add_argument("--skip", nargs="*", default=[], help="notebook number prefixes to skip")
    args = ap.parse_args()

    todo = [nb for nb in NOTEBOOKS
            if (not args.only or any(nb.name.startswith(p) for p in args.only))
            and not any(nb.name.startswith(p) for p in args.skip)]
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONWARNINGS="ignore")
    failed = []
    for nb in todo:
        t0 = time.time()
        print(f"▶ {nb.name}", flush=True)
        proc = subprocess.run([sys.executable, nb.name], cwd=nb.parent, env=env)
        status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
        print(f"  {status} in {time.time() - t0:.0f} s\n", flush=True)
        if proc.returncode:
            failed.append(nb.name)
            break
    print("all notebooks finished" if not failed else f"stopped at {failed[0]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
