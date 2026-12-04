#!/usr/bin/env python3
"""
Run every simulation in batch mode and collect its console output.

For each script in ``simulations/<group>/<name>.py`` this runner

* executes it with ``--no-show`` (non-interactive backend, no windows),
* saves its stdout/stderr to ``outputs/<name>.log``,
* records exit status and wall-clock time,

and finally writes ``outputs/run_summary.md`` (full runs only, so that a
partial ``--only`` run never overwrites it).  Figures are written by the
scripts themselves to ``figures/<name>/``.

Usage
-----
    python run_all.py                 # run everything, save GIF animations
    python run_all.py --no-anim       # skip animations (faster)
    python run_all.py --only bloch    # run scripts whose path contains "bloch"
    python run_all.py --list          # list the scripts and exit

Exit status is non-zero if any script failed.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIM_DIR = ROOT / "simulations"
OUT_DIR = ROOT / "outputs"


def discover(only: str | None = None) -> list[Path]:
    """All simulation scripts, in group order (01_..., 02_..., ...)."""
    scripts = sorted(SIM_DIR.glob("*/*.py"))
    if only:
        scripts = [s for s in scripts if only.lower() in str(s.relative_to(ROOT)).lower()]
    return scripts


def run_script(script: Path, save_anim: bool) -> tuple[int, float, Path]:
    """Run one script, write its log, return (exit code, runtime, log path)."""
    cmd = [sys.executable, str(script), "--no-show"]
    cmd.append("--save-anim" if save_anim else "--no-anim")
    env = {**os.environ, "QRELAX_NO_SHOW": "1", "MPLBACKEND": "Agg",
           "PYTHONUNBUFFERED": "1"}
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    runtime = time.perf_counter() - t0

    OUT_DIR.mkdir(exist_ok=True)
    log = OUT_DIR / f"{script.stem}.log"
    rel = script.relative_to(ROOT)
    with log.open("w", encoding="utf-8") as fh:
        fh.write(f"$ python {rel} --no-show {'--save-anim' if save_anim else '--no-anim'}\n")
        fh.write(proc.stdout)
        if proc.stderr.strip():
            fh.write("\n--- stderr ---\n")
            fh.write(proc.stderr)
        fh.write(f"\n[exit code {proc.returncode}, {runtime:.1f} s]\n")
    return proc.returncode, runtime, log


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="run only scripts whose path contains this text")
    parser.add_argument("--no-anim", action="store_true", help="do not render GIF animations")
    parser.add_argument("--list", action="store_true", help="list scripts and exit")
    args = parser.parse_args()

    scripts = discover(args.only)
    if args.list:
        for s in scripts:
            print(s.relative_to(ROOT))
        return 0
    if not scripts:
        print("No scripts matched.")
        return 1

    rows = []
    print(f"Running {len(scripts)} simulation(s)...\n")
    for script in scripts:
        rel = script.relative_to(ROOT)
        print(f"  {str(rel):<70s}", end="", flush=True)
        code, runtime, log = run_script(script, save_anim=not args.no_anim)
        status = "ok" if code == 0 else f"FAILED ({code})"
        print(f"{status:>12s} {runtime:7.1f} s")
        rows.append((rel, status, runtime, log.relative_to(ROOT)))

    n_fail = sum(r[1] != "ok" for r in rows)
    print(f"\n{len(rows) - n_fail}/{len(rows)} succeeded")
    if args.only:
        # A partial run must not overwrite the summary of the full run.
        return 1 if n_fail else 0

    # Imported here only for their version strings.
    import matplotlib
    import numpy
    import qutip
    import scipy
    summary = OUT_DIR / "run_summary.md"
    with summary.open("w", encoding="utf-8") as fh:
        fh.write("# Simulation run summary\n\n")
        fh.write(f"- Date (UTC): {datetime.now(timezone.utc):%Y-%m-%d %H:%M}\n")
        fh.write(f"- Python {platform.python_version()}, QuTiP {qutip.__version__}, "
                 f"NumPy {numpy.__version__}, SciPy {scipy.__version__}, "
                 f"Matplotlib {matplotlib.__version__}\n")
        fh.write(f"- Platform: {platform.system()} {platform.machine()}, "
                 f"{os.cpu_count()} CPU cores\n\n")
        fh.write("| Script | Status | Runtime (s) | Log |\n|---|---|---:|---|\n")
        for rel, status, runtime, log in rows:
            fh.write(f"| `{rel}` | {status} | {runtime:.1f} | [{log.name}]({log.name}) |\n")
        total = sum(r[2] for r in rows)
        fh.write(f"\nTotal runtime: {total:.1f} s\n")
    print(f"Summary written to {summary.relative_to(ROOT)}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
