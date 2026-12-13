#!/usr/bin/env python3
"""One command: every sweep (resumable), the sensitivity analysis and every figure.

    python -m experiments.run_all            # full
    python -m experiments.run_all --plots    # only regenerate figures from results/*.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import build_docs, plots, summary, trace_table  # noqa: E402
from experiments.run_sweep import run_sweep  # noqa: E402

SWEEPS = ["main", "fifo_chain", "cliff"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plots", action="store_true", help="skip simulation; only re-plot")
    ap.add_argument("--jobs", type=int)
    a = ap.parse_args(argv)
    if not a.plots:
        for s in SWEEPS:
            run_sweep(ROOT / "configs" / "sweeps" / f"{s}.yaml", a.jobs)
    if any((ROOT / "traces").glob("*/*/program.json")):
        trace_table.main()
    rc = plots.main([]) or summary.main()
    print(build_docs.build())
    return rc


if __name__ == "__main__":
    sys.exit(main())
