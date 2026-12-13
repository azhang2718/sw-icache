#!/usr/bin/env python3
"""Per-benchmark trace statistics (plan 5.1): static text size, dynamic footprint,
instruction counts and startup size -> results/traces.csv. Also validates every trace."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from icache.program import load_workload  # noqa: E402


def main() -> int:
    rows = []
    for d in sorted((ROOT / "traces").glob("*/*/bb_trace.npy")):
        d = d.parent
        if d.parent.name == "synthetic":
            continue
        w = load_workload(d, mmap=False)
        w.validate()
        m = w.program.meta
        a = w.program.arrays()
        u = np.unique(w.trace)
        kinds = Counter(a["kind"][w.trace].tolist())
        n_bb = len(w.trace)
        rows.append({
            "benchmark": str(d.relative_to(ROOT / "traces")),
            "static_text_KB": round(m["static_text_bytes"] / 1024, 1),
            "footprint_KB": round(int(a["byte_len"][u].sum()) / 1024, 2),
            "distinct_blocks": len(u),
            "instr_from_main": m["main_instr"],
            "capped": m["capped"],
            "startup_instr": m["startup_instr"],
            "avg_bb_instr": round(w.instr_count() / n_bb, 2),
            "ret_or_indirect_frac": round((kinds[4] + kinds[5]) / n_bb, 3),
        })
    if not rows:
        print("no real traces under traces/")
        return 0
    df = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "traces.csv", index=False)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
