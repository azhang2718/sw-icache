#!/usr/bin/env python3
"""Run one configuration and print its statistics and cycle breakdown.

    python -m experiments.run_one                       # configs/default.yaml
    python -m experiments.run_one --set policy=flush --set sram_bytes=2048
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icache.config import SimConfig  # noqa: E402
from icache.simulator import run  # noqa: E402
from icache.workloads import make_workload, type_cast  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    d = yaml.safe_load(Path(a.config).read_text())
    for kv in a.set:
        k, v = kv.split("=", 1)
        d[k] = {"true": True, "false": False}.get(v.lower(), type_cast(v))
    target = int(d.pop("target_instr", 5_000_000))
    w = make_workload(d["workload"], seed=int(d.get("seed", 0)), target_instr=target,
                      trace_root=ROOT / "traces")
    r = run(w, SimConfig(**d), check=False)
    out = {k: v for k, v in r.row().items()}
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
