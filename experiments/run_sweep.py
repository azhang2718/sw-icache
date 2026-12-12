#!/usr/bin/env python3
"""Run a sweep from a YAML config (plan 8.1).

* The grid is expanded into independent jobs, run with a ProcessPoolExecutor.
* Synthetic workloads are generated once into ``traces/synthetic/`` and every
  worker opens traces with ``np.load(mmap_mode="r")``, so they share them.
* Each finished job is appended to ``results/<name>.csv`` immediately.  On
  restart, jobs whose key is already in the CSV are skipped.

Usage::

    python -m experiments.run_sweep configs/sweeps/main.yaml [--jobs N] [--limit K]
"""
from __future__ import annotations

import argparse
import csv
import glob
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icache.config import SimConfig  # noqa: E402
from icache.program import load_workload, save_workload  # noqa: E402
from icache.simulator import run  # noqa: E402
from icache.workloads import make_workload  # noqa: E402

TRACES = ROOT / "traces"
RESULTS = ROOT / "results"

SIM_FIELDS = {"sram_bytes", "block_size", "policy", "chaining", "fifo_chain_mode",
              "fifo_slot_full", "indirect_prescreen", "runtime_reserved_bytes",
              "hw_assoc", "hw_line_bytes"}


# ---------------------------------------------------------------------------------------
# workloads
# ---------------------------------------------------------------------------------------
def synthetic_specs(entry: dict) -> list[tuple[str, str, int]]:
    """-> [(spec, family, seed)]"""
    gen = entry["gen"]
    params = entry.get("params", {})
    keys = sorted(params)
    combos = itertools.product(*(params[k] if isinstance(params[k], list) else [params[k]]
                                 for k in keys)) if keys else [()]
    out = []
    for combo in combos:
        spec = gen + (":" + ",".join(f"{k}={v}" for k, v in zip(keys, combo)) if keys else "")
        for seed in entry.get("seeds", [0]):
            out.append((spec, gen, int(seed)))
    return out


def trace_dir_for(spec: str, seed: int, target: int) -> Path:
    safe = spec.replace(":", "__").replace(",", "_").replace("=", "-")
    return TRACES / "synthetic" / f"{safe}__s{seed}__n{target}"


def materialize(cfg: dict) -> list[dict]:
    """Make sure every workload's trace exists on disk; return workload descriptors."""
    target = int(cfg.get("target_instr", 5_000_000))
    wls = []
    for entry in cfg.get("workloads", {}).get("synthetic", []):
        for spec, family, seed in synthetic_specs(entry):
            d = trace_dir_for(spec, seed, target)
            if not (d / "bb_trace.npy").exists():
                w = make_workload(spec, seed=seed, target_instr=target)
                save_workload(w, d)
            wls.append({"workload": spec, "family": family, "seed": seed, "path": str(d),
                        "source": "synthetic"})
    for pattern in cfg.get("workloads", {}).get("real", []):
        for d in sorted(glob.glob(str(TRACES / pattern))):
            if (Path(d) / "bb_trace.npy").exists():
                name = str(Path(d).relative_to(TRACES))
                wls.append({"workload": name, "family": name, "seed": 0, "path": d,
                            "source": "real"})
    return wls


# ---------------------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------------------
def expand_grid(grid: dict) -> list[dict]:
    keys = sorted(grid)
    out = []
    for combo in itertools.product(*(grid[k] if isinstance(grid[k], list) else [grid[k]]
                                     for k in keys)):
        out.append(dict(zip(keys, combo)))
    return out


def normalize_point(p: dict) -> dict | None:
    p = dict(p)
    pol = p.get("policy", "fifo")
    if pol == "hw":                  # hw ignores chaining / block size (fixed 8-word lines)
        p["chaining"] = False
        p["block_size"] = 8
        p.pop("fifo_chain_mode", None)
        p.pop("fifo_slot_full", None)
    if pol in ("opt", "infinite"):
        p["chaining"] = False
    if pol != "fifo":
        p.pop("fifo_chain_mode", None)
        p.pop("fifo_slot_full", None)
    if p.get("fifo_chain_mode") == "unlimited":
        p["fifo_slot_full"] = "abort"  # irrelevant in unlimited mode; dedupe
    return p


def build_jobs(cfg: dict, wls: list[dict]) -> list[dict]:
    fixed = cfg.get("fixed", {})
    seen = set()
    jobs = []
    for grid in cfg["grids"]:
        for point in expand_grid({**fixed, **grid}):
            point = normalize_point(point)
            scale = float(point.pop("area_scale", 1.0))
            hw_bytes = int(point["sram_bytes"])
            point["sram_bytes"] = int(hw_bytes * scale)
            for w in wls:
                sim = {k: v for k, v in point.items() if k in SIM_FIELDS}
                c = SimConfig(workload=w["workload"], seed=w["seed"], **sim)
                key = c.key()
                if key in seen:
                    continue
                seen.add(key)
                jobs.append({"key": key, "sim": sim, "w": w, "area_scale": scale,
                             "hw_equiv_bytes": hw_bytes})
    return jobs


_WCACHE: dict[str, object] = {}


def run_job(job: dict) -> dict:
    w = _WCACHE.get(job["w"]["path"])
    if w is None:
        if len(_WCACHE) > 8:
            _WCACHE.clear()
        w = _WCACHE[job["w"]["path"]] = load_workload(job["w"]["path"], mmap=True)
    c = SimConfig(workload=job["w"]["workload"], seed=job["w"]["seed"], **job["sim"])
    r = run(w, c)
    row = r.row()
    row.update(family=job["w"]["family"], source=job["w"]["source"],
               area_scale=job["area_scale"], hw_equiv_bytes=job["hw_equiv_bytes"],
               n_blocks=len(w.program), static_instr=w.program.meta.get("static_instr"))
    return row


# ---------------------------------------------------------------------------------------
def done_keys(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="") as f:
        return {r["key"] for r in csv.DictReader(f)}


def run_sweep(config_path: str | Path, jobs_n: int | None = None, limit: int | None = None,
              out: Path | None = None, quiet: bool = False) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text())
    RESULTS.mkdir(exist_ok=True)
    out = out or RESULTS / f"{cfg['name']}.csv"
    wls = materialize(cfg)
    jobs = build_jobs(cfg, wls)
    have = done_keys(out)
    todo = [j for j in jobs if j["key"] not in have]
    if limit:
        todo = todo[:limit]
    if not quiet:
        print(f"[{cfg['name']}] {len(wls)} workloads, {len(jobs)} jobs, "
              f"{len(jobs) - len(todo) if not limit else len(have)} already done, running {len(todo)}")
    if not todo:
        return out
    # heavy jobs first (OPT) so the pool doesn't end on a straggler
    todo.sort(key=lambda j: (j["sim"]["policy"] != "opt", j["w"]["path"]))
    header = None
    if out.exists():
        with open(out, newline="") as f:
            header = next(csv.reader(f), None)
    t0 = time.time()
    n = jobs_n or os.cpu_count() or 1
    with open(out, "a", newline="") as f, ProcessPoolExecutor(max_workers=n) as ex:
        writer = None
        futs = [ex.submit(run_job, j) for j in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            if writer is None:
                fields = header or list(row)
                missing = [k for k in row if k not in fields]
                if missing:
                    raise RuntimeError(f"{out} has a different schema; delete it to re-run ({missing})")
                writer = csv.DictWriter(f, fieldnames=fields)
                if header is None:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            if not quiet and (i % 50 == 0 or i == len(futs)):
                el = time.time() - t0
                print(f"  {i}/{len(futs)} done, {el:.0f}s elapsed, ~{el / i * (len(futs) - i):.0f}s left",
                      flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="+")
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--limit", type=int, help="run at most K pending jobs (smoke test)")
    a = ap.parse_args(argv)
    for c in a.config:
        run_sweep(c, a.jobs, a.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
