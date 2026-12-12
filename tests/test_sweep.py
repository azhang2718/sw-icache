"""M6: sweep expansion, dedupe and resume."""
import csv

import yaml

from experiments import run_sweep as rs


def test_grid_dedupes_hw_and_unlimited(tmp_path):
    cfg = {"grids": [
        {"policy": ["fifo"], "chaining": [True], "fifo_chain_mode": ["paper", "unlimited"],
         "fifo_slot_full": ["abort", "replace"], "sram_bytes": [1024]},
        {"policy": ["hw"], "chaining": [False, True], "block_size": [8, 16], "sram_bytes": [1024]},
    ]}
    wls = [{"workload": "x", "family": "x", "seed": 0, "path": "p", "source": "synthetic"}]
    jobs = rs.build_jobs(cfg, wls)
    # fifo: paper/abort, paper/replace, unlimited (replace collapses) ; hw: one config
    assert len(jobs) == 4
    assert sum(j["sim"]["policy"] == "hw" for j in jobs) == 1


def test_area_scale(tmp_path):
    cfg = {"grids": [{"policy": ["fifo"], "sram_bytes": [1024], "area_scale": [1.25]}]}
    wls = [{"workload": "x", "family": "x", "seed": 0, "path": "p", "source": "synthetic"}]
    (j,) = rs.build_jobs(cfg, wls)
    assert j["sim"]["sram_bytes"] == 1280 and j["hw_equiv_bytes"] == 1024


def test_sweep_runs_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "TRACES", tmp_path / "traces")
    cfg = {"name": "t", "target_instr": 20000,
           "workloads": {"synthetic": [{"gen": "loop", "seeds": [0], "params": {"body_instr": [64, 128]}}]},
           "grids": [{"policy": ["fifo", "hw"], "sram_bytes": [1024]}]}
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "t.csv"
    rs.run_sweep(p, jobs_n=2, out=out, quiet=True)
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 4
    rs.run_sweep(p, jobs_n=2, out=out, quiet=True)   # nothing re-run
    assert len(list(csv.DictReader(open(out)))) == 4
    # same trimmed trace for every policy of a workload
    by_w = {}
    for r in rows:
        by_w.setdefault(r["workload"], set()).add(r["instr_executed"])
    assert all(len(v) == 1 for v in by_w.values())
