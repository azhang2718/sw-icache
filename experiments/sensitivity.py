#!/usr/bin/env python3
"""Sensitivity analysis (plan 8.3).

No new simulations: the simulator records event counts, so every cost-model
variant is evaluated by re-costing ``results/main.csv`` (icache.cost.cycles_df).

Tracked *conclusions* (not raw cycles), at the baseline point
(4 KB, B = 16, geometric mean over workload families):

* ``slowdown``      (a) best SW policy with chaining / HW cycles
* ``fifo_flush_chain`` / ``fifo_flush_nochain``  (b) FIFO / Flush cycle ratio
* ``chain_speedup_fifo`` / ``chain_speedup_flush``  (c) cycles without / with chaining
* ``best_B``        (d) block size with the fewest cycles (best SW policy, chaining)

Outputs ``results/sensitivity.csv``, ``results/sensitivity_flips.csv`` and
``results/sensitivity_flip_points.csv``.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icache.cost import CostModel, cycles_df  # noqa: E402

RESULTS = ROOT / "results"
NUMERIC = ["slowdown", "fifo_flush_chain", "fifo_flush_nochain",
           "chain_speedup_fifo", "chain_speedup_flush"]


def gmean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def family_gmean(df: pd.DataFrame, col: str) -> float:
    """Geo-mean over seeds within a family, then over families (equal family weight)."""
    per_family = df.groupby("family")[col].apply(gmean)
    return gmean(per_family.values)


def variant(name: str, value: float, base: CostModel = CostModel()) -> CostModel:
    if name == "flush":
        return replace(base, flush_base=base.flush_base * value, flush_per_entry=base.flush_per_entry * value)
    if name == "hw_miss":
        return replace(base, hw_miss=(base.dram_latency + 8) * value)
    return replace(base, **{name: getattr(base, name) * value})


def select_baseline(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    b = cfg["baseline"]
    real = set(df.loc[df.source == "real", "family"])
    # plan 8.3: the baseline is the Embench mean; synthetic families only without real traces
    fams = real if (real and cfg.get("prefer_real", True)) else set(cfg.get("families", []))
    d = df[df.family.isin(fams) & (df.area_scale == 1.0)]
    sw = d[d.policy.isin(["fifo", "flush"]) & (d.sram_bytes == b["sram_bytes"])]
    if "fifo_chain_mode" in sw:
        sw = sw[(sw.policy != "fifo") | ((sw.fifo_chain_mode == "paper") & (sw.fifo_slot_full == "abort"))]
    hw = d[(d.policy == "hw") & (d.sram_bytes == b["sram_bytes"])]
    return pd.concat([sw, hw])


def conclusions(base: pd.DataFrame, cost: CostModel, B0: int) -> dict:
    d = base.copy()
    d["cyc"] = cycles_df(d, cost)
    idx = ["workload", "seed", "family"]
    hw = d[d.policy == "hw"].set_index(idx)["cyc"]
    sw = d[d.policy != "hw"].pivot_table(index=idx, columns=["block_size", "policy", "chaining"],
                                         values="cyc")
    out = {}
    w = pd.DataFrame(index=sw.index)
    w["hw"] = hw.reindex(sw.index)
    f_c, f_n = sw[(B0, "fifo", True)], sw[(B0, "fifo", False)]
    l_c, l_n = sw[(B0, "flush", True)], sw[(B0, "flush", False)]
    w["slowdown"] = np.minimum(f_c, l_c) / w["hw"]
    w["fifo_flush_chain"] = f_c / l_c
    w["fifo_flush_nochain"] = f_n / l_n
    w["chain_speedup_fifo"] = f_n / f_c
    w["chain_speedup_flush"] = l_n / l_c
    w = w.reset_index()
    for c in NUMERIC:
        out[c] = family_gmean(w, c)
    best = {}
    for B in sorted({k[0] for k in sw.columns}):
        if (B, "fifo", True) in sw and (B, "flush", True) in sw:
            t = pd.DataFrame({"family": sw.index.get_level_values("family"),
                              "v": np.minimum(sw[(B, "fifo", True)], sw[(B, "flush", True)]).values})
            best[B] = family_gmean(t, "v")
    out["best_B"] = int(min(best, key=best.get)) if best else None
    return out


def flips(base: dict, cur: dict, thr: float) -> dict:
    return {
        "slowdown": (base["slowdown"] <= thr) != (cur["slowdown"] <= thr),
        "fifo_flush_chain": (base["fifo_flush_chain"] < 1) != (cur["fifo_flush_chain"] < 1),
        "fifo_flush_nochain": (base["fifo_flush_nochain"] < 1) != (cur["fifo_flush_nochain"] < 1),
        "chain_speedup_fifo": (base["chain_speedup_fifo"] > 1) != (cur["chain_speedup_fifo"] > 1),
        "chain_speedup_flush": (base["chain_speedup_flush"] > 1) != (cur["chain_speedup_flush"] > 1),
        "best_B": base["best_B"] != cur["best_B"],
    }


def flip_points(base_df, cfg, base_concl, B0, thr) -> pd.DataFrame:
    """For each ASSUMED parameter, scan factors 1/16..64 and report where conclusions flip."""
    grid = np.exp(np.linspace(np.log(1 / 16), np.log(64), 49))
    rows = []
    for p in cfg["assumed"]:
        res = [(f, conclusions(base_df, variant(p, f), B0)) for f in grid]
        for c in NUMERIC + ["best_B"]:
            fl = [f for f, r in res if flips(base_concl, r, thr)[c]]
            up = [f for f in fl if f > 1]
            down = [f for f in fl if f < 1]
            rows.append({"param": p, "conclusion": c,
                         "flips_above_factor": round(min(up), 3) if up else None,
                         "flips_below_factor": round(max(down), 3) if down else None})
    return pd.DataFrame(rows)


def per_family_policy_flips(base_df, cfg, B0) -> pd.DataFrame:
    """Per family: factor of unchain / flush cost at which FIFO vs Flush (with chaining) flips."""
    grid = np.exp(np.linspace(np.log(1 / 16), np.log(64), 49))
    rows = []
    for fam, g in base_df.groupby("family"):
        b = conclusions(g, CostModel(), B0)["fifo_flush_chain"]
        for p in ("unchain", "flush", "fifo_chain_record"):
            hit = None
            for f in grid:
                r = conclusions(g, variant(p, f), B0)["fifo_flush_chain"]
                if (r < 1) != (b < 1):
                    if hit is None or abs(np.log(f)) < abs(np.log(hit)):
                        hit = f
            rows.append({"family": fam, "param": p, "fifo_over_flush_at_baseline": round(b, 4),
                         "flip_factor": round(hit, 3) if hit else None})
    return pd.DataFrame(rows)


def run(config: str | Path = ROOT / "configs/sweeps/sensitivity.yaml") -> dict:
    cfg = yaml.safe_load(Path(config).read_text())
    df = pd.read_csv(RESULTS / f"{cfg['source']}.csv")
    base_df = select_baseline(df, cfg)
    B0 = cfg["baseline"]["block_size"]
    thr = cfg.get("within_hw_threshold", 1.10)
    base = conclusions(base_df, CostModel(), B0)
    rows = [{"param": "baseline", "setting": "x1", "value": None, **base}]
    for p in cfg["assumed"]:
        for f in cfg["factors"]:
            rows.append({"param": p, "setting": f"x{f}", "value": f,
                         **conclusions(base_df, variant(p, f), B0)})
    for p, vals in cfg.get("alternatives", {}).items():
        for v in vals:
            c = replace(CostModel(), **{p: v})
            rows.append({"param": p, "setting": f"={v}", "value": v, **conclusions(base_df, c, B0)})
    table = pd.DataFrame(rows)
    fl = []
    for _, r in table.iterrows():
        f = flips(base, r.to_dict(), thr)
        fl.append({"param": r["param"], "setting": r["setting"],
                   **{f"flip_{k}": v for k, v in f.items()}})
    flips_df = pd.DataFrame(fl)
    table.to_csv(RESULTS / "sensitivity.csv", index=False)
    flips_df.to_csv(RESULTS / "sensitivity_flips.csv", index=False)
    fp = flip_points(base_df, cfg, base, B0, thr)
    fp.to_csv(RESULTS / "sensitivity_flip_points.csv", index=False)
    pf = per_family_policy_flips(base_df, cfg, B0)
    pf.to_csv(RESULTS / "sensitivity_policy_flips_by_family.csv", index=False)
    return {"baseline": base, "table": table, "flips": flips_df, "flip_points": fp, "by_family": pf}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/sweeps/sensitivity.yaml"))
    a = ap.parse_args(argv)
    out = run(a.config)
    pd.set_option("display.width", 160)
    print("baseline:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["baseline"].items()})
    print(out["table"].round(4).to_string(index=False))
    fp = out["flip_points"].dropna(subset=["flips_above_factor", "flips_below_factor"], how="all")
    print("\nflip points:\n" + (fp.to_string(index=False) if len(fp) else "  none in 1/16..64x"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
