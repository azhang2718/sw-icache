"""M5: cost model and cycle breakdown."""
import pandas as pd
import pytest

from icache.config import SimConfig
from icache.cost import CostModel, breakdown, cycles, cycles_df, cycles_from_row
from icache.simulator import run
from icache.workloads import make_workload

from helpers import chain_program, wl


def test_derived_miss_costs_match_plan():
    c = CostModel()
    assert c.sw_miss(8) == 94 and c.sw_miss(16) == 110
    assert c.chain_create + c.fifo_chain_record == 30
    assert c.hw_miss_cycles(8) == 34


def test_hand_cycles_flush_chaining():
    # blocks of 2 instrs; trace 0 1 0 1 0 1, Flush + chaining, B=8:
    # 12 instr, 2 misses (94 each), 1 hit (42), 3 chained (no extra), 2 chains created (6 each)
    r = run(wl(chain_program([2, 2]), [0, 1, 0, 1, 0, 1]),
            SimConfig(sram_bytes=2048, block_size=8, policy="flush", chaining=True))
    assert r.cycles == 12 + 2 * 94 + 42 + 2 * 6


def test_hand_cycles_fifo_record():
    r = run(wl(chain_program([2, 2]), [0, 1, 0, 1, 0, 1]),
            SimConfig(sram_bytes=2048, block_size=8, policy="fifo", chaining=True))
    assert r.cycles == 12 + 2 * 94 + 42 + 2 * (6 + 24)


@pytest.mark.parametrize("policy,chaining", [("fifo", False), ("fifo", True), ("flush", True), ("hw", False)])
def test_breakdown_sums_to_total_and_recost_matches(policy, chaining):
    w = make_workload("mixed", seed=0, target_instr=100_000)
    cfg = SimConfig(sram_bytes=2048, block_size=16, policy=policy, chaining=chaining,
                    indirect_prescreen=chaining)
    r = run(w, cfg)
    row = r.row()
    parts = sum(v for k, v in row.items() if k.startswith("cyc_"))
    assert parts == pytest.approx(row["cycles"])
    # re-costing from the results row reproduces the simulator's number...
    assert cycles_from_row(row, cfg.cost) == pytest.approx(row["cycles"])
    assert cycles_df(pd.DataFrame([row]), cfg.cost)[0] == pytest.approx(row["cycles"])
    # ...and under a different cost model equals a fresh cycles() computation
    c2 = CostModel(unchain=40, flush_base=80, mgr_hit=45, dram_latency=60)
    assert cycles_from_row(row, c2) == pytest.approx(cycles(r.stats, cfg, c2))


def test_breakdown_categories_present():
    w = make_workload("call_ret", seed=0, target_instr=50_000)
    r = run(w, SimConfig(sram_bytes=1024, block_size=8, policy="fifo", chaining=True))
    b = r.breakdown()
    assert set(b) == {"exec", "inserted", "mgr_hit", "miss", "chained", "prescreen",
                      "chain_create", "fifo_record", "unchain", "flush"}
    assert b["fifo_record"] > 0 and b["flush"] == 0
