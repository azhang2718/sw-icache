"""M2: partitioner, SRAM/LUT, FIFO, baseline manager (hand-computed)."""
import pytest

from icache.config import ConfigError, SimConfig
from icache.memory import SRAM
from icache.partition import n_pieces, partition
from icache.policies.fifo import FIFOPolicy
from icache.program import BasicBlock, Program
from icache.simulator import run
from icache.workloads import make_workload

from helpers import chain_program, wl


# ---- partitioner ---------------------------------------------------------------------
@pytest.mark.parametrize("n,extra,B,expect", [
    (1, 0, 8, 1), (8, 0, 8, 1), (9, 0, 8, 2), (15, 0, 8, 2), (16, 0, 8, 3),
    (7, 1, 8, 1), (8, 1, 8, 2),          # fall block: needs room for the inserted jump
    (17, 0, 16, 2), (31, 0, 16, 2), (32, 0, 16, 3),
])
def test_n_pieces(n, extra, B, expect):
    assert n_pieces(n, extra, B) == expect
    if extra == 0 and n > B:
        assert expect == -(-(n - 1) // (B - 1))   # plan's closed form


def test_partition_pad_split_fall():
    p = Program("t", [
        BasicBlock(0, 0, 3, "jump", [1]),     # pad: 3 useful + 5 nops
        BasicBlock(1, 12, 20, "jump", [2]),   # split at B=8: 7+7+6
        BasicBlock(2, 92, 8, "fall", [3]),    # 8 + inserted jump > 8 -> 7 | 1+jump
        BasicBlock(3, 124, 4, "cond", [0, 4], 4),
        BasicBlock(4, 140, 1, "ret", []),
    ])
    part = partition(p, 8)
    assert part.pieces.tolist() == [1, 3, 2, 1, 1]
    assert part.first_cb.tolist() == [0, 1, 4, 6, 7]
    assert part.cb_useful.tolist() == [3, 7, 7, 6, 7, 1, 4, 1]
    assert part.cb_jump_slots.tolist() == [0, 1, 1, 0, 1, 1, 1, 0]
    assert part.cb_overhead.tolist() == [5, 1, 1, 2, 1, 7, 4, 7]


# ---- memory --------------------------------------------------------------------------
def test_sram_lut():
    s = SRAM(2)
    s.load(10)
    s.load(11)
    assert s.full and 10 in s and len(s) == 2
    s.evict(10)
    s.load(12)
    s.check()
    with pytest.raises(ValueError):
        s.load(12)


def test_config_rejects_tiny_sram():
    with pytest.raises(ConfigError):
        SimConfig(sram_bytes=64, block_size=16, runtime_reserved_bytes=32)
    SimConfig(sram_bytes=64, block_size=16)  # exactly one slot is fine


# ---- FIFO ----------------------------------------------------------------------------
def test_fifo_order_hits_dont_reorder():
    f = FIFOPolicy()
    for cb in (1, 2, 3):
        f.on_load(cb)
    f.on_hit(1)
    assert f.choose_victims() == [1]
    f.on_evict(1)
    assert f.choose_victims() == [2]
    assert f.load_order(3) > f.load_order(2)


def test_fifo_hand_trace():
    # 4 one-piece blocks, 2 slots, B=8. Trace: 0 1 0 2 0 1
    # 0:miss[0]  1:miss[0,1]  0:hit  2:miss evict0 [1,2]  0:miss evict1 [2,0]  1:miss evict2 [0,1]
    prog = chain_program([2, 2, 2, 2], ["indirect"] * 4)
    r = run(wl(prog, [0, 1, 0, 2, 0, 1]), SimConfig(sram_bytes=64, block_size=8, policy="fifo"),
            check=True)
    s = r.stats
    assert (s.transfers, s.invocations, s.hits, s.misses, s.evictions) == (6, 6, 1, 5, 3)
    assert s.instr_executed == 12
    assert s.distinct_blocks == 3


def test_split_block_internal_transfers():
    # one 20-instr block at B=8 -> 3 pieces; looping on itself
    prog = chain_program([20])
    r = run(wl(prog, [0, 0, 0]), SimConfig(sram_bytes=4 * 32 * 8, block_size=8), check=True)
    s = r.stats
    # 3 entries + 2 internal transfers each
    assert s.transfers == 3 + 3 * 2
    assert s.inserted_jumps_executed == 3 * 2
    assert s.misses == 3 and s.hits == 6


def test_inserted_jumps_fall_and_cond():
    prog = Program("t", [
        BasicBlock(0, 0, 2, "fall", [1]),
        BasicBlock(1, 8, 2, "cond", [0, 2], 2),
        BasicBlock(2, 16, 2, "jump", [0]),
    ])
    # 0 ->(fall) 1 ->(taken) 0 ->(fall) 1 ->(not taken) 2
    r = run(wl(prog, [0, 1, 0, 1, 2]), SimConfig(sram_bytes=1024, block_size=8), check=True)
    assert r.stats.inserted_jumps_executed == 2 + 1


def test_invariants_on_synthetic():
    w = make_workload("mixed", seed=0, target_instr=200_000)
    for B in (8, 16, 32):
        r = run(w, SimConfig(sram_bytes=2048, block_size=B, policy="fifo", util_sample_every=500),
                check=True)
        s = r.stats
        assert s.invocations == s.transfers  # no chaining yet
        assert s.misses >= s.distinct_blocks
        assert 0 < s.utilization <= 1


def test_infinite_capacity_misses_equal_distinct_blocks():
    w = make_workload("call_ret", seed=0, target_instr=100_000)
    r = run(w, SimConfig(sram_bytes=1 << 24, block_size=16), check=True)
    assert r.stats.misses == r.stats.distinct_blocks
