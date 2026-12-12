"""M3: Flush, hardware I-cache, infinite and OPT bounds."""
from collections import OrderedDict

import numpy as np
import pytest

from icache.bounds import cb_sequence, next_use, opt_misses
from icache.config import SimConfig
from icache.hwcache import SetAssocCache, run_hw
from icache.program import BasicBlock, Program
from icache.simulator import get_partition, run
from icache.workloads import make_workload

from helpers import chain_program, wl


# ---- Flush -----------------------------------------------------------------------------
def test_flush_hand_trace():
    # 2 slots. Trace 0 1 0 2 0 1:
    # 0:miss[0] 1:miss[0,1] 0:hit 2:miss FLUSH(2) [2] 0:miss [2,0] 1:miss FLUSH(2) [1]
    prog = chain_program([2, 2, 2, 2], ["indirect"] * 4)
    r = run(wl(prog, [0, 1, 0, 2, 0, 1]), SimConfig(sram_bytes=64, block_size=8, policy="flush"),
            check=True)
    s = r.stats
    assert (s.hits, s.misses, s.flushes, s.flushed_entries, s.evictions) == (1, 5, 2, 4, 4)


# ---- hardware cache --------------------------------------------------------------------
def test_hw_set_mapping_and_lru():
    c = SetAssocCache(size_bytes=128, assoc=2, line_bytes=32)   # 2 sets
    assert c.n_sets == 2
    # lines 0,2,4 all map to set 0
    assert not c.access_line(0)
    assert not c.access_line(2)
    assert c.access_line(0)          # 0 becomes MRU
    assert not c.access_line(4)      # evicts LRU = 2
    assert c.access_line(0)
    assert not c.access_line(2)      # 2 was evicted
    assert not c.access_line(1)      # set 1 untouched so far
    assert (c.accesses, c.misses) == (7, 5)


def _reference_hw(lines_seq, size, assoc, line_bytes):
    n_sets = size // (assoc * line_bytes)
    sets = [OrderedDict() for _ in range(n_sets)]
    misses = 0
    for ln in lines_seq:
        s = sets[ln % n_sets]
        if ln in s:
            s.move_to_end(ln)
        else:
            misses += 1
            if len(s) == assoc:
                s.popitem(last=False)
            s[ln] = True
    return misses


@pytest.mark.parametrize("size,assoc", [(1024, 2), (2048, 1), (4096, 4)])
def test_hw_matches_reference(size, assoc):
    w = make_workload("mixed", seed=2, target_instr=100_000)
    st = run_hw(w, size, assoc, 32)
    a = w.program.arrays()
    seq = []
    for bb in w.trace.tolist():
        lo = int(a["start_pc"][bb]) >> 5
        hi = (int(a["start_pc"][bb]) + int(a["byte_len"][bb]) - 1) >> 5
        seq.extend(range(lo, hi + 1))
    assert st.line_accesses == len(seq)
    assert st.misses == _reference_hw(seq, size, assoc, 32)


def test_hw_block_spanning_lines():
    # one 10-instruction block at 0x1000 covers 40 bytes -> 2 lines of 32 B
    prog = Program("t", [BasicBlock(0, 0x1000, 10, "jump", [0])])
    st = run_hw(wl(prog, [0, 0, 0]), 1024, 2, 32)
    assert st.line_accesses == 6 and st.misses == 2


# ---- bounds ----------------------------------------------------------------------------
def test_next_use():
    seq = np.array([5, 7, 5, 5, 7, 9])
    assert next_use(seq).tolist() == [2, 4, 3, 6, 6, 6]


def test_opt_hand():
    # 2 slots: a b c a b -> OPT: miss a, miss b, miss c (evict b: next use 4 > a's 3),
    # hit a, miss b  => 4 misses
    assert opt_misses(np.array([1, 2, 3, 1, 2]), 2) == (4, 2)


def test_cb_sequence_expands_pieces():
    prog = chain_program([20, 3])  # B=8: block 0 -> 3 pieces, block 1 -> 1 piece
    w = wl(prog, [0, 1, 0])
    part = get_partition(w, 8)
    assert cb_sequence(w, part).tolist() == [0, 1, 2, 3, 0, 1, 2]


@pytest.mark.parametrize("wname", ["mixed", "phased", "branchy"])
def test_opt_le_fifo_flush(wname):
    w = make_workload(wname, seed=0, target_instr=150_000)
    for kb in (1, 2, 4):
        c = SimConfig(sram_bytes=kb * 1024, block_size=16)
        opt = run(w, c.with_(policy="opt")).stats.misses
        fifo = run(w, c.with_(policy="fifo")).stats.misses
        flush = run(w, c.with_(policy="flush")).stats.misses
        inf = run(w, c.with_(policy="infinite")).stats
        assert inf.misses == inf.distinct_blocks <= opt <= min(fifo, flush)


def test_same_trace_across_policies():
    w = make_workload("mixed", seed=1, target_instr=100_000)
    counts = set()
    for pol in ("fifo", "flush", "hw", "opt", "infinite"):
        counts.add(run(w, SimConfig(sram_bytes=2048, block_size=16, policy=pol)).stats.instr_executed)
    assert len(counts) == 1


def test_hw_cycles():
    prog = Program("t", [BasicBlock(0, 0x1000, 10, "jump", [0])])
    r = run(wl(prog, [0, 0]), SimConfig(sram_bytes=1024, policy="hw"))
    # 20 instructions + 2 misses * (26 + 8)
    assert r.cycles == 20 + 2 * 34
