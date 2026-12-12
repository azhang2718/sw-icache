"""M4: chaining (Flush, FIFO paper/unlimited, abort/replace), returns, pre-screen."""
import pytest

from icache.config import SimConfig
from icache.simulator import run
from icache.workloads import make_workload

from helpers import chain_program, wl

BIG = 64 * 32  # plenty of slots at B=8


def sim(prog, trace, **kw):
    kw.setdefault("sram_bytes", BIG)
    kw.setdefault("block_size", 8)
    return run(wl(prog, trace), SimConfig(**kw), check=True).stats


def test_flush_chaining_basic():
    s = sim(chain_program([2, 2]), [0, 1, 0, 1, 0, 1], policy="flush", chaining=True)
    assert (s.transfers, s.invocations, s.chained, s.chains_created) == (6, 3, 3, 2)
    assert s.fifo_chain_decisions == 0  # Flush: no recording


def test_first_transfer_never_chains():
    s = sim(chain_program([2]), [0], policy="fifo", chaining=True)
    assert s.chain_attempts == 0 and s.chains_created == 0


def test_fifo_old_to_new_not_recorded_new_to_old_recorded():
    s = sim(chain_program([2, 2]), [0, 1, 0, 1, 0, 1], policy="fifo", chaining=True)
    assert s.chains_old_to_new == 1 and s.chains_recorded == 1
    assert s.fifo_chain_decisions == 2 and s.chained == 3


ABORT_TRACE = [0, 1, 2, 1, 0, 2, 0]


def test_fifo_single_slot_abort():
    s = sim(chain_program([2, 2, 2]), ABORT_TRACE, policy="fifo", chaining=True,
            fifo_slot_full="abort")
    assert (s.chains_old_to_new, s.chains_recorded, s.chains_rejected_slot_full) == (3, 2, 1)
    assert (s.chains_created, s.fifo_chain_decisions, s.unchains) == (5, 6, 0)


def test_fifo_single_slot_replace():
    s = sim(chain_program([2, 2, 2]), ABORT_TRACE, policy="fifo", chaining=True,
            fifo_slot_full="replace")
    assert (s.chains_old_to_new, s.chains_recorded, s.chains_replaced) == (3, 2, 1)
    assert (s.chains_created, s.unchains, s.chains_rejected_slot_full) == (6, 1, 0)


def test_fifo_unlimited_records_everything():
    s = sim(chain_program([2, 2, 2]), ABORT_TRACE, policy="fifo", chaining=True,
            fifo_chain_mode="unlimited")
    assert (s.chains_recorded, s.chains_rejected_slot_full, s.chains_created) == (3, 0, 6)


def test_fifo_eviction_unchains_and_evicted_source_does_not_chain():
    # 2 slots: 0 miss; 0->1 miss chain(0,1); 1->0 hit chain(1,0) recorded in 0's slot;
    # 0->2 miss evicts 0 (oldest): unchain 1->0; src 0 is gone -> no chain 0->2.
    s = sim(chain_program([2, 2, 2]), [0, 1, 0, 2], policy="fifo", chaining=True, sram_bytes=64)
    assert s.unchains == 1
    assert s.chains_created == 2 and s.chain_attempts == 2


def test_flush_removes_source_so_no_chain():
    s = sim(chain_program([2, 2, 2]), [0, 1, 2], policy="flush", chaining=True, sram_bytes=64)
    assert s.flushes == 1 and s.chains_created == 1 and s.chain_attempts == 1


def test_returns_never_chained():
    s = sim(chain_program([2, 2], ["ret", "ret"]), [0, 1, 0, 1, 0, 1], policy="fifo", chaining=True)
    assert s.chained == 0 and s.invocations == s.transfers and s.chain_attempts == 0


def test_indirect_prescreen():
    prog = chain_program([2, 2, 2], ["indirect", "jump", "jump"])
    s = sim(prog, [0, 1, 0, 1, 0, 2], policy="fifo", indirect_prescreen=True)
    assert s.prescreen_hits == 1 and s.invocations == 5 and s.transfers == 6


def test_prescreen_entry_invalid_after_target_reload():
    # 2 slots, FIFO. site 0 learns target 1; 1 is evicted and reloaded -> stale entry
    prog = chain_program([2, 2, 2], ["indirect", "jump", "jump"])
    s = sim(prog, [0, 1, 2, 0, 1], policy="fifo", indirect_prescreen=True, sram_bytes=64)
    assert s.prescreen_hits == 0


@pytest.mark.parametrize("policy", ["fifo", "flush"])
@pytest.mark.parametrize("wname", ["mixed", "call_ret", "branchy"])
def test_chaining_never_increases_invocations(policy, wname):
    w = make_workload(wname, seed=0, target_instr=120_000)
    for kb in (1, 4):
        base = SimConfig(sram_bytes=kb * 1024, block_size=16, policy=policy, util_sample_every=997)
        a = run(w, base, check=True).stats
        b = run(w, base.with_(chaining=True), check=True).stats
        assert b.invocations <= a.invocations
        assert b.misses == a.misses  # chaining doesn't change what is resident


@pytest.mark.parametrize("mode,full", [("paper", "abort"), ("paper", "replace"), ("unlimited", "abort")])
def test_fifo_modes_invariants(mode, full):
    w = make_workload("mixed", seed=1, target_instr=150_000)
    c = SimConfig(sram_bytes=2048, block_size=8, policy="fifo", chaining=True,
                  fifo_chain_mode=mode, fifo_slot_full=full, indirect_prescreen=True,
                  util_sample_every=499)
    s = run(w, c, check=True).stats
    assert s.chained > 0
    if mode == "unlimited":
        assert s.chains_rejected_slot_full == 0
