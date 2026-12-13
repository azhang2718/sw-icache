"""Trace-driven simulation driver.

``run(workload, cfg)`` walks the basic-block trace, expands each executed basic
block into its cache blocks (plan 3.2), and sends every inter-cache-block
transfer through the cache manager.  The same trace array is passed to every
policy (including the hardware cache), so all policies see the same trimmed
trace.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .config import SimConfig
from .cost import HW_CATEGORIES, SW_CATEGORIES, breakdown, cycles
from .bounds import cb_sequence, opt_misses
from .hwcache import run_hw
from .chaining import ChainingManager
from .manager import CacheManager
from .partition import Partition, partition
from .policies import make_policy
from .program import K_CALL, K_COND, K_FALL, K_INDIRECT, K_JUMP, K_RET, Workload
from .stats import Stats


@dataclass
class Result:
    cfg: SimConfig
    stats: Stats
    wall_s: float = 0.0
    extra: dict = field(default_factory=dict)

    def breakdown(self) -> dict:
        return breakdown(self.stats, self.cfg)

    @property
    def cycles(self) -> float:
        return cycles(self.stats, self.cfg)

    def row(self) -> dict:
        r = dict(self.cfg.as_row())
        r["key"] = self.cfg.key()
        r.update(self.stats.as_dict())
        b = breakdown(self.stats, self.cfg)
        for k in dict.fromkeys(SW_CATEGORIES + HW_CATEGORIES):   # fixed schema for every policy
            r[f"cyc_{k}"] = b.get(k, 0.0)
        r["cycles"] = self.cycles
        r["wall_s"] = self.wall_s
        r.update(self.extra)
        return r


def get_partition(w: Workload, B: int) -> Partition:
    """Partition of ``w`` at block size B, cached on the workload object."""
    cache = w.__dict__.setdefault("_partitions", {})
    p = cache.get(B)
    if p is None:
        p = cache[B] = partition(w.program, B)
    return p


def run(w: Workload, cfg: SimConfig, check: bool = False) -> Result:
    """Simulate ``cfg`` on ``w``.  The same trace array is used for every policy."""
    t0 = time.perf_counter()
    if cfg.policy == "hw":
        stats = run_hw(w, cfg.sram_bytes, cfg.hw_assoc, cfg.hw_line_bytes)
        return Result(cfg, stats, time.perf_counter() - t0)
    part = get_partition(w, cfg.block_size)
    if cfg.policy == "opt":
        return _run_opt(w, part, cfg, t0)
    stats = Stats()
    n_slots = part.n_cache_blocks if cfg.policy == "infinite" else None
    cls = ChainingManager if (cfg.chaining or cfg.indirect_prescreen) else CacheManager
    mgr = cls(cfg, part, make_policy(cfg.policy), stats, n_slots=n_slots)
    _drive(w, part, mgr, stats, cfg, check)
    stats.distinct_blocks = len(mgr.seen)
    if check:
        mgr.check()
        stats.check()
    return Result(cfg, stats, time.perf_counter() - t0)


def _run_opt(w: Workload, part: Partition, cfg: SimConfig, t0: float) -> Result:
    """Belady/OPT on the software cache's block sequence (no chaining)."""
    if cfg.chaining:
        raise ValueError("OPT bound is defined without chaining")
    # Run the normal (FIFO) simulation for the transfer/instruction counts, then
    # replace the miss counts with OPT's.
    stats = Stats()
    mgr = CacheManager(cfg.with_(policy="fifo"), part, make_policy("fifo"), stats)
    _drive(w, part, mgr, stats, cfg, False)
    seq = cb_sequence(w, part)
    assert len(seq) == stats.transfers
    m, e = opt_misses(seq, cfg.n_slots)
    useful = part.cb_useful
    stats.hits = stats.invocations - m
    stats.misses = stats.loads = m
    stats.evictions = e
    stats.distinct_blocks = len(mgr.seen)
    stats.slots_loaded = stats.words_loaded = m * cfg.block_size
    stats.overhead_slots_loaded = 0  # not tracked for OPT
    stats.util_samples = 0
    stats.util_sum = 0.0
    return Result(cfg, stats, time.perf_counter() - t0)


def _drive(w: Workload, part: Partition, mgr: CacheManager, st: Stats, cfg: SimConfig,
           check: bool) -> None:
    arr = w.program.arrays()
    n_instr = arr["n_instr"].tolist()
    kind = arr["kind"].tolist()
    ft = arr["fallthrough"].tolist()
    first = part.first_cb.tolist()
    pieces = part.pieces.tolist()
    trace = np.asarray(w.trace).tolist()

    xdir = mgr.direct_transfer
    xind = mgr.indirect_transfer
    sample_every = cfg.util_sample_every
    next_sample = sample_every

    instr = 0
    inserted = 0
    transfers = 0
    direct = 0
    indirect = 0
    prev_bb = -1
    prev_last_cb = None
    for bb in trace:
        cb = first[bb]
        # ---- transfer into this basic block ------------------------------------------
        if prev_bb < 0:
            transfers += 1
            direct += 1
            xdir(None, cb)              # first transfer of the trace (src=None): never chains
        else:
            k = kind[prev_bb]
            transfers += 1
            if k == K_RET or k == K_INDIRECT:
                indirect += 1
                xind(prev_last_cb, cb)  # never chained
            else:
                direct += 1
                if k == K_COND and ft[prev_bb] == bb:
                    inserted += 1       # not-taken path goes through an inserted jump
                xdir(prev_last_cb, cb)
        # ---- execute it ----------------------------------------------------------------
        instr += n_instr[bb]
        k = kind[bb]
        if k == K_FALL:
            inserted += 1
        p = pieces[bb]
        if p > 1:
            inserted += p - 1
            for i in range(1, p):        # inserted jumps between pieces: direct transfers
                transfers += 1
                direct += 1
                xdir(cb + i - 1, cb + i)
        prev_last_cb = cb + p - 1
        prev_bb = bb
        if transfers >= next_sample:
            mgr.sample_utilization()
            next_sample += sample_every
            if check:
                mgr.check()
    st.instr_executed = instr
    st.inserted_jumps_executed = inserted
    st.bb_executed = len(trace)
    st.transfers = transfers
    st.direct_transfers = direct
    st.indirect_transfers = indirect
