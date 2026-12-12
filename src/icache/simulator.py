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
from .cost import cycles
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

    @property
    def cycles(self) -> float:
        return cycles(self.stats, self.cfg.block_size, self.cfg.cost)

    def row(self) -> dict:
        r = dict(self.cfg.as_row())
        r["key"] = self.cfg.key()
        r.update(self.stats.as_dict())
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
    t0 = time.perf_counter()
    part = get_partition(w, cfg.block_size)
    stats = Stats()
    mgr = CacheManager(cfg, part, make_policy(cfg.policy), stats)
    _drive(w, part, mgr, stats, cfg, check)
    stats.distinct_blocks = len(mgr.seen)
    if check:
        mgr.check()
        stats.check()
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

    invoke = mgr.invoke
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
            invoke(None, cb)            # first transfer of the trace (src=None)
        else:
            k = kind[prev_bb]
            transfers += 1
            if k == K_RET or k == K_INDIRECT:
                indirect += 1
            else:
                direct += 1
                if k == K_COND and ft[prev_bb] == bb:
                    inserted += 1       # not-taken path goes through an inserted jump
            invoke(prev_last_cb, cb)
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
                invoke(cb + i - 1, cb + i)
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
