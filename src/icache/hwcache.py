"""Hardware I-cache baseline (plan 4.6).

A standard set-associative cache with LRU replacement.  Defaults follow [1]
3.1: 32 KB, 2-way, 32-byte (8-word) lines.  It caches the *original* code, so
there is no manager, padding or inserted-jump overhead.

For each executed basic block every line covering
``[start_pc, start_pc + byte_len)`` is touched once.  Real traces have real
addresses; synthetic workloads get a contiguous layout address per block.
"""
from __future__ import annotations

import numpy as np

from .program import Workload
from .stats import Stats


class SetAssocCache:
    def __init__(self, size_bytes: int, assoc: int, line_bytes: int) -> None:
        if line_bytes & (line_bytes - 1):
            raise ValueError("line size must be a power of two")
        self.assoc = assoc
        self.line_bytes = line_bytes
        self.n_sets = size_bytes // (assoc * line_bytes)
        if self.n_sets < 1 or self.n_sets & (self.n_sets - 1):
            raise ValueError("number of sets must be a power of two >= 1")
        self.line_shift = line_bytes.bit_length() - 1
        # each set: list of tags, most-recently-used last
        self.sets: list[list[int]] = [[] for _ in range(self.n_sets)]
        self.accesses = 0
        self.misses = 0

    def access_line(self, line: int) -> bool:
        """Access one line address (byte address >> line_shift). Returns True on a hit."""
        self.accesses += 1
        s = self.sets[line & (self.n_sets - 1)]
        tag = line >> 0  # full line address as tag (set bits included; harmless)
        if tag in s:
            if s[-1] != tag:
                s.remove(tag)
                s.append(tag)
            return True
        self.misses += 1
        if len(s) >= self.assoc:
            s.pop(0)
        s.append(tag)
        return False


def block_lines(w: Workload, line_bytes: int) -> list[tuple[int, ...]]:
    """For each basic block, the line addresses it covers."""
    a = w.program.arrays()
    shift = line_bytes.bit_length() - 1
    lo = a["start_pc"] >> shift
    hi = (a["start_pc"] + a["byte_len"] - 1) >> shift
    return [tuple(range(int(l), int(h) + 1)) for l, h in zip(lo, hi)]


def run_hw(w: Workload, size_bytes: int, assoc: int = 2, line_bytes: int = 32) -> Stats:
    cache = SetAssocCache(size_bytes, assoc, line_bytes)
    lines = block_lines(w, line_bytes)
    n_instr = w.program.arrays()["n_instr"]
    trace = np.asarray(w.trace)
    access = cache.access_line
    seen: set[int] = set()
    for bb in trace.tolist():
        for ln in lines[bb]:
            access(ln)
    for bb in np.unique(trace).tolist():
        seen.update(lines[bb])
    st = Stats()
    st.instr_executed = int(n_instr[trace].sum())
    st.bb_executed = len(trace)
    st.line_accesses = cache.accesses
    st.misses = cache.misses
    st.loads = cache.misses
    st.words_loaded = cache.misses * (line_bytes // 4)
    st.distinct_blocks = len(seen)
    return st
