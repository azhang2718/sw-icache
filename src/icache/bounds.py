"""Bounds on the software cache: infinite capacity and Belady/OPT (plan 4.6).

OPT is computed offline on the software cache's block-access sequence (the
destination of every inter-cache-block transfer): on a miss with a full SRAM,
evict the resident block whose next use is furthest in the future.
"""
from __future__ import annotations

import heapq

import numpy as np

from .partition import Partition
from .program import Workload


def cb_sequence(w: Workload, part: Partition) -> np.ndarray:
    """Cache-block access sequence: every piece of every executed basic block."""
    tr = np.asarray(w.trace, dtype=np.int64)
    starts = part.first_cb[tr]
    counts = part.pieces[tr]
    total = int(counts.sum())
    offs = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.repeat(starts, counts) + offs


def next_use(seq: np.ndarray) -> np.ndarray:
    """next_use[i] = index of the next access to seq[i] after i (len(seq) if none)."""
    n = len(seq)
    nxt = np.full(n, n, dtype=np.int64)
    if n == 0:
        return nxt
    order = np.lexsort((np.arange(n), seq))       # group by block, in time order
    s = seq[order]
    same = s[1:] == s[:-1]
    nxt[order[:-1][same]] = order[1:][same]
    return nxt


def opt_misses(seq: np.ndarray, n_slots: int) -> tuple[int, int]:
    """(misses, evictions) of Belady's OPT with ``n_slots`` slots."""
    nu = next_use(seq).tolist()
    s = seq.tolist()
    resident: dict[int, int] = {}   # block -> its current next-use index
    heap: list[tuple[int, int]] = []  # (-next_use, block), lazily invalidated
    misses = evictions = 0
    for i, b in enumerate(s):
        n = nu[i]
        if b in resident:
            resident[b] = n
            heapq.heappush(heap, (-n, b))
            continue
        misses += 1
        if len(resident) >= n_slots:
            while True:  # skip stale heap entries
                negn, v = heapq.heappop(heap)
                if resident.get(v) == -negn:
                    break
            del resident[v]
            evictions += 1
        resident[b] = n
        heapq.heappush(heap, (-n, b))
    return misses, evictions
