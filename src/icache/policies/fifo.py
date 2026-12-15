"""FIFO replacement: evict the block that was loaded first. Hits don't reorder."""
from __future__ import annotations

from collections import deque

from .base import ReplacementPolicy


class FIFOPolicy(ReplacementPolicy):
    name = "fifo"

    def __init__(self) -> None:
        self.q: deque[int] = deque()
        self.seq: dict[int, int] = {}  # cb -> load #, chaining uses this for old/new
        self._n = 0

    def on_load(self, cb: int) -> None:
        self.q.append(cb)
        self.seq[cb] = self._n
        self._n += 1

    def choose_victims(self) -> list[int]:
        return [self.q[0]]

    def on_evict(self, cb: int) -> None:
        if self.q and self.q[0] == cb:
            self.q.popleft()
        else:  # not expected for FIFO, but keep the structure consistent
            self.q.remove(cb)
        del self.seq[cb]

    def load_order(self, cb: int) -> int:
        return self.seq[cb]
