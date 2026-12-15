"""Flush replacement: SRAM full -> evict everything (pinned runtime isn't in the slots)."""
from __future__ import annotations

from .base import ReplacementPolicy


class FlushPolicy(ReplacementPolicy):
    name = "flush"
    evicts_all = True

    def __init__(self) -> None:
        self.seq: dict[int, int] = {}
        self._n = 0

    def on_load(self, cb: int) -> None:
        self.seq[cb] = self._n
        self._n += 1

    def choose_victims(self) -> list[int]:
        return list(self.seq)

    def on_evict(self, cb: int) -> None:
        del self.seq[cb]

    def load_order(self, cb: int) -> int:
        return self.seq[cb]
