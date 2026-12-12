"""Replacement-policy interface.

A policy only decides *which* blocks leave; the manager performs the evictions
(so chain cleanup and statistics live in one place).
"""
from __future__ import annotations


class ReplacementPolicy:
    name = "base"
    #: True if a victim selection evicts every resident block (Flush).
    evicts_all = False

    def on_load(self, cb: int) -> None:
        raise NotImplementedError

    def on_hit(self, cb: int) -> None:
        """Called on a manager hit (FIFO/Flush ignore it; kept for LRU-style policies)."""

    def choose_victims(self) -> list[int]:
        """Blocks to evict to make room for one new block (SRAM is full)."""
        raise NotImplementedError

    def on_evict(self, cb: int) -> None:
        raise NotImplementedError

    def load_order(self, cb: int) -> int:
        """Monotonic load sequence number of a resident block (for FIFO chain rules)."""
        raise NotImplementedError
