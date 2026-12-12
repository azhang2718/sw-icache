"""SRAM slots and the block -> slot lookup table.

[1] uses a hash table and the cache is fully associative, so a Python dict
models the lookup table directly.  Pinned runtime code is subtracted from the
capacity before slots are created (see SimConfig.n_slots).
"""
from __future__ import annotations


class SRAM:
    def __init__(self, n_slots: int) -> None:
        if n_slots < 1:
            raise ValueError("SRAM needs at least one slot")
        self.n_slots = n_slots
        self.slots: list[int | None] = [None] * n_slots   # slot -> cache block id
        self.free: list[int] = list(range(n_slots - 1, -1, -1))
        self.lut: dict[int, int] = {}                        # cache block id -> slot

    def __contains__(self, cb: int) -> bool:
        return cb in self.lut

    def __len__(self) -> int:
        return len(self.lut)

    @property
    def full(self) -> bool:
        return not self.free

    def load(self, cb: int) -> int:
        if cb in self.lut:
            raise ValueError(f"block {cb} already resident")
        slot = self.free.pop()
        self.slots[slot] = cb
        self.lut[cb] = slot
        return slot

    def evict(self, cb: int) -> int:
        slot = self.lut.pop(cb)
        self.slots[slot] = None
        self.free.append(slot)
        return slot

    def resident(self) -> list[int]:
        return list(self.lut)

    def check(self) -> None:
        """Invariant: the LUT matches the SRAM contents."""
        for cb, slot in self.lut.items():
            assert self.slots[slot] == cb, (cb, slot)
        occupied = [s for s in self.slots if s is not None]
        assert len(occupied) == len(self.lut)
        assert len(self.free) + len(self.lut) == self.n_slots
        assert set(self.free).isdisjoint(self.lut.values())
