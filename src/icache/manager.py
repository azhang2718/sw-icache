"""The software cache manager (runtime system).

On every non-chained transfer the rewritten CFI enters the manager, which looks
the destination up in the lookup table; on a miss it frees space using the
replacement policy, then loads the block from DRAM into an SRAM slot.
"""
from __future__ import annotations

from .config import SimConfig
from .memory import SRAM
from .partition import Partition
from .policies.base import ReplacementPolicy
from .stats import Stats


class CacheManager:
    def __init__(self, cfg: SimConfig, part: Partition, policy: ReplacementPolicy, stats: Stats,
                 n_slots: int | None = None) -> None:
        self.cfg = cfg
        self.part = part
        self.policy = policy
        self.stats = stats
        self.sram = SRAM(n_slots if n_slots is not None else cfg.n_slots)
        self.lut = self.sram.lut            # alias for the hot path
        self.B = cfg.block_size
        self.useful = part.cb_useful.tolist()
        self.useful_resident = 0
        self.seen: set[int] = set()

    # ---- hooks for chaining (overridden / extended in chaining.py) --------------------
    def _before_evict(self, cb: int) -> None:
        pass

    def _after_flush(self) -> None:
        pass

    # ---- transfers (no chaining / prescreen in the baseline) --------------------------
    def direct_transfer(self, src: int | None, dst: int) -> None:
        self.invoke(src, dst)

    def indirect_transfer(self, src: int | None, dst: int) -> None:
        self.invoke(src, dst)

    # ---- core -------------------------------------------------------------------------
    def invoke(self, src: int | None, dst: int) -> bool:
        """Manager invocation for a transfer to ``dst``. Returns True on a hit."""
        st = self.stats
        st.invocations += 1
        if dst in self.lut:
            st.hits += 1
            self.policy.on_hit(dst)
            return True
        st.misses += 1
        if self.sram.full:  # miss + full -> make room first
            victims = self.policy.choose_victims()
            if self.policy.evicts_all:
                self.flush(victims)
            else:
                for v in victims:
                    self.evict(v)
        self.load(dst)
        return False

    def load(self, cb: int) -> None:
        st = self.stats
        self.sram.load(cb)
        self.policy.on_load(cb)
        st.loads += 1
        st.slots_loaded += self.B
        st.words_loaded += self.B
        u = self.useful[cb]
        st.overhead_slots_loaded += self.B - u
        self.useful_resident += u
        self.seen.add(cb)

    def evict(self, cb: int) -> None:
        self._before_evict(cb)
        self.sram.evict(cb)
        self.policy.on_evict(cb)
        self.useful_resident -= self.useful[cb]
        self.stats.evictions += 1

    def flush(self, victims: list[int]) -> None:
        st = self.stats
        st.flushes += 1
        st.flushed_entries += len(victims)
        for v in victims:
            self.sram.evict(v)
            self.policy.on_evict(v)
            self.useful_resident -= self.useful[v]
        st.evictions += len(victims)
        self._after_flush()

    def sample_utilization(self) -> None:
        n = len(self.lut)
        if n:
            self.stats.util_sum += self.useful_resident / (n * self.B)
            self.stats.util_samples += 1

    def check(self) -> None:
        self.sram.check()
        assert self.useful_resident == sum(self.useful[c] for c in self.lut)
