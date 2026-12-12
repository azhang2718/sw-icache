"""Event counters and derived metrics (plan 6)."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Stats:
    # execution
    instr_executed: int = 0            # useful (original) instructions
    inserted_jumps_executed: int = 0   # partitioning overhead instructions
    bb_executed: int = 0
    # transfers
    transfers: int = 0                 # all inter-cache-block control transfers
    direct_transfers: int = 0          # fall/jump/cond/call + inserted jumps
    indirect_transfers: int = 0        # ret + indirect
    invocations: int = 0               # manager invocations
    hits: int = 0
    misses: int = 0
    # memory
    loads: int = 0
    evictions: int = 0
    slots_loaded: int = 0
    overhead_slots_loaded: int = 0     # padding + inserted-jump slots loaded
    words_loaded: int = 0
    flushes: int = 0
    flushed_entries: int = 0           # resident blocks discarded by flushes
    # hardware cache only
    line_accesses: int = 0
    # utilization sampling
    util_samples: int = 0
    util_sum: float = 0.0
    # distinct cache blocks touched (compulsory-miss floor)
    distinct_blocks: int = 0

    # ---- derived ----------------------------------------------------------------------
    @property
    def lookup_hit_rate(self) -> float:
        return self.hits / self.invocations if self.invocations else 0.0

    @property
    def miss_rate(self) -> float:
        """SW: misses / transfers.  HW: line misses / line accesses."""
        if self.line_accesses:
            return self.misses / self.line_accesses
        return self.misses / self.transfers if self.transfers else 0.0

    @property
    def invocation_rate(self) -> float:
        return self.invocations / self.transfers if self.transfers else 0.0

    @property
    def utilization(self) -> float:
        return self.util_sum / self.util_samples if self.util_samples else 0.0

    @property
    def padding_overhead(self) -> float:
        return self.overhead_slots_loaded / self.slots_loaded if self.slots_loaded else 0.0

    @property
    def mpki(self) -> float:
        return 1000.0 * self.misses / self.instr_executed if self.instr_executed else 0.0

    def derived(self) -> dict:
        return {
            "lookup_hit_rate": self.lookup_hit_rate,
            "miss_rate": self.miss_rate,
            "invocation_rate": self.invocation_rate,
            "utilization": self.utilization,
            "padding_overhead": self.padding_overhead,
            "mpki": self.mpki,
        }

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(self.derived())
        return d

    def check(self) -> None:
        """Counter invariants (plan 7)."""
        assert self.hits + self.misses == self.invocations, "hits + misses != invocations"
        assert self.loads == self.misses
        assert self.direct_transfers + self.indirect_transfers == self.transfers
