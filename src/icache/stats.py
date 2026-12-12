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
    chained: int = 0                   # transfers through a patched (chained) jump
    prescreen_hits: int = 0            # indirect transfers resolved by the pre-screen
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
    # chaining (plan 4.3 "Measuring concern #4")
    chain_attempts: int = 0            # direct transfers that could be chained (src & dst resident)
    chains_created: int = 0
    chains_old_to_new: int = 0         # FIFO: created with no record
    chains_recorded: int = 0           # FIFO: newer->older, slot was free (or unlimited)
    chains_rejected_slot_full: int = 0 # FIFO abort-mode losses
    chains_replaced: int = 0           # FIFO replace-mode swaps
    fifo_chain_decisions: int = 0      # each costs fifo_chain_record cycles
    unchains: int = 0                  # chains undone at eviction (or by replace)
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
    def residency_rate(self) -> float:
        """(manager hits + chained + prescreen hits) / transfers."""
        return (self.hits + self.chained + self.prescreen_hits) / self.transfers if self.transfers else 0.0

    @property
    def chain_coverage(self) -> float:
        return self.chained / self.direct_transfers if self.direct_transfers else 0.0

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
            "residency_rate": self.residency_rate,
            "chain_coverage": self.chain_coverage,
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
        assert self.invocations + self.chained + self.prescreen_hits == self.transfers, \
            "invocations + chained + prescreen_hits != transfers"
        assert self.chains_created == (self.chains_old_to_new + self.chains_recorded
                                       + self.chains_replaced) or self.fifo_chain_decisions == 0
        assert self.direct_transfers + self.indirect_transfers == self.transfers
