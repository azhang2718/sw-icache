"""Cycle cost model.

The simulator only counts events; cycles are a linear function of those counts,
computed here.  That means the cost model can be changed (e.g. for the
sensitivity study) without re-simulating.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    instr: float = 1            # single-issue in-order core
    mgr_hit: float = 42         # [2] 6.2: "between 40 and 45 cycles"
    mgr_miss_extra: float = 10  # ASSUMED: [2] 8.1 data-cache miss handling
    dram_latency: float = 26    # [2] 7.1.1
    store_per_word: float = 2   # [2] 8.4: 16 cycles for an 8-word block
    hw_hit: float = 0           # hardware hit hidden in the pipeline
    hw_miss: float | None = None  # ASSUMED: dram_latency + line_words (None -> derived)

    def sw_miss(self, B: int) -> float:
        return self.mgr_hit + self.mgr_miss_extra + self.dram_latency + self.store_per_word * B


    def hw_miss_cycles(self, line_words: int) -> float:
        return self.hw_miss if self.hw_miss is not None else self.dram_latency + line_words


def cycles(stats, cfg) -> float:
    s, cost, B = stats, cfg.cost, cfg.block_size
    if cfg.policy == "hw":
        return (cost.instr * s.instr_executed + cost.hw_hit * (s.line_accesses - s.misses)
                + cost.hw_miss_cycles(cfg.hw_line_bytes // 4) * s.misses)
    return (cost.instr * (s.instr_executed + s.inserted_jumps_executed)
            + cost.mgr_hit * s.hits
            + cost.sw_miss(B) * s.misses)
