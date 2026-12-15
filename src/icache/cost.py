"""Cycle cost model (plan 3.4).

The simulator only counts events; cycles are a linear function of those counts,
computed here.  The cost model can therefore be changed (e.g. for the
sensitivity study) without re-simulating.

Every constant has a source.  Values marked ASSUMED are not reported in [1]/[2]
and are the first ones the sensitivity study sweeps.

Accounting conventions
----------------------
* Every executed instruction -- useful or inserted jump -- costs ``instr``.
  That includes the (rewritten) CFI that ends a block.
* A manager hit/miss is charged *on top of* that instruction.
* ``chained_jump`` is the total cost of a transfer through a patched jump; the
  jump instruction's own cycle is already in ``exec``/``inserted``, so the
  breakdown charges ``chained_jump - instr`` extra per chained transfer
  (0 with the default "no extra penalty" value of 1).
"""
from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class CostModel:
    instr: float = 1                    # single-issue in-order core
    mgr_hit: float = 42                 # [2] 6.2 "between 40 and 45 cycles"; [1] 2.3.3 "about 40"
    mgr_miss_extra: float = 10          # ASSUMED: [2] 8.1 (Raw data-cache miss) transferable
    dram_latency: float = 26            # [2] 7.1.1 (alt 60)
    store_per_word: float = 2           # [2] 8.4: 16 cycles to store an 8-word block
    chain_create: float = 6             # [1] 2.3.3, [2] 6.2
    fifo_chain_record: float = 24       # [1] 2.3.3 "up to 24 additional cycles" (also sweep 12)
    chained_jump: float = 1             # ASSUMED: patched direct jump, no extra penalty
    indirect_prescreen_hit: float = 3   # [2] 7.1.5
    unchain: float = 10                 # ASSUMED: read back-pointer, rewrite CFI
    flush_base: float = 20              # ASSUMED: [2] 5.3 "very expensive", no figure
    flush_per_entry: float = 2          # ASSUMED: clearing the hash table
    hw_hit: float = 0                   # hardware hit hidden in the pipeline
    hw_miss: float | None = None        # ASSUMED: dram_latency + line_words (None -> derived)

    def sw_miss(self, B: int) -> float:
        """Software miss: mgr_hit + mgr_miss_extra + dram_latency + store_per_word * B."""
        return self.mgr_hit + self.mgr_miss_extra + self.dram_latency + self.store_per_word * B

    def hw_miss_cycles(self, line_words: int) -> float:
        return self.hw_miss if self.hw_miss is not None else self.dram_latency + line_words

    # used by sensitivity sweep
    def scaled(self, name: str, factor: float) -> "CostModel":
        from dataclasses import replace
        if name == "hw_miss" and self.hw_miss is None:
            raise ValueError("scale hw_miss via hw_miss_cycles(); set an explicit value")
        return replace(self, **{name: getattr(self, name) * factor})

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# Parameter table for the README / report (plan 3.4).
COST_TABLE = [
    ("instr", "1 cycle", "single-issue in-order core", False),
    ("mgr_hit", "42", "[2] 6.2 \"between 40 and 45 cycles\"; [1] 2.3.3 \"about 40 cycles\"", False),
    ("mgr_miss_extra", "10", "[2] 8.1 data-cache miss handling on Raw", True),
    ("dram_latency", "26 (alt 60)", "[2] 7.1.1", False),
    ("store_per_word", "2", "[2] 8.4: 16 cycles to store an 8-word block", False),
    ("chain_create", "6", "[1] 2.3.3, [2] 6.2", False),
    ("fifo_chain_record", "24", "[1] 2.3.3 \"up to 24 additional cycles\" (upper bound; also 12)", False),
    ("chained_jump", "1", "patched direct jump, no extra penalty", True),
    ("indirect_prescreen_hit", "3", "[2] 7.1.5", False),
    ("unchain", "10", "read back-pointer, rewrite CFI (~2 loads + 1 store + bookkeeping)", True),
    ("flush_base / flush_per_entry", "20 / 2", "[2] 5.3 \"very expensive\", no figure", True),
    ("hw_hit", "0", "hardware hit hidden in the pipeline", False),
    ("hw_miss", "dram_latency + line_words = 34", "DRAM round trip + 1 word/cycle fill", True),
]

SW_CATEGORIES = ("exec", "inserted", "mgr_hit", "miss", "chained", "prescreen",
                 "chain_create", "fifo_record", "unchain", "flush")
HW_CATEGORIES = ("exec", "hw_hit", "hw_miss")


def breakdown(stats, cfg, cost: CostModel | None = None) -> dict[str, float]:
    """Cycles split by category (plan 6 "Overhead breakdown")."""
    s, c, B = stats, cost or cfg.cost, cfg.block_size
    if cfg.policy == "hw":
        return {
            "exec": c.instr * s.instr_executed,
            "hw_hit": c.hw_hit * (s.line_accesses - s.misses),
            "hw_miss": c.hw_miss_cycles(cfg.hw_line_bytes // 4) * s.misses,
        }
    return {
        "exec": c.instr * s.instr_executed,
        "inserted": c.instr * s.inserted_jumps_executed,
        "mgr_hit": c.mgr_hit * s.hits,
        "miss": c.sw_miss(B) * s.misses,
        "chained": (c.chained_jump - c.instr) * s.chained,
        "prescreen": c.indirect_prescreen_hit * s.prescreen_hits,
        "chain_create": c.chain_create * s.chains_created,
        "fifo_record": c.fifo_chain_record * s.fifo_chain_decisions,
        "unchain": c.unchain * s.unchains,
        "flush": c.flush_base * s.flushes + c.flush_per_entry * s.flushed_entries,
    }


def cycles(stats, cfg, cost: CostModel | None = None) -> float:
    return float(sum(breakdown(stats, cfg, cost).values()))


# ---- the same model applied to a results table (for re-costing without re-running) ----
def cycles_from_row(row, cost: CostModel) -> float:
    """Recompute cycles for one results row (dict / pandas Series) under ``cost``."""
    if row["policy"] == "hw":
        return (cost.instr * row["instr_executed"]
                + cost.hw_hit * (row["line_accesses"] - row["misses"])
                + cost.hw_miss_cycles(int(row["hw_line_bytes"]) // 4) * row["misses"])
    B = int(row["block_size"])
    return (cost.instr * (row["instr_executed"] + row["inserted_jumps_executed"])
            + cost.mgr_hit * row["hits"]
            + cost.sw_miss(B) * row["misses"]
            + (cost.chained_jump - cost.instr) * row["chained"]
            + cost.indirect_prescreen_hit * row["prescreen_hits"]
            + cost.chain_create * row["chains_created"]
            + cost.fifo_chain_record * row["fifo_chain_decisions"]
            + cost.unchain * row["unchains"]
            + cost.flush_base * row["flushes"] + cost.flush_per_entry * row["flushed_entries"])


def cycles_df(df, cost: CostModel):
    """Vectorized ``cycles_from_row`` over a pandas DataFrame of results."""
    import numpy as np
    hw = df["policy"].to_numpy() == "hw"
    line_words = (df["hw_line_bytes"].to_numpy() // 4)
    hw_miss = cost.hw_miss if cost.hw_miss is not None else cost.dram_latency + line_words
    hw_cyc = (cost.instr * df["instr_executed"] + cost.hw_hit * (df["line_accesses"] - df["misses"])
              + hw_miss * df["misses"])
    B = df["block_size"]
    sw_miss = cost.mgr_hit + cost.mgr_miss_extra + cost.dram_latency + cost.store_per_word * B
    sw_cyc = (cost.instr * (df["instr_executed"] + df["inserted_jumps_executed"])
              + cost.mgr_hit * df["hits"] + sw_miss * df["misses"]
              + (cost.chained_jump - cost.instr) * df["chained"]
              + cost.indirect_prescreen_hit * df["prescreen_hits"]
              + cost.chain_create * df["chains_created"]
              + cost.fifo_chain_record * df["fifo_chain_decisions"]
              + cost.unchain * df["unchains"]
              + cost.flush_base * df["flushes"] + cost.flush_per_entry * df["flushed_entries"])
    return np.where(hw, hw_cyc, sw_cyc).astype(float)
