"""Simulation configuration."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Literal

from .cost import CostModel

Policy = Literal["fifo", "flush", "hw", "opt", "infinite"]


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class SimConfig:
    sram_bytes: int                  # total capacity; slots = (sram_bytes - reserved) // (4*B)
    block_size: int = 16             # B in instructions: 8, 16, 32
    policy: Policy = "fifo"
    chaining: bool = False
    fifo_chain_mode: Literal["paper", "unlimited"] = "paper"   # plan 4.3
    fifo_slot_full: Literal["abort", "replace"] = "abort"      # plan 4.3
    indirect_prescreen: bool = False                           # plan 4.4
    runtime_reserved_bytes: int = 0  # pinned runtime/manager code (non-replaceable)
    cost: CostModel = field(default_factory=CostModel)
    workload: str = ""
    seed: int = 0
    # hardware I-cache geometry (policy == "hw"); defaults follow [1] 3.1
    hw_assoc: int = 2
    hw_line_bytes: int = 32
    # sample utilization every N transfers
    util_sample_every: int = 10_000

    def __post_init__(self) -> None:
        if self.block_size < 2:
            raise ConfigError("block_size must be >= 2 (a split piece needs room for a jump)")
        if self.policy not in ("fifo", "flush", "hw", "opt", "infinite"):
            raise ConfigError(f"unknown policy {self.policy!r}")
        if self.policy != "infinite" and self.policy != "hw" and self.n_slots < 1:
            raise ConfigError(
                f"SRAM of {self.sram_bytes} B leaves no room for one {self.block_bytes} B block "
                f"after {self.runtime_reserved_bytes} B of pinned runtime code")
        if self.policy == "hw":
            if self.sram_bytes % (self.hw_assoc * self.hw_line_bytes):
                raise ConfigError("hw cache size must be a multiple of assoc * line size")
            n_sets = self.sram_bytes // (self.hw_assoc * self.hw_line_bytes)
            if n_sets < 1 or n_sets & (n_sets - 1):
                raise ConfigError("hw cache needs a power-of-two number of sets")

    @property
    def block_bytes(self) -> int:
        return 4 * self.block_size

    @property
    def n_slots(self) -> int:
        return (self.sram_bytes - self.runtime_reserved_bytes) // self.block_bytes

    def with_(self, **kw) -> "SimConfig":
        return replace(self, **kw)

    def as_row(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "cost"}
        return d

    def key(self) -> str:
        """Stable hash of everything that affects the simulated event counts.

        The cost model is *not* part of the key: cycles are computed from event
        counts afterwards, so changing a cost constant never needs a re-run.
        """
        return hashlib.sha1(json.dumps(self.as_row(), sort_keys=True).encode()).hexdigest()[:16]
