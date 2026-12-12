"""Static program model (basic-block table) and dynamic traces.

Both real traces (tools/trace/normalize.py) and synthetic workloads
(icache.workloads) produce exactly this format:

* ``program.json`` -- the static basic-block table.
* ``bb_trace.npy`` -- the dynamic sequence of basic-block IDs (uint32).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

ExitKind = Literal["fall", "jump", "cond", "call", "ret", "indirect"]
EXIT_KINDS: tuple[str, ...] = ("fall", "jump", "cond", "call", "ret", "indirect")

# Integer codes used by the simulator's inner loop.
K_FALL, K_JUMP, K_COND, K_CALL, K_RET, K_INDIRECT = range(6)
KIND_CODE = {k: i for i, k in enumerate(EXIT_KINDS)}


@dataclass
class BasicBlock:
    id: int
    start_pc: int          # real address (real traces) or synthetic layout address
    n_instr: int           # includes the terminating CFI, if any
    exit_kind: ExitKind
    succs: list[int] = field(default_factory=list)  # static successors (empty for ret/indirect)
    # For "cond" blocks: the successor reached when the branch is NOT taken.
    # (Needed because the not-taken path needs an inserted jump, [2] 4.1.1.)
    fallthrough: int | None = None
    n_bytes: int | None = None  # byte length (differs from 4*n_instr with RVC); None -> 4*n_instr

    def __post_init__(self) -> None:
        if self.exit_kind not in EXIT_KINDS:
            raise ValueError(f"bad exit_kind {self.exit_kind!r}")
        if self.n_instr < 1:
            raise ValueError("a basic block has at least one instruction")

    @property
    def byte_len(self) -> int:
        return self.n_bytes if self.n_bytes is not None else 4 * self.n_instr


@dataclass
class Program:
    name: str
    blocks: list[BasicBlock]
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for i, b in enumerate(self.blocks):
            if b.id != i:
                raise ValueError(f"block ids must be dense 0..n-1 (block {i} has id {b.id})")

    def __len__(self) -> int:
        return len(self.blocks)

    # ---- arrays used by the simulator -------------------------------------------------
    def arrays(self) -> dict[str, np.ndarray]:
        n = len(self.blocks)
        ft = np.full(n, -1, dtype=np.int64)
        for b in self.blocks:
            if b.exit_kind == "cond" and b.fallthrough is not None:
                ft[b.id] = b.fallthrough
        return {
            "n_instr": np.array([b.n_instr for b in self.blocks], dtype=np.int64),
            "kind": np.array([KIND_CODE[b.exit_kind] for b in self.blocks], dtype=np.int64),
            "start_pc": np.array([b.start_pc for b in self.blocks], dtype=np.int64),
            "byte_len": np.array([b.byte_len for b in self.blocks], dtype=np.int64),
            "fallthrough": ft,
        }

    # ---- (de)serialization ------------------------------------------------------------
    def to_json(self) -> dict:
        return {"name": self.name, "meta": self.meta, "blocks": [asdict(b) for b in self.blocks]}

    @classmethod
    def from_json(cls, d: dict) -> "Program":
        return cls(d["name"], [BasicBlock(**b) for b in d["blocks"]], d.get("meta", {}))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json()))

    @classmethod
    def load(cls, path: str | Path) -> "Program":
        return cls.from_json(json.loads(Path(path).read_text()))


@dataclass
class Workload:
    """A program plus the dynamic trace that runs on it."""
    program: Program
    trace: np.ndarray  # uint32 basic-block ids

    @property
    def name(self) -> str:
        return self.program.name

    def instr_count(self) -> int:
        n = self.program.arrays()["n_instr"]
        return int(n[self.trace].sum())

    def validate(self) -> None:
        """Check every consecutive pair in the trace is a legal edge."""
        blocks = self.program.blocks
        tr = self.trace
        if len(tr) and int(tr.max()) >= len(blocks):
            raise ValueError("trace references unknown block id")
        for a, b in zip(tr[:-1].tolist(), tr[1:].tolist()):
            blk = blocks[a]
            if blk.exit_kind in ("ret", "indirect"):
                continue
            if b not in blk.succs:
                raise ValueError(f"illegal transfer {a}->{b} ({blk.exit_kind}, succs={blk.succs})")


def save_workload(w: Workload, directory: str | Path) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    w.program.save(d / "program.json")
    np.save(d / "bb_trace.npy", w.trace.astype(np.uint32))


def load_workload(directory: str | Path, mmap: bool = True) -> Workload:
    d = Path(directory)
    prog = Program.load(d / "program.json")
    trace = np.load(d / "bb_trace.npy", mmap_mode="r" if mmap else None)
    return Workload(prog, trace)
