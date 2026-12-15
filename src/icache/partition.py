"""Partitioning basic blocks into fixed-size cache blocks ([2] 4.1.1).

* ``n_instr <= B`` -> one cache block, padded with nops to B slots.
* ``n_instr > B``  -> split into pieces; every piece but the last ends in an
  inserted jump to the next piece (so holds B-1 useful instructions).
* A ``fall`` block has no CFI of its own but its successor may not be adjacent
  in SRAM, so it needs an inserted jump (effective length ``n_instr + 1``).
* A ``cond`` block's *not-taken* path needs the same inserted jump, executed
  only when the branch falls through.

Inserted jumps are executed overhead instructions (1 cycle each), counted
separately from useful instructions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .program import K_COND, K_FALL, Program


def n_pieces(n_instr: int, extra: int, B: int) -> int:
    L = n_instr + extra
    if L <= B:
        return 1
    return 1 + -(-(L - B) // (B - 1))   # 1 + ceil((L-B)/(B-1))


@dataclass
class Partition:
    B: int
    first_cb: np.ndarray       # bb id -> id of its first cache block
    pieces: np.ndarray         # bb id -> number of cache blocks
    cb_bb: np.ndarray          # cache block id -> bb id
    cb_useful: np.ndarray      # cache block id -> useful (original) instructions held
    cb_overhead: np.ndarray    # cache block id -> inserted-jump + padding slots
    cb_jump_slots: np.ndarray  # cache block id -> inserted-jump slots

    @property
    def n_cache_blocks(self) -> int:
        return len(self.cb_bb)


def partition(program: Program, B: int) -> Partition:
    if B < 2:
        raise ValueError("B must be >= 2")
    a = program.arrays()
    n = a["n_instr"]
    kind = a["kind"]
    nb = len(n)
    extra = ((kind == K_FALL) | (kind == K_COND)).astype(np.int64)
    pieces = np.array([n_pieces(int(n[i]), int(extra[i]), B) for i in range(nb)], dtype=np.int64)
    first = np.zeros(nb, dtype=np.int64)
    if nb:
        first[1:] = np.cumsum(pieces)[:-1]
    total = int(pieces.sum())
    cb_bb = np.repeat(np.arange(nb, dtype=np.int64), pieces)
    useful = np.empty(total, dtype=np.int64)
    jumps = np.empty(total, dtype=np.int64)
    for i in range(nb):
        k = int(pieces[i])
        f = int(first[i])
        if k > 1:
            useful[f:f + k - 1] = B - 1
            jumps[f:f + k - 1] = 1
        useful[f + k - 1] = int(n[i]) - (k - 1) * (B - 1)  # last piece = leftover
        jumps[f + k - 1] = int(extra[i])
    if total and (useful < 1).any():  # pragma: no cover - guarded by n_pieces
        raise AssertionError("empty piece")
    if total and (useful + jumps > B).any():  # pragma: no cover
        raise AssertionError("piece overflows block")
    return Partition(B, first, pieces, cb_bb, useful, B - useful, jumps)
