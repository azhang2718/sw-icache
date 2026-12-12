"""Tiny hand-built programs for hand-computed tests."""
import numpy as np

from icache.program import BasicBlock, Program, Workload


def chain_program(lengths, kinds=None):
    """Blocks 0..n-1; block i jumps to i+1 (last jumps to 0) unless kinds given."""
    n = len(lengths)
    kinds = kinds or ["jump"] * n
    blocks = []
    pc = 0x1000
    for i, (L, k) in enumerate(zip(lengths, kinds)):
        nxt = (i + 1) % n
        succs = [] if k in ("ret", "indirect") else ([nxt, nxt] if k == "cond" else [nxt])
        blocks.append(BasicBlock(i, pc, L, k, succs, nxt if k == "cond" else None))
        pc += 4 * L
    return Program("hand", blocks)


def wl(program, trace):
    return Workload(program, np.asarray(trace, dtype=np.uint32))
