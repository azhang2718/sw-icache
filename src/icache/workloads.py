"""Synthetic workloads.

Each workload is a small *structured* program (straight-line code, loops,
if/else, direct calls, indirect calls) that is compiled into a basic-block
table and then executed to produce a basic-block trace.  Because the trace is
produced by walking the compiled CFG, every transfer in it is a legal edge,
exactly like a real trace.

Synthetic workloads are used for unit tests and controlled explanations
(e.g. the loop thrashing cliff), not as the main evidence (plan 5.2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Union

import numpy as np

from .program import BasicBlock, Program, Workload, load_workload


# --------------------------------------------------------------------------------------
# Structured-program IR
# --------------------------------------------------------------------------------------
@dataclass
class Code:
    n: int  # straight-line instructions (no CFI)


@dataclass
class Label:
    """Force a basic-block boundary (the next instruction is a branch target)."""


@dataclass
class Loop:
    body: list
    iters: Union[int, tuple[int, int]]  # fixed count, or (lo, hi) drawn per loop entry


@dataclass
class If:
    p_then: float
    then: list
    orelse: list = field(default_factory=list)


@dataclass
class Call:
    func: str


@dataclass
class ICall:
    """Indirect call through a register: target drawn uniformly from ``funcs``."""
    funcs: list[str]


Stmt = Union[Code, Label, Loop, If, Call, ICall]


@dataclass
class _B:  # block under construction
    id: int
    func: str
    n: int = 0
    kind: str | None = None
    taken: int | str | None = None   # block id, or function name for calls
    ft: int | None = None            # fall-through / not-taken / return point
    decider: tuple | None = None
    icands: list[str] | None = None


class _Compiler:
    def __init__(self) -> None:
        self.blocks: list[_B] = []
        self.entry: dict[str, int] = {}

    def new(self, func: str) -> int:
        b = _B(len(self.blocks), func)
        self.blocks.append(b)
        return b.id

    def function(self, name: str, body: list) -> None:
        cur = self.new(name)
        self.entry[name] = cur
        cur = self.stmts(body, cur, name)
        b = self.blocks[cur]
        b.n += 1           # the return instruction
        b.kind = "ret"

    def stmts(self, stmts: list, cur: int, fn: str) -> int:
        for s in stmts:
            cur = self.stmt(s, cur, fn)
        return cur

    def _fresh(self, cur: int, fn: str) -> int:
        """Return an empty block that starts a new basic block (a leader)."""
        if self.blocks[cur].n == 0:
            return cur
        nxt = self.new(fn)
        b = self.blocks[cur]
        b.kind, b.ft = "fall", nxt
        return nxt

    def stmt(self, s: Stmt, cur: int, fn: str) -> int:
        B = self.blocks
        if isinstance(s, Code):
            if s.n < 0:
                raise ValueError("Code(n) needs n >= 0")
            B[cur].n += s.n
            return cur
        if isinstance(s, Label):
            return self._fresh(cur, fn)
        if isinstance(s, Loop):
            head = self._fresh(cur, fn)
            latch = self.stmts(s.body, head, fn)
            B[latch].n += 1  # backward conditional branch
            B[latch].kind = "cond"
            B[latch].taken = head
            it = s.iters if isinstance(s.iters, tuple) else (s.iters, s.iters)
            if it[0] < 1:
                raise ValueError("loop iterations must be >= 1")
            B[latch].decider = ("loop", it[0], it[1])
            after = self.new(fn)
            B[latch].ft = after
            return after
        if isinstance(s, If):
            c = B[cur]
            c.n += 1
            c.kind = "cond"
            c.decider = ("prob", s.p_then)
            then_b = self.new(fn)
            c.ft = then_b  # not taken -> "then"
            t_end = self.stmts(s.then, then_b, fn)
            if s.orelse:
                B[t_end].n += 1       # jump over the else part
                B[t_end].kind = "jump"
                else_b = self.new(fn)
                c.taken = else_b
                e_end = self.stmts(s.orelse, else_b, fn)
                if B[e_end].n == 0:          # empty open block: it *is* the join point
                    join = e_end
                else:
                    join = self.new(fn)
                    B[e_end].kind, B[e_end].ft = "fall", join
                B[t_end].taken = join
            else:
                if B[t_end].n == 0:
                    join = t_end
                else:
                    join = self.new(fn)
                    B[t_end].kind, B[t_end].ft = "fall", join
                c.taken = join
            return join
        if isinstance(s, Call):
            c = B[cur]
            c.n += 1
            c.kind, c.taken = "call", s.func
            ret = self.new(fn)
            c.ft = ret
            return ret
        if isinstance(s, ICall):
            c = B[cur]
            c.n += 1
            c.kind, c.icands = "indirect", list(s.funcs)
            ret = self.new(fn)
            c.ft = ret
            return ret
        raise TypeError(f"unknown statement {s!r}")


@dataclass
class StructuredProgram:
    name: str
    funcs: dict[str, list]  # function name -> body; "main" is the entry
    meta: dict = field(default_factory=dict)

    def compile(self) -> tuple[Program, "_Exec"]:
        if "main" not in self.funcs:
            raise ValueError("program needs a 'main' function")
        c = _Compiler()
        for name, body in self.funcs.items():
            c.function(name, body)
        # Resolve call targets, assign a contiguous layout (in creation order).
        pc = 0x1000
        blocks: list[BasicBlock] = []
        for b in c.blocks:
            if b.n < 1:
                raise AssertionError(f"empty block {b.id} in {b.func}")
            if b.kind == "call":
                if b.taken not in c.entry:
                    raise ValueError(f"call to unknown function {b.taken!r}")
                b.taken = c.entry[b.taken]
            if b.kind == "fall":
                succs = [b.ft]
            elif b.kind == "jump":
                succs = [b.taken]
            elif b.kind == "cond":
                succs = [b.taken, b.ft]
            elif b.kind == "call":
                succs = [b.taken]
            else:
                succs = []
            blocks.append(BasicBlock(id=b.id, start_pc=pc, n_instr=b.n, exit_kind=b.kind,
                                     succs=succs, fallthrough=b.ft if b.kind == "cond" else None))
            pc += 4 * b.n
        meta = dict(self.meta, source="synthetic", static_instr=int(sum(b.n for b in c.blocks)))
        return Program(self.name, blocks, meta), _Exec(c)


class _Exec:
    """Walks a compiled CFG, emitting basic-block ids."""

    def __init__(self, c: _Compiler) -> None:
        self.c = c

    def run(self, target_instr: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        B = self.c.blocks
        main = self.c.entry["main"]
        entry = self.c.entry
        out: list[int] = []
        stack: list[int] = []
        remaining: dict[int, int] = {}   # loop latch -> iterations left
        cur = main
        executed = 0
        # Pre-draw random numbers in chunks for speed.
        pool = rng.random(1 << 16)
        pi = 0
        while executed < target_instr:
            out.append(cur)
            b = B[cur]
            executed += b.n
            k = b.kind
            if k == "fall":
                cur = b.ft
            elif k == "jump":
                cur = b.taken
            elif k == "cond":
                d = b.decider
                if d[0] == "loop":
                    left = remaining.get(cur)
                    if left is None:
                        lo, hi = d[1], d[2]
                        left = lo if lo == hi else int(rng.integers(lo, hi + 1))
                    left -= 1
                    if left > 0:
                        remaining[cur] = left
                        cur = b.taken
                    else:
                        remaining.pop(cur, None)
                        cur = b.ft
                else:
                    if pi == len(pool):
                        pool, pi = rng.random(1 << 16), 0
                    r = pool[pi]
                    pi += 1
                    cur = b.ft if r < d[1] else b.taken
            elif k == "call":
                stack.append(b.ft)
                cur = b.taken
            elif k == "indirect":
                stack.append(b.ft)
                cands = b.icands
                cur = entry[cands[int(rng.integers(len(cands)))]]
            elif k == "ret":
                if stack:
                    cur = stack.pop()
                else:
                    cur = main     # program restarts (driver loop)
                    remaining.clear()
            else:  # pragma: no cover
                raise AssertionError(k)
        return np.asarray(out, dtype=np.uint32)


def build(sp: StructuredProgram, target_instr: int, seed: int) -> Workload:
    prog, ex = sp.compile()
    tr = ex.run(target_instr, seed)
    prog.meta["target_instr"] = target_instr
    prog.meta["seed"] = seed
    return Workload(prog, tr)


# --------------------------------------------------------------------------------------
# Generators
# --------------------------------------------------------------------------------------
def _bb_len(rng: np.random.Generator, mean: float = 5.0, lo: int = 1, hi: int = 40) -> int:
    """Basic-block length (instructions before the CFI): shifted geometric."""
    return int(min(hi, lo + rng.geometric(1.0 / max(mean - lo + 1, 1.0)) - 1))


def _straight(rng, n_instr: int, mean: float = 5.0) -> list:
    """About n_instr instructions split into fall-through blocks."""
    out: list = []
    left = n_instr
    while left > 0:
        k = min(left, _bb_len(rng, mean) + 1)
        out += [Code(k), Label()]
        left -= k
    return out[:-1] if out else [Code(1)]


def sequential(seed: int = 0, code_instr: int = 8192, mean_bb: float = 6.0) -> StructuredProgram:
    """Straight-line code run top to bottom, over and over."""
    rng = np.random.default_rng(seed)
    return StructuredProgram("sequential", {"main": _straight(rng, code_instr, mean_bb)},
                             {"code_instr": code_instr})


def loop(seed: int = 0, body_instr: int = 512, iters: int = 200, mean_bb: float = 6.0) -> StructuredProgram:
    """A single loop whose body has ``body_instr`` instructions (swept across capacity)."""
    rng = np.random.default_rng(seed)
    body = _straight(rng, body_instr, mean_bb)
    return StructuredProgram(f"loop_{body_instr}", {"main": [Code(4), Loop(body, iters), Code(2)]},
                             {"body_instr": body_instr})


def branchy(seed: int = 0, n_diamonds: int = 100, p: float = 0.5, iters: int = 1000,
            mean_bb: float = 4.0) -> StructuredProgram:
    """A loop over many if/else diamonds taken at random (~3 blocks per diamond)."""
    rng = np.random.default_rng(seed)
    body: list = []
    for _ in range(n_diamonds):
        body += [Code(_bb_len(rng, mean_bb)),
                 If(p, [Code(_bb_len(rng, mean_bb))], [Code(_bb_len(rng, mean_bb))])]
    return StructuredProgram("branchy", {"main": [Loop(body, iters)]}, {"n_diamonds": n_diamonds})


def call_ret(seed: int = 0, n_funcs: int = 20, max_depth: int = 6, iters: int = 1000,
             mean_bb: float = 5.0) -> StructuredProgram:
    """Many small functions (3-8 blocks) calling each other up to ``max_depth`` deep."""
    rng = np.random.default_rng(seed)
    funcs: dict[str, list] = {}
    # Level l functions only call level l+1 functions: depth is bounded, no recursion.
    levels = [[f"f{i}" for i in range(n_funcs) if i % max_depth == l] for l in range(max_depth)]
    for l, names in enumerate(levels):
        for name in names:
            body: list = []
            for _ in range(int(rng.integers(3, 9))):
                body.append(Code(_bb_len(rng, mean_bb)))
                nxt = levels[l + 1] if l + 1 < max_depth else []
                if nxt and rng.random() < 0.35:
                    body.append(Call(str(rng.choice(nxt))))
                else:
                    body.append(Label())
            funcs[name] = body
    top = levels[0]
    main_body = [If(0.5, [Call(str(rng.choice(top)))], [Call(str(rng.choice(top)))])
                 for _ in range(6)]
    funcs = {"main": [Loop(main_body, iters)], **funcs}
    return StructuredProgram("call_ret", funcs, {"n_funcs": n_funcs, "max_depth": max_depth})


def phased(seed: int = 0, n_phases: int = 4, region_instr: int = 1024, iters: int = 400,
           mean_bb: float = 6.0) -> StructuredProgram:
    """Disjoint hot regions executed one after another (working set changes over time)."""
    rng = np.random.default_rng(seed)
    main = [Loop(_straight(rng, region_instr, mean_bb), iters) for _ in range(n_phases)]
    return StructuredProgram("phased", {"main": main}, {"n_phases": n_phases, "region_instr": region_instr})


def mixed(seed: int = 0, n_funcs: int = 40, code_instr: int = 8192, mean_bb: float = 5.0,
          p_icall: float = 0.05, n_levels: int = 4) -> StructuredProgram:
    """An 'application-like' program: a driver calling "kernel" functions that
    contain nested loops and branches and call helper functions (bounded call
    depth, no recursion), with occasional indirect calls.  Static code is about
    ``code_instr`` instructions."""
    rng = np.random.default_rng(seed)
    per_func = max(16, code_instr // n_funcs)
    names = [f"fn{i}" for i in range(n_funcs)]
    levels = [names[l::n_levels] for l in range(n_levels)]
    level_of = {n: l for l, ns in enumerate(levels) for n in ns}

    def gen(budget: int, loop_depth: int, lvl: int) -> list:
        callees = levels[lvl + 1] if lvl + 1 < n_levels else []
        max_loop_depth = 2 if lvl == 0 else 1
        iters = [(4, 16), (8, 32), (16, 48)] if lvl == 0 else [(2, 4), (3, 6)]
        out: list = []
        while budget > 0:
            r = rng.random()
            if r < 0.20 and loop_depth < max_loop_depth and budget > 24:
                sub = int(budget * rng.uniform(0.3, 0.6))
                it = iters[int(rng.integers(len(iters)))]
                out.append(Loop(gen(sub, loop_depth + 1, lvl), it))
                budget -= sub
            elif r < 0.42 and budget > 8:
                a = int(budget * rng.uniform(0.1, 0.3))
                b = int(budget * rng.uniform(0.0, 0.25))
                out.append(If(float(rng.uniform(0.3, 0.8)), gen(a, loop_depth, lvl),
                              gen(b, loop_depth, lvl) if b > 2 else []))
                budget -= a + b
            elif r < 0.52 and callees:
                if rng.random() < p_icall and len(callees) > 1:
                    pick = rng.choice(callees, size=min(3, len(callees)), replace=False)
                    out.append(ICall([str(x) for x in pick]))
                else:
                    out.append(Call(str(rng.choice(callees))))
                budget -= 2
            else:
                k = _bb_len(rng, mean_bb)
                out += [Code(k), Label()]
                budget -= k
        return out or [Code(1)]

    funcs: dict[str, list] = {}
    for n in names:
        funcs[n] = gen(int(per_func * rng.uniform(0.5, 1.5)), 0, level_of[n])
    kernels = levels[0]
    main = [Loop([Call(k)], (2, 4)) for k in kernels]
    return StructuredProgram("mixed", {"main": main, **funcs},
                             {"n_funcs": n_funcs, "code_instr": code_instr})


GENERATORS: dict[str, Callable[..., StructuredProgram]] = {
    "sequential": sequential,
    "loop": loop,
    "branchy": branchy,
    "call_ret": call_ret,
    "phased": phased,
    "mixed": mixed,
}


def make_workload(spec: str, seed: int = 0, target_instr: int = 1_000_000,
                  trace_root: str | Path = "traces", **params) -> Workload:
    """Create a workload from a spec.

    * ``"loop"``, ``"mixed"``... -- synthetic generator (``params`` forwarded).
    * ``"loop:body_instr=1024"`` -- generator parameters inline.
    * ``"embench/crc32"`` or any path -- a captured real trace directory
      (holding program.json + bb_trace.npy).
    """
    name, _, argstr = spec.partition(":")
    if name in GENERATORS:
        for kv in filter(None, argstr.split(",")):
            k, v = kv.split("=")
            params[k] = type_cast(v)
        sp = GENERATORS[name](seed=seed, **params)
        w = build(sp, target_instr, seed)
        if argstr:
            w.program.name = spec
        return w
    p = Path(spec)
    if not p.exists():
        p = Path(trace_root) / spec
    if not (p / "bb_trace.npy").exists():
        raise FileNotFoundError(f"unknown workload {spec!r}: not a generator and no trace at {p}")
    return load_workload(p)


def type_cast(v: str):
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v
