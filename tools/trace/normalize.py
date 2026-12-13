#!/usr/bin/env python3
"""Turn a QEMU ``-d nochain,exec`` log + objdump disassembly into a basic-block trace.

Outputs (in ``--out``):

* ``program.json``       -- static basic-block table (icache.program format)
* ``bb_trace.npy``       -- block ids from the first entry to ``main`` (capped)
* ``startup_trace.npy``  -- block ids before ``main`` (C library start-up)

TB expansion: each logged TB is a straight-line run from its start PC up to and
including the first CFI.  We walk the static disassembly from the start PC to
recover every executed instruction (no single-stepping needed).  A walk also
stops at a TB-terminating instruction (``ecall``, CSR access, ...), at a guest
page boundary, or after 512 instructions -- QEMU never translates across any of
these.  The next logged TB must start at a legal successor; if it doesn't, but
starts inside the run we just walked, the TB ended early for a reason we did not
model and we truncate there.  Anything else is an error (fail loudly).

The log is streamed twice (pass 1 collects TB start PCs, which become leaders
because they are dynamic branch targets, e.g. of jump tables; pass 2 emits
blocks), and is never held in memory.

Usage::

    python tools/trace/normalize.py crc32.raw crc32.dis --out traces/embench/crc32 \
        --start-sym main --max-instr 10_000_000
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from static_cfg import StaticCFG, parse_objdump  # noqa: E402
from icache.program import BasicBlock, Program  # noqa: E402

PAGE = 4096
MAX_TB_INSNS = 512

# QEMU >= 5:  "Trace 0: 0x7f.. [00000000/0000000000010078/00000000/ff000000] main"
# QEMU <  5:  "Trace 0: 0x7f.. [0000000000000000/0000000000010078/0x0] main"
# In both, the guest PC is the second '/'-separated field.
_TRACE = re.compile(r"^Trace \d+: 0x[0-9a-f]+ \[[0-9a-fx]+/([0-9a-f]+)/")
_IGNORED = (
    re.compile(r"^Stopped execution of TB chain before"),
    re.compile(r"^Linking TBs "),     # only without nochain; harmless
)


class TraceFormatError(RuntimeError):
    pass


def iter_tb_pcs(path: Path) -> Iterator[int]:
    with open(path, "r", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            m = _TRACE.match(line)
            if m:
                yield int(m.group(1), 16)
                continue
            if any(r.match(line) for r in _IGNORED):
                continue
            raise TraceFormatError(f"{path}:{lineno}: unrecognized QEMU log line: {line[:120]!r}")


class Normalizer:
    def __init__(self, cfg: StaticCFG) -> None:
        self.cfg = cfg
        self.leaders = set(cfg.leaders)
        self.block_of: dict[int, int] = {}
        self.blocks: list[BasicBlock] = []
        self._tb_cache: dict[int, list[int]] = {}

    # ---- TB expansion -----------------------------------------------------------------
    def expand_tb(self, start: int) -> list[int]:
        """PCs executed by a TB starting at ``start`` (up to its first CFI)."""
        hit = self._tb_cache.get(start)
        if hit is not None:
            return hit
        ins = self.cfg.instrs
        if start not in ins:
            raise TraceFormatError(f"TB start {start:#x} is not an instruction in the disassembly")
        pcs = []
        pc = start
        while True:
            i = ins.get(pc)
            if i is None:
                raise TraceFormatError(f"TB from {start:#x} ran off the disassembly at {pc:#x}")
            pcs.append(pc)
            if i.kind is not None or i.terminator or len(pcs) >= MAX_TB_INSNS:
                break
            nxt = pc + i.size
            if nxt % PAGE == 0:
                break
            pc = nxt
        self._tb_cache[start] = pcs
        return pcs

    def legal_successor(self, last_pc: int, nxt: int) -> bool:
        i = self.cfg.instrs[last_pc]
        fall = last_pc + i.size
        if i.kind is None:
            return nxt == fall
        if i.kind in ("ret", "indirect"):
            return True
        if i.kind == "cond":
            return nxt in (i.target, fall)
        return nxt == i.target  # jump, call

    # ---- static block table -----------------------------------------------------------
    def build_blocks(self) -> None:
        ins = self.cfg.instrs
        for leader in sorted(self.leaders):
            if leader not in ins:
                continue
            pc, n, nbytes = leader, 0, 0
            while True:
                i = ins[pc]
                n += 1
                nbytes += i.size
                nxt = pc + i.size
                if i.kind is not None or i.terminator or nxt not in ins or nxt in self.leaders:
                    break
                pc = nxt
            last = ins[pc]
            bid = len(self.blocks)
            self.block_of[leader] = bid
            self.blocks.append(BasicBlock(bid, leader, n, last.kind or "fall", [], None, nbytes))
            self.blocks[-1]._last = pc  # type: ignore[attr-defined]
        for b in self.blocks:
            last = ins[b._last]  # type: ignore[attr-defined]
            fall = b._last + last.size  # type: ignore[attr-defined]
            k = b.exit_kind
            tgt = self.block_of.get(last.target) if last.target is not None else None
            fb = self.block_of.get(fall)
            if k == "fall":
                b.succs = [fb] if fb is not None else []
            elif k in ("jump", "call"):
                b.succs = [tgt] if tgt is not None else []
            elif k == "cond":
                b.succs = [x for x in (tgt, fb) if x is not None]
                b.fallthrough = fb
            del b._last  # type: ignore[attr-defined]

    # ---- main driver ------------------------------------------------------------------
    def run(self, log: Path, start_pc: int | None, max_instr: int) -> dict:
        # pass 1: every TB start is a (dynamic) leader.  Stop once we are safely
        # past the instruction cap (TB expansion needs no leaders), so a long run's
        # log is never read in full.
        n_tbs = 0
        seen_main = start_pc is None
        counted = 0
        for pc in iter_tb_pcs(log):
            self.leaders.add(pc)
            n_tbs += 1
            if not seen_main and pc == start_pc:
                seen_main = True
            if seen_main:
                counted += len(self.expand_tb(pc))
                if counted > max_instr + 4 * MAX_TB_INSNS:
                    break
        if start_pc is not None:
            self.leaders.add(start_pc)
        self.build_blocks()
        n_instr = np.array([b.n_instr for b in self.blocks], dtype=np.int64)

        startup: list[int] = []
        main: list[int] = []
        in_main = start_pc is None
        main_instr = 0
        startup_instr = 0
        truncated_tbs = 0
        capped = False
        prev_pcs: list[int] | None = None

        def emit(pcs: list[int]) -> bool:
            nonlocal in_main, main_instr, startup_instr
            for pc in pcs:
                bid = self.block_of.get(pc)
                if bid is None:
                    continue  # mid-block instruction
                if not in_main and pc == start_pc:
                    in_main = True
                if in_main:
                    if main_instr >= max_instr:
                        return False
                    main.append(bid)
                    main_instr += int(n_instr[bid])
                else:
                    startup.append(bid)
                    startup_instr += int(n_instr[bid])
            return True

        for pc in iter_tb_pcs(log):
            if prev_pcs is not None:
                pcs = prev_pcs
                if not self.legal_successor(pcs[-1], pc):
                    if pc in pcs[1:]:
                        pcs = pcs[: pcs.index(pc)]
                        truncated_tbs += 1
                    else:
                        raise TraceFormatError(
                            f"TB at {pc:#x} is not a legal successor of {pcs[-1]:#x} "
                            f"({self.cfg.instrs[pcs[-1]].mnem} {self.cfg.instrs[pcs[-1]].ops})")
                if not emit(pcs):
                    capped = True
                    prev_pcs = None
                    break
            prev_pcs = self.expand_tb(pc)
        if prev_pcs is not None and not emit(prev_pcs):
            capped = True
        if start_pc is not None and not in_main:
            raise TraceFormatError(f"start PC {start_pc:#x} was never executed")

        self.main_trace = np.asarray(main, dtype=np.uint32)
        self.startup_trace = np.asarray(startup, dtype=np.uint32)
        return {
            "n_tbs_logged": n_tbs,
            "truncated_tbs": truncated_tbs,
            "main_instr": main_instr,
            "startup_instr": startup_instr,
            "capped": capped,
            "max_instr": max_instr,
        }


def normalize(raw: Path, dis: Path, out: Path, start_sym: str | None = "main",
              max_instr: int = 10_000_000, name: str | None = None) -> dict:
    cfg = parse_objdump(Path(dis).read_text())
    start_pc = None
    if start_sym:
        if start_sym not in cfg.symbols:
            raise SystemExit(f"symbol {start_sym!r} not found in {dis}")
        start_pc = cfg.symbols[start_sym]
    nz = Normalizer(cfg)
    stats = nz.run(Path(raw), start_pc, max_instr)
    touched = np.unique(np.concatenate([nz.main_trace, nz.startup_trace])) if len(nz.blocks) else []
    text_bytes = sum(i.size for i in cfg.instrs.values())
    meta = dict(stats, source="qemu", start_sym=start_sym,
                start_pc=start_pc, static_text_bytes=text_bytes,
                static_instr=len(cfg.instrs),
                main_distinct_blocks=int(len(np.unique(nz.main_trace))),
                distinct_blocks_total=int(len(touched)))
    prog = Program(name or Path(out).name, nz.blocks, meta)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prog.save(out / "program.json")
    np.save(out / "bb_trace.npy", nz.main_trace)
    np.save(out / "startup_trace.npy", nz.startup_trace)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path, help="QEMU -d nochain,exec log")
    ap.add_argument("dis", type=Path, help="objdump -d output for the same binary")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start-sym", default="main", help="warm-up cut symbol ('' = keep everything)")
    ap.add_argument("--max-instr", type=lambda s: int(s.replace("_", "")), default=10_000_000)
    ap.add_argument("--name")
    a = ap.parse_args(argv)
    meta = normalize(a.raw, a.dis, a.out, a.start_sym or None, a.max_instr, a.name)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
