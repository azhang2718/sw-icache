#!/usr/bin/env python3
"""Parse ``riscv64-linux-gnu-objdump -d`` output into a static instruction table.

For every instruction we record its address, byte size (RVC instructions are
2 bytes), mnemonic, and -- if it is a control-flow instruction (CFI) -- its
kind and static target.  From that we derive the static *leaders*:

* the entry point and every function symbol,
* every direct branch / jump / call target,
* every instruction after a CFI or after a TB-terminating instruction.

Exit-kind classification (plan 5.1):

=================================  ==========
``beq/bne/blt/...`` (incl. ``beqz``)  cond
``jal x0`` / ``j``                    jump
``jal ra``                            call
``auipc ra`` + ``jalr ra, off(ra)``   call (direct, target recovered)
``auipc tX`` + ``jr off(tX)``         jump (direct tail call)
``jalr x0, 0(ra)`` / ``ret``          ret
any other ``jalr`` / ``jr``           indirect
otherwise                             fall
=================================  ==========

Usage::

    python tools/trace/static_cfg.py prog.dis [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

CFI_KINDS = ("jump", "cond", "call", "ret", "indirect")

COND = {
    "beq", "bne", "blt", "bge", "bltu", "bgeu",
    "beqz", "bnez", "blez", "bgez", "bltz", "bgtz",
    "bgt", "ble", "bgtu", "bleu",
}
# Instructions that end a QEMU translation block without being a CFI.  The next
# instruction starts a new TB, so we also treat it as a leader.
TERMINATORS = {"ecall", "ebreak", "fence.i", "wfi", "mret", "sret", "uret"}
CSR_PREFIXES = ("csr", "frcsr", "fscsr", "frrm", "fsrm", "frflags", "fsflags",
                "rdcycle", "rdtime", "rdinstret")

_SYM = re.compile(r"^([0-9a-f]+) <([^>]+)>:\s*$")
_INS = re.compile(r"^\s*([0-9a-f]+):\t([0-9a-f]{4}(?: ?[0-9a-f]{2,4})*)\s*\t(\S+)\s*(.*?)\s*$")
_HEX = re.compile(r"\b([0-9a-f]+)\b(?:\s*<[^>]*>)?\s*$")
_MEM = re.compile(r"^(-?(?:0x)?[0-9a-f]+)?\((\w+)\)$")


@dataclass
class Instr:
    pc: int
    size: int
    mnem: str
    ops: str
    kind: str | None = None      # CFI kind, or None
    target: int | None = None    # static target for direct transfers
    terminator: bool = False     # ends a QEMU TB without being a CFI


def _strip_c(m: str) -> str:
    return m[2:] if m.startswith("c.") else m


def _target(ops: str) -> int | None:
    m = _HEX.search(ops)
    return int(m.group(1), 16) if m else None


def _regs(ops: str) -> list[str]:
    # drop "<sym+off>" annotation, split on commas
    ops = re.sub(r"<[^>]*>", "", ops).strip()
    return [o.strip() for o in ops.split(",") if o.strip()]


def _parse_jalr(ops: list[str]) -> tuple[str, str, int]:
    """Return (rd, rs, offset) for the forms objdump prints."""
    def imm(s: str) -> int:
        s = s.strip() or "0"
        return int(s, 0)
    if len(ops) == 1:                      # jalr rs  /  jalr off(rs)
        m = _MEM.match(ops[0])
        if m:
            return "ra", m.group(2), imm(m.group(1) or "0")
        return "ra", ops[0], 0
    if len(ops) == 2:                      # jalr rd,off(rs) / jalr rd,rs
        m = _MEM.match(ops[1])
        if m:
            return ops[0], m.group(2), imm(m.group(1) or "0")
        return ops[0], ops[1], 0
    return ops[0], ops[1], imm(ops[2])     # jalr rd,rs,off


def _parse_jr(ops: list[str]) -> tuple[str, int]:
    m = _MEM.match(ops[0]) if ops else None
    if m:
        return m.group(2), int(m.group(1) or "0", 0)
    if len(ops) == 2:
        return ops[0], int(ops[1], 0)
    return ops[0], 0


def classify(ins: Instr, prev: Instr | None) -> None:
    m = _strip_c(ins.mnem)
    ops = _regs(ins.ops)
    if m in COND:
        ins.kind, ins.target = "cond", _target(ins.ops)
    elif m == "j":
        ins.kind, ins.target = "jump", _target(ins.ops)
    elif m == "jal":
        rd = ops[0] if len(ops) == 2 else "ra"
        ins.kind = "jump" if rd in ("zero", "x0") else "call"
        ins.target = _target(ins.ops)
    elif m == "ret":
        ins.kind = "ret"
    elif m == "jr":
        rs, off = _parse_jr(ops)
        if rs in ("ra", "x1") and off == 0:
            ins.kind = "ret"
        elif prev is not None and _strip_c(prev.mnem) == "auipc" and _regs(prev.ops)[0] == rs:
            ins.kind = "jump"
            ins.target = prev.pc + (_sext20(int(_regs(prev.ops)[1], 0)) << 12) + off
        else:
            ins.kind = "indirect"
    elif m == "jalr":
        rd, rs, off = _parse_jalr(ops)
        if rd in ("zero", "x0"):
            ins.kind = "ret" if rs in ("ra", "x1") and off == 0 else "indirect"
        elif prev is not None and _strip_c(prev.mnem) == "auipc" and _regs(prev.ops)[0] == rs:
            # auipc rs,hi ; jalr rd,lo(rs): a direct (far) call/jump
            ins.kind = "call" if rd in ("ra", "x1") else "jump"
            ins.target = prev.pc + (_sext20(int(_regs(prev.ops)[1], 0)) << 12) + off
        else:
            ins.kind = "indirect"
    elif m in TERMINATORS or m.startswith(CSR_PREFIXES):
        ins.terminator = True
    if ins.target is not None:
        ins.target &= (1 << 64) - 1


def _sext20(v: int) -> int:
    v &= 0xFFFFF
    return v - (1 << 20) if v & 0x80000 else v


@dataclass
class StaticCFG:
    instrs: dict[int, Instr]           # pc -> Instr
    symbols: dict[str, int]            # name -> address
    leaders: set[int]

    def next_pc(self, pc: int) -> int:
        return pc + self.instrs[pc].size

    def to_json(self) -> dict:
        return {
            "symbols": self.symbols,
            "leaders": sorted(self.leaders),
            "instrs": [[i.pc, i.size, i.mnem, i.kind, i.target, i.terminator]
                       for i in self.instrs.values()],
        }


def parse_objdump(text: str) -> StaticCFG:
    instrs: dict[int, Instr] = {}
    symbols: dict[str, int] = {}
    prev: Instr | None = None
    for line in text.splitlines():
        if not line.strip():
            continue
        s = _SYM.match(line)
        if s:
            symbols.setdefault(s.group(2), int(s.group(1), 16))
            prev = None
            continue
        m = _INS.match(line)
        if not m:
            continue  # headers, "...", section names
        pc = int(m.group(1), 16)
        size = len(m.group(2).replace(" ", "")) // 2
        ins = Instr(pc, size, m.group(3), m.group(4))
        if size not in (2, 4):
            # data in .text (e.g. ".word") -- skip, never executed
            prev = None
            continue
        classify(ins, prev)
        instrs[pc] = ins
        prev = ins
    leaders: set[int] = set(a for a in symbols.values() if a in instrs)
    for ins in instrs.values():
        if ins.kind is not None or ins.terminator:
            nxt = ins.pc + ins.size
            if nxt in instrs:
                leaders.add(nxt)
        if ins.target is not None and ins.target in instrs:
            leaders.add(ins.target)
    return StaticCFG(instrs, symbols, leaders)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dis", type=Path, help="objdump -d output")
    ap.add_argument("--json", type=Path, help="write the instruction table + leaders here")
    a = ap.parse_args(argv)
    cfg = parse_objdump(a.dis.read_text())
    kinds: dict[str, int] = {}
    for i in cfg.instrs.values():
        kinds[i.kind or ("term" if i.terminator else "-")] = kinds.get(i.kind or ("term" if i.terminator else "-"), 0) + 1
    print(f"{len(cfg.instrs)} instructions, {len(cfg.leaders)} leaders, {len(cfg.symbols)} symbols")
    print("by kind:", kinds)
    if a.json:
        a.json.write_text(json.dumps(cfg.to_json()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
