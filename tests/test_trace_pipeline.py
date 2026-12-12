"""Acceptance test for the real-trace pipeline (plan 5.1 / 7).

``tests/fixtures/tiny.dis`` is a hand-written RISC-V program (a loop that calls
a function three times, with one compressed instruction); ``tiny.raw`` is the
QEMU ``-d nochain,exec`` log it would produce.
"""
from pathlib import Path

import numpy as np
import pytest

from tools.trace.normalize import Normalizer, TraceFormatError, iter_tb_pcs, normalize
from tools.trace.static_cfg import Instr, classify, parse_objdump
from icache.program import Program, load_workload

FIX = Path(__file__).parent / "fixtures"


def test_static_cfg_classification():
    cfg = parse_objdump((FIX / "tiny.dis").read_text())
    ins = cfg.instrs
    assert ins[0x10004].kind == "call" and ins[0x10004].target == 0x10010
    assert ins[0x10022].kind == "cond" and ins[0x10022].target == 0x1001C
    assert ins[0x1002E].kind == "ret"
    assert ins[0x1000C].terminator and ins[0x1000C].kind is None
    assert ins[0x10020].size == 2  # compressed
    assert cfg.symbols["main"] == 0x10010
    # entry, call targets, after-CFI, branch target
    assert {0x10000, 0x10010, 0x10032, 0x10008, 0x10020, 0x1001C, 0x10026} <= cfg.leaders


@pytest.mark.parametrize("mnem,ops,kind", [
    ("j", "10078 <foo+0x8>", "jump"),
    ("jal", "zero,10078 <foo>", "jump"),
    ("jal", "ra,10078 <foo>", "call"),
    ("jalr", "a5", "indirect"),           # jalr ra,0(a5): indirect call
    ("jalr", "zero,0(ra)", "ret"),
    ("jalr", "zero,8(a5)", "indirect"),
    ("jr", "ra", "ret"),
    ("jr", "a5", "indirect"),
    ("c.jr", "a5", "indirect"),
    ("ret", "", "ret"),
    ("beqz", "a0,10080 <x>", "cond"),
    ("bgeu", "a0,a1,10080 <x>", "cond"),
    ("addi", "a0,a0,1", None),
])
def test_classify(mnem, ops, kind):
    i = Instr(0x10000, 4, mnem, ops)
    classify(i, None)
    assert i.kind == kind


def test_auipc_jalr_is_direct_call():
    prev = Instr(0x10000, 4, "auipc", "ra,0x1")
    i = Instr(0x10004, 4, "jalr", "ra,-4(ra)")
    classify(prev, None)
    classify(i, prev)
    assert i.kind == "call" and i.target == 0x10000 + 0x1000 - 4


def test_tiny_program_trace(tmp_path):
    meta = normalize(FIX / "tiny.raw", FIX / "tiny.dis", tmp_path, "main", 10_000_000)
    w = load_workload(tmp_path, mmap=False)
    pcs = [w.program.blocks[int(b)].start_pc for b in w.trace]
    assert pcs == [0x10010, 0x1001C, 0x10032, 0x10020, 0x1001C, 0x10032, 0x10020,
                   0x1001C, 0x10032, 0x10020, 0x10026, 0x10008]
    startup = np.load(tmp_path / "startup_trace.npy")
    assert [w.program.blocks[int(b)].start_pc for b in startup] == [0x10000]
    # 3 + 3*(1+2+2) + 3 + 2
    assert meta["main_instr"] == 23 == w.instr_count()
    assert meta["startup_instr"] == 2
    w.validate()
    kinds = {b.start_pc: b.exit_kind for b in w.program.blocks}
    assert kinds[0x10010] == "fall"      # TB ran through the leader at 0x1001c
    assert kinds[0x1001C] == "call"
    assert kinds[0x10020] == "cond"
    assert kinds[0x10026] == "ret"
    blk = {b.start_pc: b for b in w.program.blocks}
    assert blk[0x10020].n_instr == 2 and blk[0x10020].byte_len == 6


def test_cap(tmp_path):
    meta = normalize(FIX / "tiny.raw", FIX / "tiny.dis", tmp_path, "main", max_instr=10)
    assert meta["capped"]
    w = load_workload(tmp_path, mmap=False)
    assert w.instr_count() >= 10
    assert w.instr_count() - w.program.blocks[int(w.trace[-1])].n_instr < 10


def test_unrecognized_line_fails_loudly(tmp_path):
    bad = tmp_path / "bad.raw"
    bad.write_text((FIX / "tiny.raw").read_text() + "IN: something else\n")
    with pytest.raises(TraceFormatError):
        list(iter_tb_pcs(bad))


def test_old_qemu_format(tmp_path):
    raw = tmp_path / "old.raw"
    lines = []
    for pc in iter_tb_pcs(FIX / "tiny.raw"):
        lines.append(f"Trace 0: 0x55d0 [0000000000000000/{pc:016x}/0x0] ")
    raw.write_text("\n".join(lines) + "\n")
    assert list(iter_tb_pcs(raw)) == list(iter_tb_pcs(FIX / "tiny.raw"))


def test_illegal_successor_fails(tmp_path):
    raw = tmp_path / "x.raw"
    pcs = list(iter_tb_pcs(FIX / "tiny.raw"))
    pcs[3] = 0x10026  # after add1's ret anything is legal; so break a direct jump instead
    pcs[2] = 0x10026  # 0x1001c (jal add1) -> 0x10026 is illegal
    raw.write_text("".join(f"Trace 0: 0x1 [00000000/{p:016x}/00000000/0] \n" for p in pcs))
    with pytest.raises(TraceFormatError):
        normalize(raw, FIX / "tiny.dis", tmp_path / "o", "main", 100)
