import numpy as np
import pytest

from icache.program import Program, load_workload, save_workload
from icache.workloads import (GENERATORS, Call, Code, If, Label, Loop, StructuredProgram, build,
                              make_workload)


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_generators_produce_legal_traces(name):
    w = make_workload(name, seed=1, target_instr=50_000)
    w.validate()
    assert w.instr_count() >= 50_000
    assert w.trace.dtype == np.uint32


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_deterministic(name):
    a = make_workload(name, seed=3, target_instr=20_000)
    b = make_workload(name, seed=3, target_instr=20_000)
    assert np.array_equal(a.trace, b.trace)


def test_loop_structure():
    sp = StructuredProgram("t", {"main": [Code(2), Loop([Code(3)], 4), Code(1)]})
    w = build(sp, target_instr=1, seed=0)
    # block 0: 2 instr fall -> loop head/latch (3+1 instr, cond) x4 -> after (1+1 ret)
    w = build(sp, target_instr=2 + 4 * 4 + 2, seed=0)
    assert w.trace.tolist() == [0, 1, 1, 1, 1, 2]
    b = w.program.blocks
    assert [x.n_instr for x in b] == [2, 4, 2]
    assert b[1].exit_kind == "cond" and b[1].succs == [1, 2] and b[1].fallthrough == 2
    assert b[2].exit_kind == "ret"


def test_call_return():
    sp = StructuredProgram("t", {"main": [Code(1), Call("f"), Code(1)], "f": [Code(2)]})
    w = build(sp, target_instr=1 + 1 + 1 + 1 + 2 + 1, seed=0)
    kinds = [w.program.blocks[i].exit_kind for i in w.trace]
    assert kinds == ["call", "ret", "ret"]
    w.validate()


def test_if_has_no_empty_blocks():
    sp = StructuredProgram("t", {"main": [If(0.5, [Code(1), Label()]), If(0.5, [Loop([Code(1)], 2)])]})
    prog, _ = sp.compile()
    assert all(b.n_instr >= 1 for b in prog.blocks)


def test_inline_params_and_roundtrip(tmp_path):
    w = make_workload("loop:body_instr=64,iters=3", seed=0, target_instr=1000)
    assert w.program.meta["body_instr"] == 64
    save_workload(w, tmp_path)
    w2 = load_workload(tmp_path, mmap=False)
    assert np.array_equal(w.trace, w2.trace)
    assert w2.program.to_json() == w.program.to_json()


def test_program_rejects_bad_ids():
    from icache.program import BasicBlock
    with pytest.raises(ValueError):
        Program("x", [BasicBlock(1, 0, 1, "ret")])
