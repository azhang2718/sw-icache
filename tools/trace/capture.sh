#!/usr/bin/env bash
# Capture one benchmark's trace and normalize it.
#   tools/trace/capture.sh <prog.elf> <out_dir> [max_instr]
# Produces <out_dir>/{program.json,bb_trace.npy,startup_trace.npy,qemu_version.txt}
set -euo pipefail
elf=$1; out=$2; max=${3:-10000000}
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
qemu-riscv64 --version | head -1 > "$out/qemu_version.txt"
riscv64-linux-gnu-objdump -d "$elf" > "$tmp/prog.dis"
# -d exec : log each executed TB's guest start PC
# nochain : disable QEMU's own TB chaining so *every* TB execution is logged
# (no -one-insn-per-tb / -singlestep: slow, huge logs, and unnecessary)
qemu-riscv64 -d nochain,exec -D "$tmp/prog.raw" "$elf" > "$tmp/stdout.txt"
python3 "$(dirname "$0")/normalize.py" "$tmp/prog.raw" "$tmp/prog.dis" \
    --out "$out" --start-sym main --max-instr "$max" | tee "$out/normalize.json"
