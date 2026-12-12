#!/usr/bin/env bash
# Cross-compile one benchmark as a static RISC-V binary.
#   tools/trace/build_bench.sh <name> <out.elf> <source files...> [-- extra cflags]
# Benchmark code is built for rv64g (no compressed instructions) so that
# "instructions per block" maps onto fixed 4-byte instructions like the Raw core
# in [1].  The static libc from the distro is rv64gc; the pipeline handles the
# 2-byte RVC instructions it contains.
set -euo pipefail
CC=${CC:-riscv64-linux-gnu-gcc}
name=$1; out=$2; shift 2
srcs=(); extra=()
while [[ $# -gt 0 ]]; do
  if [[ $1 == -- ]]; then shift; extra=("$@"); break; fi
  srcs+=("$1"); shift
done
$CC -O2 -static -march=rv64g -mabi=lp64d -fno-inline-functions-called-once \
    -o "$out" "${srcs[@]}" "${extra[@]}" -lm
echo "built $name -> $out ($(stat -c %s "$out") bytes)"
