#!/usr/bin/env bash
# Fetch Embench-IoT, build each benchmark and capture its trace into traces/embench/<name>.
# Run inside the Docker image (see Dockerfile).  Set EMBENCH_DIR to reuse a checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
EMBENCH_DIR=${EMBENCH_DIR:-$root/third_party/embench-iot}
CPU_MHZ=${CPU_MHZ:-200}   # raises each kernel's repeat count (LOCAL_SCALE_FACTOR * CPU_MHZ)
MAX_INSTR=${MAX_INSTR:-10000000}
BENCHES=${BENCHES:-"crc32 cubic edn huffbench matmult-int md5sum minver nbody nettle-aes nettle-sha256 nsichneu picojpeg qrduino sglib-combined slre st statemate ud wikisort"}
if [[ ! -d $EMBENCH_DIR ]]; then
  git clone --depth 1 https://github.com/embench/embench-iot "$EMBENCH_DIR"
fi
mkdir -p "$root/traces/embench" "$root/traces/elf"
: > "$root/traces/embench/repeat_counts.txt"
for b in $BENCHES; do
  src="$EMBENCH_DIR/src/$b"
  [[ -d $src ]] || { echo "skip $b (not found)"; continue; }
  "$here/build_bench.sh" "$b" "$root/traces/elf/$b.elf" \
      "$src"/*.c "$EMBENCH_DIR/support/main.c" "$EMBENCH_DIR/support/beebsc.c" \
      "$here/embench_board.c" \
      -- -I"$EMBENCH_DIR/support" -I"$here" -DCPU_MHZ="$CPU_MHZ" -DWARMUP_HEAT=0
  echo "$b CPU_MHZ=$CPU_MHZ" >> "$root/traces/embench/repeat_counts.txt"
  "$here/capture.sh" "$root/traces/elf/$b.elf" "$root/traces/embench/$b" "$MAX_INSTR"
done
