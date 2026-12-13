#!/usr/bin/env bash
# Fetch Embench-IoT, build each benchmark and capture its trace into traces/embench/<name>.
# Run inside the Docker image (see Dockerfile).  Set EMBENCH_DIR to reuse a checkout.
#   GSF        Embench GLOBAL_SCALE_FACTOR: kernel repeats = LOCAL_SCALE_FACTOR * GSF
#   MAX_INSTR  instructions kept from the first entry to main (default 10M)
#   BENCHES    space-separated subset (default: every benchmark in src/)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
EMBENCH_DIR=${EMBENCH_DIR:-$root/third_party/embench-iot}
GSF=${GSF:-1}
MAX_INSTR=${MAX_INSTR:-10000000}
if [[ ! -d $EMBENCH_DIR ]]; then
  git clone --depth 1 https://github.com/embench/embench-iot "$EMBENCH_DIR"
fi
BENCHES=${BENCHES:-$(ls "$EMBENCH_DIR/src")}
mkdir -p "$root/traces/embench" "$root/traces/elf"
echo "embench $(git -C "$EMBENCH_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)" \
    > "$root/traces/embench/BUILD_INFO.txt"
for b in $BENCHES; do
  src="$EMBENCH_DIR/src/$b"
  [[ -d $src ]] || { echo "skip $b (not found)"; continue; }
  "$here/build_bench.sh" "$b" "$root/traces/elf/$b.elf" \
      "$src"/*.c "$EMBENCH_DIR/support/main.c" "$EMBENCH_DIR/support/beebsc.c" \
      "$here/embench_board.c" \
      -- -I"$EMBENCH_DIR/support" -I"$here" -I"$src" -DGLOBAL_SCALE_FACTOR="$GSF" -DWARMUP_HEAT=0 -w
  echo "$b GLOBAL_SCALE_FACTOR=$GSF" >> "$root/traces/embench/BUILD_INFO.txt"
  "$here/capture.sh" "$root/traces/elf/$b.elf" "$root/traces/embench/$b" "$MAX_INSTR" > /dev/null
  python3 -c "import json;d=json.load(open('$root/traces/embench/$b/normalize.json'));print('$b', d['main_instr'], 'instr from main,', d['startup_instr'], 'startup,', 'capped' if d['capped'] else 'full run')"
done
