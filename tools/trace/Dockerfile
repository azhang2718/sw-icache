# Ubuntu environment for the real-trace pipeline (plan 5.1).
#   docker build -t sw-icache-trace tools/trace
#   docker run --rm -v "$PWD":/work -w /work sw-icache-trace tools/trace/capture_all.sh
FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        gcc-riscv64-linux-gnu binutils-riscv64-linux-gnu libc6-dev-riscv64-cross qemu-user \
        python3 python3-numpy git make ca-certificates \
    && rm -rf /var/lib/apt/lists/*
