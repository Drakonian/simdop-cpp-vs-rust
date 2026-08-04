#!/usr/bin/env bash
# Builds every realization natively under Linux (WSL2) and runs the full
# matrix pinned to CPU 0: {g++, clang++} bench.cpp and the Rust bench (which
# carries both the baseline and the opt implementation), each at three table
# sizes (L2 / L3 / DRAM regimes), three repetitions each. Run from the repo
# root inside WSL:  bash bench-wsl.sh
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
work=/tmp/simdop-bench
sizes=(65536 1048576 16777216)
reps=3

mkdir -p "$work/cpp" "$work/rust/src/bin"
cp "$root"/cpp/bench.cpp "$root"/cpp/simd_op.h "$work/cpp/"
cp "$root"/rust/Cargo.toml "$work/rust/"
cp "$root"/rust/src/lib.rs "$root"/rust/src/opt.rs "$work/rust/src/"
cp "$root"/rust/src/bin/bench.rs "$work/rust/src/bin/"

echo "== versions =="
g++ --version | head -1
clang++ --version | head -1
"$HOME/.cargo/bin/rustc" --version

echo "== building =="
g++ -O3 -march=native -std=c++20 -DNDEBUG "$work/cpp/bench.cpp" -o "$work/bench_gcc" -w
clang++ -O3 -march=native -std=c++20 -DNDEBUG "$work/cpp/bench.cpp" -o "$work/bench_clang"
RUSTFLAGS='-C target-cpu=native' "$HOME/.cargo/bin/cargo" build --release \
  --manifest-path "$work/rust/Cargo.toml" --quiet
echo "== testing rust (AVX2 path) =="
RUSTFLAGS='-C target-cpu=native' "$HOME/.cargo/bin/cargo" test --release \
  --manifest-path "$work/rust/Cargo.toml" --quiet 2>&1 | grep 'test result' | head -2

for len in "${sizes[@]}"; do
  for rep in $(seq "$reps"); do
    echo "### compiler=gcc len=$len rep=$rep"
    taskset -c 0 "$work/bench_gcc" "$len"
    echo "### compiler=clang len=$len rep=$rep"
    taskset -c 0 "$work/bench_clang" "$len"
    echo "### compiler=rustc len=$len rep=$rep"
    taskset -c 0 "$work/rust/target/release/bench" "$len"
  done
done
