#!/usr/bin/env bash
# Builds the vendored dragonfly OAHSet test/bench binaries under Linux (WSL2).
#   bash build-wsl.sh          -> /tmp/oah-build/oah_test  (O2, asserts on)
#                                 /tmp/oah-build/oah_bench (O3, NDEBUG)
# Requires: libgtest-dev libgmock-dev libbenchmark-dev libmimalloc-dev libabsl-dev
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
out="$HOME/oah-build"  # not /tmp: WSL wipes it whenever the VM idles out
mkdir -p "$out"
# bitpacking.cc includes its own header as "src/core/detail/bitpacking.h";
# expose the vendored tree under a src/ alias to keep the file unmodified.
ln -sfn "$root" "$out/src"

SRCS=(
  "$root/core/oah_set.cc"
  "$root/core/oah_table.cc"
  "$root/core/oah_entry.cc"
  "$root/core/oah_ptr.cc"
  "$root/core/oah_pair.cc"
  "$root/core/detail/bitpacking.cc"
  "$root/shims/zmalloc_shim.cc"
  "$root/shims/test_main.cc"
  "$root/core/oah_set_test.cc"
)
INC=(-I"$root/shims" -I"$root" -I"$out")
ABSL_LIBS=$(pkg-config --libs absl_strings absl_random_random 2>/dev/null ||
  echo "-labsl_strings -labsl_random_random")
LIBS=(-lgtest -lgmock -lbenchmark -lmimalloc $ABSL_LIBS -pthread)
CXX=${CXX:-clang++}

CORE_SRCS=(
  "$root/core/oah_set.cc"
  "$root/core/oah_table.cc"
  "$root/core/oah_entry.cc"
  "$root/core/oah_ptr.cc"
  "$root/core/oah_pair.cc"
  "$root/core/detail/bitpacking.cc"
  "$root/shims/zmalloc_shim.cc"
)

echo "== test build (O2, asserts) =="
"$CXX" -O2 -march=native -std=c++20 "${INC[@]}" "${SRCS[@]}" "${LIBS[@]}" -o "$out/oah_test"
echo "== bench build (O3, NDEBUG) =="
"$CXX" -O3 -march=native -std=c++20 -DNDEBUG "${INC[@]}" "${SRCS[@]}" "${LIBS[@]}" \
  -o "$out/oah_bench"
echo "== twin bench build (O3, NDEBUG) =="
"$CXX" -O3 -march=native -std=c++20 -DNDEBUG "${INC[@]}" "${CORE_SRCS[@]}" \
  "$root/twin_bench.cc" -lmimalloc -pthread -o "$out/oah_twin_cpp"
echo "built: $out/oah_test $out/oah_bench $out/oah_twin_cpp"
