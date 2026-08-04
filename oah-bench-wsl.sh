#!/usr/bin/env bash
# Builds and runs the OAHSet twin benchmarks (vendored dragonfly C++ vs the
# Rust port) under Linux/WSL2, pinned to CPU 0, three runs each. The acc= and
# checksum= lines must be identical between the two binaries.
# Run from the repo root inside WSL:  bash oah-bench-wsl.sh
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
runs=3
out="$HOME/oah-twin-results"
mkdir -p "$out"

bash "$root/cpp/oah/build-wsl.sh" >/dev/null

work="$HOME/oah-rust"
mkdir -p "$work"
rm -rf "$work/src"
cp "$root/rust/Cargo.toml" "$work/"
cp -r "$root/rust/src" "$work/"
# panic=abort here only (the test profile needs unwinding for #[should_panic]);
# matches the release-binary norm and removes landing-pad codegen constraints.
RUSTFLAGS='-C target-cpu=native -C panic=abort' "$HOME/.cargo/bin/cargo" build --release \
  --manifest-path "$work/Cargo.toml" --bin oah_bench --quiet

for r in $(seq "$runs"); do
  taskset -c 0 "$HOME/oah-build/oah_twin_cpp" > "$out/cpp_$r.txt"
  taskset -c 0 "$work/target/release/oah_bench" > "$out/rust_$r.txt"
done

echo "== checksum/acc agreement =="
if diff <(grep -oE '(acc|checksum)=[0-9a-fx]+' "$out/cpp_1.txt") \
        <(grep -oE '(acc|checksum)=[0-9a-fx]+' "$out/rust_1.txt") >/dev/null; then
  echo "IDENTICAL: all acc/checksum values match between C++ and Rust"
else
  echo "MISMATCH:"
  diff <(grep -oE '(acc|checksum)=[0-9a-fx]+' "$out/cpp_1.txt") \
       <(grep -oE '(acc|checksum)=[0-9a-fx]+' "$out/rust_1.txt") || true
fi

echo "== results (run 1; all runs in $out) =="
cat "$out/cpp_1.txt"
cat "$out/rust_1.txt"
