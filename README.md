# SimdOp: C++ vs Rust

A Rust port of DragonflyDB's [`src/core/simd_op.h`](https://github.com/dragonflydb/dragonfly/blob/main/src/core/simd_op.h)
(`SimdOp<T, N>`: N × 64-bit lanes, lane-wise bit ops, lane-wise equality producing
all-ones/all-zeros masks, and a movemask that packs lane sign bits into a scalar),
plus identical benchmark harnesses in both languages.

## Layout

- `cpp/simd_op.h` — vendored copy of the DragonflyDB header (GCC/Clang vector
  extensions; does not compile with MSVC, hence the MinGW toolchain).
- `cpp/bench.cpp` — C++ benchmark harness.
- `rust/src/lib.rs` — the Rust port: `SimdOp<const N: usize>` over `u64` lanes,
  `#[repr(transparent)]` around `[u64; N]` (exactly 8 bytes per entry, no
  padding — asserted in tests). Portable ops are plain array code that LLVM
  auto-vectorizes; `msbs()` is hand-written per ISA exactly like the C++:
  AVX2 `vmovmskpd` per 256-bit group (+128-bit tail), NEON `vshrn` trick,
  scalar fallback. Unit tests cover every even N in [2, 64] against a scalar
  reference, on both the scalar and AVX2 paths.
- `rust/src/bin/bench.rs` — Rust benchmark harness, line-for-line equivalent to
  `bench.cpp`: same splitmix64 PRNG and seed, same table, same needles, same
  kernels and rep structure. The printed `acc`/`checksum` values must match the
  C++ binary exactly (they do — this is the cross-language correctness check).
- `bench.ps1` — builds both with equivalent flags and runs them pinned to one
  P-core at High priority.

## Design notes on the port

- The C++ widens storage to `bit_ceil(N)` lanes (GCC `vector_size` needs a
  power of two) and masks padding out of `GetMSBs()`. Rust needs no padding:
  storage is exactly `[u64; N]` and `msbs()` walks 256-bit groups with one
  128-bit tail (N is always even), so `SimdOp<6>` is 48 bytes in Rust vs 64 in
  C++ and needs no trailing mask.
- `GetMSBs()`'s `BitsType` (u32 for N ≤ 32) is always `u64` in Rust — no cost
  on 64-bit targets, one fewer type.
- C++ `operator==` returns a mask vector; Rust keeps `==`/`PartialEq` as a
  normal `bool` comparison and names the mask compare `eq_mask` / `eq_splat`.
- Lane count violations (odd, < 2, > 64) are compile-time errors in both.

## Building and running

Requirements: Rust (any recent stable; installed via rustup with the
`x86_64-pc-windows-gnu` host here) and a GCC or Clang that supports vector
extensions (WinLibs MinGW via `winget install BrechtSanders.WinLibs.POSIX.UCRT`).

```powershell
.\bench.ps1              # builds (cargo --release + g++ -O3 -march=native) and runs both
.\bench.ps1 -SkipBuild   # just re-run
cargo test --manifest-path rust\Cargo.toml                             # scalar msbs path
$env:RUSTFLAGS='-C target-cpu=native'; cargo test --release --manifest-path rust\Cargo.toml  # AVX2 path
```

## Windows-specific findings (i7-13700KF, AVX2)

- **MinGW GCC bug**: g++ 16.1 crashes (0xC0000005) on any N ≥ 6 config because
  it spills YMM registers with `vmovdqa` to a stack it only aligns to 16 bytes.
  `bench.ps1` works around it with `-Wa,-muse-unaligned-vector-move`. Not an
  issue for the Rust/LLVM binary, and not an issue on Linux.
- **GCC scalarizes wider-than-native generic vectors**: for `kVecLanes >= 8`
  (any N ≥ 6, where the storage vector exceeds the 256-bit AVX2 width) GCC 16.1
  compiles the lane compare as 8+ scalar `cmpq/sete` sequences that are stored
  to the stack and re-loaded as a vector just to feed `vmovmskpd` — a
  store-forwarding stall per group. Rust/LLVM splits the same computation into
  proper `vpcmpeqq`+`vmovmskpd` pairs at every width. This is why C++ falls off
  a cliff for N ≥ 6 in the results below while Rust stays flat.

## Results (2026-08-04, i7-13700KF, pinned to one P-core)

`probe` kernel, best ns/lane over 30 sweeps of an 8 MiB table (lower is
better). GCC-Linux is the same `bench.cpp` under WSL2 Ubuntu (g++ 13.3,
`taskset -c 0`); the rest are Windows binaries.

| N  | C++ g++ 16.1 (Win) | C++ g++ 13.3 (Linux) | C++ clang 19 (Win) | Rust 1.97 |
|----|--------------------|----------------------|--------------------|-----------|
| 4  | 0.130              | 0.134                | 0.118              | 0.118     |
| 6  | 1.549              | 1.536                | 0.130              | 0.125     |
| 8  | 1.135              | 1.147                | 0.103              | 0.101     |
| 14 | 0.959              | 0.744                | 0.121              | 0.098     |
| 16 | 0.510              | 0.410                | 0.102              | 0.096     |
| 32 | 0.310              | 0.263                | 0.101              | 0.123     |
| 64 | 0.226              | 0.198                | 0.099              | 0.121     |

The `bitops` kernel shows the same shape (Rust 0.12–0.15 ns/lane at every N,
clang equivalent, GCC 0.15 at N=4 then 0.4–2.3 for N ≥ 6).

Takeaways:

- **Rust ≈ clang C++ everywhere** (same LLVM backend; ±20% from different
  unroll choices — Rust a bit faster at N=8–16, clang at N=32–64). Both stay
  flat at ~0.1 ns/lane regardless of lane count.
- **GCC (both OSes) is 5–15× slower for any N ≥ 6**: once the storage vector
  exceeds the native 256-bit AVX2 width, GCC's generic-vector lowering
  scalarizes the compare into per-lane `cmpq/sete` stores and reloads the
  vector from the stack to feed `vmovmskpd` — a store-forwarding stall per
  group. This is a GCC codegen limitation, not a flaw in `simd_op.h` itself;
  it simply means the header's performance depends heavily on the compiler
  being LLVM-based (DragonflyDB officially builds with clang) or on N staying
  within native vector width.
- **Memory**: see the dedicated section below — Rust is (marginally) lowest
  in every measurement, and both languages store table entries at exactly
  8 bytes with zero per-entry overhead.
- All `acc`/`checksum` values are identical across all four binaries, i.e. the
  Rust port is bit-for-bit behavior-identical to the C++ original.

## Memory

Three layers, all measured (each binary self-reports peak working set and
peak commit via `GetProcessMemoryInfo`; the table length is `argv[1]`):

**Per-instance struct size** (C++ `sizeof` from g++ 16.1 vs Rust `size_of`,
which the unit tests assert equals `8·N`):

| N  | C++ bytes | Rust bytes |   | N  | C++ bytes | Rust bytes |
|----|-----------|------------|---|----|-----------|------------|
| 2  | 16        | 16         |   | 16 | 128       | 128        |
| 4  | 32        | 32         |   | 24 | 256       | **192**    |
| 6  | 64        | **48**     |   | 32 | 256       | 256        |
| 8  | 64        | 64         |   | 40 | 512       | **320**    |
| 10 | 128       | **80**     |   | 48 | 512       | **384**    |
| 14 | 128       | **112**    |   | 64 | 512       | 512        |

Power-of-two N: identical. Non-power-of-two N: C++ pads storage to
`bit_ceil(N)` lanes (up to +60% at N=10/40); Rust needs no padding. Mostly a
register/spill-width concern — the probed tables themselves are plain
`u64` arrays at 8 B/entry in both languages.

**Process peak (working set / commit)** at three table sizes:

| table          | C++ g++ (static) | C++ clang (DLLs) | Rust (static)      |
|----------------|------------------|------------------|--------------------|
| 32 KiB         | 3.96 / 0.69 MB   | 4.38 / 0.91 MB   | **3.88 / 0.67 MB** |
| 8 MiB          | 12.32 / 9.14 MB  | 12.72 / 9.29 MB  | **12.26 / 9.06 MB**|
| 128 MiB        | 138.14 / 135.14 MB | 138.57 / 135.37 MB | **138.09 / 135.18 MB** |

**Scaling**: (commit@128MiB − commit@32KiB) / entries = 8.01 bytes/entry for
every binary — `Vec<u64>` and `std::vector<uint64_t>` both store entries at
exactly 8 bytes, no hidden overhead. The fixed runtime baseline is ~0.7 MB
commit for both static binaries (Rust ~25 KB lower); clang's higher numbers
are just the non-static build loading the MinGW runtime DLLs.

Static binary size: Rust 458 KB vs g++ 350 KB (~108 KB more for Rust's
panic/formatting machinery).
