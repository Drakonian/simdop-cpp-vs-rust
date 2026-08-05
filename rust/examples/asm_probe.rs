//! Minimal single-function probes for inspecting rustc's lowering of the
//! SimdOp compare + movemask. Used only to generate the assembly listings in
//! the README ("Anatomy of the GCC slowdown"):
//!   RUSTFLAGS='-C target-cpu=native' \
//!     cargo rustc --release --example asm_probe -- --emit asm \
//!       -C llvm-args=--x86-asm-syntax=intel

use simd_op::SimdOp;

/// N=8: 512 bits of lanes, wider than AVX2's 256-bit registers.
#[unsafe(no_mangle)]
pub fn probe8(p: &[u64; 8], needle: u64) -> u64 {
    SimdOp::<8>::load(p).eq_splat(needle).msbs()
}

/// N=4: exactly native width.
#[unsafe(no_mangle)]
pub fn probe4(p: &[u64; 4], needle: u64) -> u64 {
    SimdOp::<4>::load(p).eq_splat(needle).msbs()
}

fn main() {
    // Keep the functions alive; values are irrelevant.
    let data = [0u64; 8];
    let four = [0u64; 4];
    println!("{} {}", probe8(&data, 1), probe4(&four, 1));
}
