//! Benchmark harness. Deliberately identical — same PRNG, same table, same
//! needles, same kernels, same rep structure — to cpp/bench.cpp, so the `acc`
//! and `checksum` values must match between the two binaries exactly, and the
//! timings are apples-to-apples.

use simd_op::SimdOp;
use std::time::Instant;

const TABLE_LEN: usize = 1 << 20; // 8 MiB of u64 entries
const WARMUP: usize = 3;
const REPS: usize = 30;
const SEED: u64 = 0x1234_5678_9ABC_DEF0;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// OAHSet-style probe: load a group, compare every lane to the needle, count
/// the match mask's bits.
#[inline(never)]
fn probe_sweep<const N: usize>(table: &[u64], needle: u64) -> u64 {
    let mut acc = 0u64;
    for chunk in table.chunks_exact(N) {
        let mask = SimdOp::<N>::load(chunk.try_into().unwrap()).eq_splat(needle).msbs();
        acc = acc.wrapping_add(mask.count_ones() as u64);
    }
    acc
}

/// Exercises the remaining ops (&, |, ~, >>) plus eq_mask in one chain. Each
/// lane is transformed and compared against the same transform of a runtime
/// needle, so the chain is data-dependent and cannot be folded away, and the
/// eq_mask keeps every bit of `w` demanded (no pruning down to sign bits).
#[inline(never)]
fn bitops_sweep<const N: usize>(table: &[u64], needle: u64) -> u64 {
    let a = SimdOp::<N>::splat(0xF0F0_F0F0_F0F0_F0F0);
    let n = SimdOp::<N>::splat(needle);
    let wn = (n & a) | ((!n) >> 33);
    let mut acc = 0u64;
    for chunk in table.chunks_exact(N) {
        let v = SimdOp::<N>::load(chunk.try_into().unwrap());
        let w = (v & a) | ((!v) >> 33);
        acc = acc.wrapping_add(w.eq_mask(wn).msbs().count_ones() as u64);
    }
    acc
}

/// Untimed, position-sensitive digest used to cross-check the two languages:
/// any mask bit in the wrong lane or group changes the result.
#[inline(never)]
fn probe_checksum<const N: usize>(table: &[u64], needle: u64) -> u64 {
    let mut h = 0u64;
    for chunk in table.chunks_exact(N) {
        let mask = SimdOp::<N>::load(chunk.try_into().unwrap()).eq_splat(needle).msbs();
        h = (h ^ mask).rotate_left(9).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    h
}

/// Same digest over the bitops kernel's masks, covering &, |, ~ and >>.
#[inline(never)]
fn bitops_checksum<const N: usize>(table: &[u64], needle: u64) -> u64 {
    let a = SimdOp::<N>::splat(0xF0F0_F0F0_F0F0_F0F0);
    let n = SimdOp::<N>::splat(needle);
    let wn = (n & a) | ((!n) >> 33);
    let mut h = 0u64;
    for chunk in table.chunks_exact(N) {
        let v = SimdOp::<N>::load(chunk.try_into().unwrap());
        let w = (v & a) | ((!v) >> 33);
        h = (h ^ w.eq_mask(wn).msbs()).rotate_left(9).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    h
}

fn time_reps(mut sweep: impl FnMut(usize) -> u64) -> (f64, f64, u64) {
    let mut acc = 0u64;
    for r in 0..WARMUP {
        acc ^= sweep(r);
    }
    let (mut best, mut total) = (f64::INFINITY, 0f64);
    for r in 0..REPS {
        let t0 = Instant::now();
        let s = sweep(r);
        let dt = t0.elapsed().as_secs_f64();
        acc = acc.wrapping_add(s);
        best = best.min(dt);
        total += dt;
    }
    (best, total / REPS as f64, acc)
}

fn run_config<const N: usize>(table: &[u64], needles: &[u64]) {
    let lanes = (table.len() / N * N) as f64;

    let (best, avg, acc) = time_reps(|r| probe_sweep::<N>(table, needles[r % needles.len()]));
    println!(
        "lang=rust kernel=probe  N={N:<2} ns_per_lane_best={:.4} ns_per_lane_avg={:.4} acc={acc}",
        best * 1e9 / lanes,
        avg * 1e9 / lanes
    );

    let (best, avg, acc) = time_reps(|r| bitops_sweep::<N>(table, needles[r % needles.len()]));
    println!(
        "lang=rust kernel=bitops N={N:<2} ns_per_lane_best={:.4} ns_per_lane_avg={:.4} acc={acc}",
        best * 1e9 / lanes,
        avg * 1e9 / lanes
    );

    println!(
        "lang=rust kernel=probe  N={N:<2} checksum={:#018x}",
        probe_checksum::<N>(table, needles[0])
    );
    println!(
        "lang=rust kernel=bitops N={N:<2} checksum={:#018x}",
        bitops_checksum::<N>(table, needles[0])
    );
}

#[cfg(windows)]
fn report_peak_memory() {
    #[repr(C)]
    #[allow(dead_code)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
    }
    // SAFETY: pseudo-handle from GetCurrentProcess is always valid; the struct
    // is repr(C) with the documented PROCESS_MEMORY_COUNTERS layout.
    unsafe {
        let mut pmc: ProcessMemoryCounters = core::mem::zeroed();
        pmc.cb = size_of::<ProcessMemoryCounters>() as u32;
        if GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            println!(
                "lang=rust peak_working_set_bytes={} peak_commit_bytes={}",
                pmc.peak_working_set_size, pmc.peak_pagefile_usage
            );
        }
    }
}

#[cfg(not(windows))]
fn report_peak_memory() {}

fn main() {
    let table_len: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(TABLE_LEN);
    let mut state = SEED;
    let table: Vec<u64> = (0..table_len).map(|_| splitmix64(&mut state)).collect();
    let needles: Vec<u64> = (0..REPS)
        .map(|_| table[(splitmix64(&mut state) % table_len as u64) as usize])
        .collect();

    run_config::<4>(&table, &needles);
    run_config::<6>(&table, &needles);
    run_config::<8>(&table, &needles);
    run_config::<14>(&table, &needles);
    run_config::<16>(&table, &needles);
    run_config::<32>(&table, &needles);
    run_config::<64>(&table, &needles);

    report_peak_memory();
}
