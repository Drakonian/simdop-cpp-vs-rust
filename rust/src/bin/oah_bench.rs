//! Twin benchmark over the Rust OAHSet port. Deliberately identical — same
//! splitmix64 key generation, same phase structure, same digests — to
//! cpp/oah/twin_bench.cc, so `acc`/`checksum` lines must match between the
//! two binaries exactly (the scan digest also proves bucket layout and scan
//! order are identical). Phases mirror the upstream BM_* benchmarks: Add,
//! Get(hit), Get(miss), Scan, Erase at key lengths 10/100/1000.

use simd_op::oah::OahSet;
use simd_op::oah::rapidhash::rapidhash_micro_with_seed;
use std::time::Instant;

// Allocator parity with the C++ twin (dragonfly allocates through mimalloc).
#[cfg(target_os = "linux")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const SEED: u64 = 0x1234_5678_9ABC_DEF0;
const ELEMENTS: usize = 32000;
const REPS: usize = 7;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn make_keys(state: &mut u64, count: usize, len: usize) -> Vec<Vec<u8>> {
    (0..count)
        .map(|_| (0..len).map(|_| b'a' + (splitmix64(state) % 26) as u8).collect())
        .collect()
}

fn scan_digest(set: &mut OahSet) -> u64 {
    let mut h = 0u64;
    let mut cursor = 0;
    loop {
        cursor = set.scan(cursor, &mut |key| {
            let kh = rapidhash_micro_with_seed(key, 999);
            h = (h ^ kh).rotate_left(9).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        });
        if cursor == 0 {
            break;
        }
    }
    h
}

fn run_config(klen: usize) {
    let mut state = SEED ^ klen as u64;
    let keys = make_keys(&mut state, ELEMENTS, klen);
    let miss = make_keys(&mut state, ELEMENTS, klen);

    let (mut b_add, mut b_hit, mut b_miss, mut b_scan, mut b_erase) =
        (f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let (mut add_count, mut hit_count, mut miss_count, mut erase_count) = (0u64, 0u64, 0u64, 0u64);
    let (mut digest_full, mut digest_half) = (0u64, 0u64);
    let (mut obj_used, mut set_used) = (0usize, 0usize);

    for rep in 0..REPS {
        let mut set = OahSet::new();

        let t0 = Instant::now();
        let mut added = 0u64;
        for k in &keys {
            added += set.add(k) as u64;
        }
        b_add = b_add.min(t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        let mut hits = 0u64;
        for k in &keys {
            hits += set.contains(k) as u64;
        }
        b_hit = b_hit.min(t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        let mut misses_found = 0u64;
        for k in &miss {
            misses_found += set.contains(k) as u64;
        }
        b_miss = b_miss.min(t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        let mut folded = 0u64;
        let mut cursor = 0;
        loop {
            cursor = set.scan(cursor, &mut |key| folded += key.len() as u64);
            if cursor == 0 {
                break;
            }
        }
        b_scan = b_scan.min(t0.elapsed().as_secs_f64());

        if rep == 0 {
            add_count = added;
            hit_count = hits;
            miss_count = misses_found;
            obj_used = set.obj_malloc_used();
            set_used = set.set_malloc_used();
            digest_full = scan_digest(&mut set);
            if folded == 0 {
                println!("impossible"); // keep `folded` observable
            }
        }

        let t0 = Instant::now();
        let mut erased = 0u64;
        for k in keys.iter().take(keys.len() / 2) {
            erased += set.erase(k) as u64;
        }
        b_erase = b_erase.min(t0.elapsed().as_secs_f64());

        if rep == 0 {
            erase_count = erased;
            digest_half = scan_digest(&mut set);
        }
    }

    let n = ELEMENTS as f64;
    println!("lang=rust phase=add      klen={klen:<4} ns_per_op_best={:.1} acc={add_count}", b_add * 1e9 / n);
    println!("lang=rust phase=get_hit  klen={klen:<4} ns_per_op_best={:.1} acc={hit_count}", b_hit * 1e9 / n);
    println!("lang=rust phase=get_miss klen={klen:<4} ns_per_op_best={:.1} acc={miss_count}", b_miss * 1e9 / n);
    println!("lang=rust phase=scan     klen={klen:<4} ns_per_op_best={:.1} checksum={digest_full:#018x}", b_scan * 1e9 / n);
    println!(
        "lang=rust phase=erase    klen={klen:<4} ns_per_op_best={:.1} acc={erase_count} checksum={digest_half:#018x}",
        b_erase * 1e9 / (n / 2.0)
    );
    println!("lang=rust mem       klen={klen:<4} obj_used={obj_used} set_used={set_used}");
}

#[cfg(all(unix, target_os = "linux"))]
fn report_peak_rss() {
    #[repr(C)]
    struct Timeval {
        tv_sec: i64,
        tv_usec: i64,
    }
    #[repr(C)]
    struct Rusage {
        ru_utime: Timeval,
        ru_stime: Timeval,
        ru_maxrss: i64,
        rest: [i64; 13],
    }
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }
    // SAFETY: RUSAGE_SELF with a zeroed struct of the documented layout.
    unsafe {
        let mut ru: Rusage = core::mem::zeroed();
        if getrusage(0, &mut ru) == 0 {
            println!("lang=rust peak_rss_bytes={}", ru.ru_maxrss * 1024);
        }
    }
}

#[cfg(not(all(unix, target_os = "linux")))]
fn report_peak_rss() {}

fn main() {
    run_config(10);
    run_config(100);
    run_config(1000);
    report_peak_rss();
}
