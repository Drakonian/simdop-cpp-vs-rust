//! Bit-exact port of rapidhashMicro (common/rapidhash.h, RAPIDHASH_FAST +
//! RAPIDHASH_COMPACT + little-endian configuration — exactly what dragonfly
//! compiles). Hash equality with the C++ side is load-bearing: bucket
//! placement and ext-hash fingerprints must match for the cross-language
//! checksums to agree.

const RAPID_SECRET: [u64; 8] = [
    0x2d358dccaa6c78a5,
    0x8bb84b93962eacc9,
    0x4b33a62ed433d4a3,
    0x4d5a2da51de1aa47,
    0xa0761d6478bd642f,
    0xe7037ed1a0b428db,
    0x90ed1765281c388c,
    0xaaaaaaaaaaaaaaaa,
];

#[inline(always)]
fn rapid_mum(a: &mut u64, b: &mut u64) {
    let r = (*a as u128) * (*b as u128);
    *a = r as u64;
    *b = (r >> 64) as u64;
}

#[inline(always)]
fn rapid_mix(mut a: u64, mut b: u64) -> u64 {
    rapid_mum(&mut a, &mut b);
    a ^ b
}

// Unaligned little-endian reads without per-read bounds checks — the C++
// reads via memcpy. Every call site's offset is bounded by the algorithm's
// own length branches (debug-asserted).
#[inline(always)]
fn read64(p: &[u8], off: usize) -> u64 {
    debug_assert!(off + 8 <= p.len());
    // SAFETY: caller logic guarantees off+8 <= len (see debug_assert).
    u64::from_le(unsafe { p.as_ptr().add(off).cast::<u64>().read_unaligned() })
}

#[inline(always)]
fn read32(p: &[u8], off: usize) -> u64 {
    debug_assert!(off + 4 <= p.len());
    // SAFETY: caller logic guarantees off+4 <= len (see debug_assert).
    u32::from_le(unsafe { p.as_ptr().add(off).cast::<u32>().read_unaligned() }) as u64
}

/// `rapidhashMicro_withSeed` for byte slices.
#[inline]
pub fn rapidhash_micro_with_seed(key: &[u8], mut seed: u64) -> u64 {
    let len = key.len();
    let secret = &RAPID_SECRET;
    seed ^= rapid_mix(seed ^ secret[2], secret[1]);
    let mut a: u64;
    let mut b: u64;
    let mut i = len;
    let mut p = 0usize; // offset into key

    if len <= 16 {
        if len >= 4 {
            seed ^= len as u64;
            if len >= 8 {
                a = read64(key, 0);
                b = read64(key, len - 8);
            } else {
                a = read32(key, 0);
                b = read32(key, len - 4);
            }
        } else if len > 0 {
            a = ((key[0] as u64) << 45) | key[len - 1] as u64;
            b = key[len >> 1] as u64;
        } else {
            a = 0;
            b = 0;
        }
    } else {
        if i > 80 {
            let mut see1 = seed;
            let mut see2 = seed;
            let mut see3 = seed;
            let mut see4 = seed;
            loop {
                seed = rapid_mix(read64(key, p) ^ secret[0], read64(key, p + 8) ^ seed);
                see1 = rapid_mix(read64(key, p + 16) ^ secret[1], read64(key, p + 24) ^ see1);
                see2 = rapid_mix(read64(key, p + 32) ^ secret[2], read64(key, p + 40) ^ see2);
                see3 = rapid_mix(read64(key, p + 48) ^ secret[3], read64(key, p + 56) ^ see3);
                see4 = rapid_mix(read64(key, p + 64) ^ secret[4], read64(key, p + 72) ^ see4);
                p += 80;
                i -= 80;
                if i <= 80 {
                    break;
                }
            }
            seed ^= see1;
            let see2x = see2 ^ see3;
            seed ^= see4;
            seed ^= see2x;
        }
        if i > 16 {
            seed = rapid_mix(read64(key, p) ^ secret[2], read64(key, p + 8) ^ seed);
            if i > 32 {
                seed = rapid_mix(read64(key, p + 16) ^ secret[2], read64(key, p + 24) ^ seed);
                if i > 48 {
                    seed = rapid_mix(read64(key, p + 32) ^ secret[1], read64(key, p + 40) ^ seed);
                    if i > 64 {
                        seed =
                            rapid_mix(read64(key, p + 48) ^ secret[1], read64(key, p + 56) ^ seed);
                    }
                }
            }
        }
        a = read64(key, p + i - 16) ^ i as u64;
        b = read64(key, p + i - 8);
    }

    a ^= secret[1];
    b ^= seed;
    rapid_mum(&mut a, &mut b);
    rapid_mix(a ^ secret[7], b ^ secret[1] ^ i as u64)
}

/// The table's key hash (OAHTable::Hash with its fixed seed).
#[inline]
pub fn table_hash(content: &[u8]) -> u64 {
    const K_HASH_SEED: u64 = 24061983;
    rapidhash_micro_with_seed(content, K_HASH_SEED)
}
