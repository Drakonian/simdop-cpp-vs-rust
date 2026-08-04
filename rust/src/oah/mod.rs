//! Rust port of DragonflyDB's OAHSet — the open-addressing hash set built on
//! top of the SimdOp probing primitive (see `cpp/oah/` for the vendored C++
//! originals this mirrors: oah_base/oah_entry/oah_ptr/ptr_vector/oah_table/
//! oah_set + the rapidhash and ascii-packing codecs).
//!
//! Everything observable matches the C++: rapidhash and the 7-bit ASCII key
//! packing are bit-exact ports, so hashes, bucket placement, fingerprints and
//! scan cursors are identical; the twin benchmarks assert that with
//! cross-language checksums. The one deliberate difference is allocation
//! accounting (exact requested bytes here vs mimalloc usable sizes there —
//! see `mem`).

pub mod ascii_pack;
pub mod codec;
pub mod entry;
pub mod mem;
pub mod ptr_vector;
pub mod rapidhash;
pub mod table;

pub use table::OahSet;

#[cfg(test)]
mod tests {
    use super::codec::AsciiStr;
    use super::mem;
    use super::table::OahSet;
    use super::{entry, ptr_vector, rapidhash};

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn random_string(state: &mut u64, len: usize) -> Vec<u8> {
        const ALPHANUM: &[u8] = b"1234567890abcdefghijklmnopqrstuvwxyz";
        (0..len).map(|_| ALPHANUM[(splitmix64(state) % ALPHANUM.len() as u64) as usize]).collect()
    }

    /// Every test must leave the thread-local allocation counter unchanged
    /// (the Rust analog of the C++ fixture's zmalloc_used_memory_tl == 0).
    fn with_leak_check(f: impl FnOnce()) {
        let before = mem::used_memory();
        f();
        assert_eq!(mem::used_memory(), before, "allocation leak detected");
    }

    // C++ OAHSetTest.OAHEntryTest
    #[test]
    fn oah_entry_roundtrip() {
        with_leak_check(|| {
            for key in [&b"key"[..], b"a-much-longer-key-that-wont-pack?\x80!", b""] {
                let tp = entry::create(key, key.len() as u32, entry::NO_EXPIRY);
                assert!(!entry::has_expiry(tp));
                assert_eq!(entry::decode_key(tp), key);
                entry::destroy(tp);
            }
            // With expiry.
            let tp = entry::create(b"withttl", 7, 12345);
            assert!(entry::has_expiry(tp));
            assert_eq!(entry::get_expiry(tp), 12345);
            assert_eq!(entry::decode_key(tp), b"withttl");
            entry::destroy(tp);
        });
    }

    // C++ OAHSetTest.AsciiEncoding
    #[test]
    fn ascii_encoding() {
        with_leak_check(|| {
            // len in [8, 128] and pure ASCII => packed (content shorter than key)
            let key = AsciiStr::new(b"12345678");
            assert!(key.encoded());
            assert_eq!(key.content().len(), 7);
            // short keys stay raw
            let key = AsciiStr::new(b"1234567");
            assert!(!key.encoded());
            // non-ascii stays raw
            let key = AsciiStr::new(b"12345678\xFF");
            assert!(!key.encoded());
            // stored + decoded round trip through an entry blob
            let src = b"hello world, packed key!";
            let ek = AsciiStr::new(src);
            assert!(ek.encoded());
            let tp = entry::create(ek.content(), ek.len(), entry::NO_EXPIRY);
            assert_eq!(entry::decode_key(tp), src);
            assert!(entry::key_matches(tp, ek.content(), ek.len()));
            entry::destroy(tp);
        });
    }

    // C++ OAHSetTest.KeySizeEncoding (size codec limits)
    #[test]
    fn key_size_encoding() {
        use super::codec::*;
        for size in [0u32, 1, 63, 64, 100, 8191, 8192, 100000, (1 << 29) - 1] {
            let fs = size_field_size(size);
            let mut buf = [0u8; 4];
            size_write(size, fs, &mut buf);
            let (read, read_fs) = size_read(&buf);
            assert_eq!((read, read_fs), (size, fs), "size {size}");
        }
    }

    // C++ OAHSetTest.PtrVectorLinearThenDouble
    #[test]
    fn ptr_vector_linear_then_double() {
        with_leak_check(|| {
            let mut slot = ptr_vector::create(2);
            assert_eq!(ptr_vector::size(slot), 2);
            let mut expected = 2;
            while expected < 128 {
                ptr_vector::grow(&mut slot);
                expected += 2;
                assert_eq!(ptr_vector::size(slot), expected, "linear growth by 2");
            }
            ptr_vector::grow(&mut slot);
            assert_eq!(ptr_vector::size(slot), 256, "doubling past 128");
            ptr_vector::destroy(slot);
        });
    }

    // C++ OAHSetTest.Basic / OAHSetAddFindTest
    #[test]
    fn basic_add_find() {
        with_leak_check(|| {
            let mut set = OahSet::new();
            assert!(set.add(b"foo"));
            assert!(set.add(b"bar"));
            assert!(!set.add(b"foo"), "duplicate insertion returns false");
            assert!(set.contains(b"foo"));
            assert!(set.contains(b"bar"));
            assert!(!set.contains(b"baz"));
            assert_eq!(set.upper_bound_size(), 2);
            drop(set);
        });
    }

    // C++ OAHSetTest.NoDuplicateInsertion (many keys, packed and raw)
    #[test]
    fn no_duplicate_insertion() {
        with_leak_check(|| {
            let mut state = 0xC0FFEE;
            let keys: Vec<Vec<u8>> =
                (0..1000).map(|i| random_string(&mut state, 5 + i % 60)).collect();
            let mut set = OahSet::new();
            let mut added = 0;
            for k in &keys {
                if set.add(k) {
                    added += 1;
                }
            }
            for k in &keys {
                assert!(!set.add(k), "re-adding {:?}", String::from_utf8_lossy(k));
                assert!(set.contains(k));
            }
            assert_eq!(set.upper_bound_size(), added);
            drop(set);
        });
    }

    // C++ OAHSetTest.StandardAddErase
    #[test]
    fn standard_add_erase() {
        with_leak_check(|| {
            let mut state = 7;
            let keys: Vec<Vec<u8>> = (0..4000)
                .map(|_| {
                    let len = 10 + (splitmix64(&mut state) % 20) as usize;
                    random_string(&mut state, len)
                })
                .collect();
            let mut set = OahSet::new();
            let mut reference = std::collections::HashSet::new();
            for k in &keys {
                assert_eq!(set.add(k), reference.insert(k.clone()), "add mismatch");
            }
            assert_eq!(set.upper_bound_size(), reference.len());
            for (i, k) in keys.iter().enumerate() {
                if i % 3 == 0 {
                    assert_eq!(set.erase(k), reference.remove(k), "erase mismatch");
                }
            }
            assert_eq!(set.size_slow(), reference.len());
            for k in &reference {
                assert!(set.contains(k));
            }
            drop(set);
        });
    }

    // C++ OAHSetTest.SimdFindEraseStress — hammer one window via colliding adds
    #[test]
    fn find_erase_stress() {
        with_leak_check(|| {
            let mut set = OahSet::new();
            let keys: Vec<Vec<u8>> = (0..600).map(|i| format!("stress_{i}").into_bytes()).collect();
            for k in &keys {
                assert!(set.add(k));
            }
            for k in keys.iter().step_by(2) {
                assert!(set.erase(k));
            }
            for (i, k) in keys.iter().enumerate() {
                assert_eq!(set.contains(k), i % 2 == 1, "key {i}");
            }
            for k in keys.iter().step_by(2) {
                assert!(set.add(k), "re-add after erase");
            }
            assert_eq!(set.upper_bound_size(), keys.len());
            drop(set);
        });
    }

    // C++ OAHSetTest.Resizing / Grow
    #[test]
    fn resizing_preserves_members() {
        with_leak_check(|| {
            let mut set = OahSet::new();
            let mut state = 99;
            let keys: Vec<Vec<u8>> = (0..20000).map(|_| random_string(&mut state, 12)).collect();
            let mut expect = std::collections::HashSet::new();
            for k in &keys {
                assert_eq!(set.add(k), expect.insert(k.clone()));
            }
            let collected = set.iter_keys();
            assert_eq!(collected.len(), expect.len());
            for k in &collected {
                assert!(expect.contains(k));
            }
            drop(set);
        });
    }

    // C++ OAHSetTest.Reserve
    #[test]
    fn reserve_prevents_growth() {
        with_leak_check(|| {
            let mut set = OahSet::new();
            set.reserve(1000);
            let buckets_before = set.bucket_count();
            for i in 0..1000 {
                set.add(format!("key{i}").as_bytes());
            }
            assert_eq!(set.bucket_count(), buckets_before, "no growth after Reserve");
            drop(set);
        });
    }

    // C++ OAHSetTest.Ttl / SetFieldExpire*
    #[test]
    fn ttl_expiry() {
        with_leak_check(|| {
            let mut set = OahSet::new();
            set.set_time(100);
            assert!(set.add_with_ttl(b"short", 5));
            assert!(set.add_with_ttl(b"long", 50));
            assert!(set.add(b"forever"));
            assert!(set.expiration_used());
            assert_eq!(set.size_slow(), 3);

            set.set_time(106); // "short" expired
            assert!(!set.contains(b"short"));
            assert!(set.contains(b"long"));
            assert!(set.contains(b"forever"));
            assert_eq!(set.size_slow(), 2);

            set.set_time(200); // everything with a TTL expired
            assert_eq!(set.size_slow(), 1);
            assert!(set.contains(b"forever"));

            // Re-adding an expired member reuses its cell.
            assert!(set.add_with_ttl(b"short", 5));
            assert_eq!(set.size_slow(), 2);
            drop(set);
        });
    }

    // C++ OAHSetTest.AddManyKeepTtl / AddManyOverwriteTtl
    #[test]
    fn add_many_ttl_semantics() {
        with_leak_check(|| {
            let mut set = OahSet::new();
            set.set_time(1000);
            assert!(set.add_with_ttl(b"k1", 100));

            // keepttl=true leaves the existing expiry alone.
            let added = set.add_many(&[b"k1", b"k2"], 5, true);
            assert_eq!(added, 1);
            let f1 = set.find(b"k1").unwrap();
            assert_eq!(set.expiry_at(f1), 1100);

            // keepttl=false overwrites it.
            let added = set.add_many(&[b"k1"], 5, false);
            assert_eq!(added, 0);
            let f1 = set.find(b"k1").unwrap();
            assert_eq!(set.expiry_at(f1), 1005);
            drop(set);
        });
    }

    // C++ OAHSetTest.SimpleScan / ScanGuarantees
    #[test]
    fn scan_sees_all_members() {
        with_leak_check(|| {
            let mut state = 4242;
            let mut set = OahSet::new();
            let mut expect = std::collections::HashSet::new();
            for _ in 0..5000 {
                let k = random_string(&mut state, 16);
                set.add(&k);
                expect.insert(k);
            }
            let mut seen = std::collections::HashSet::new();
            let mut cursor = 0;
            loop {
                cursor = set.scan(cursor, &mut |k| {
                    seen.insert(k.to_vec());
                });
                if cursor == 0 {
                    break;
                }
            }
            assert_eq!(seen, expect);
            drop(set);
        });
    }

    // C++ OAHSetTest.XtremeScanGrow: scan remains complete while growing
    #[test]
    fn scan_guarantee_under_growth() {
        with_leak_check(|| {
            let mut state = 777;
            let mut set = OahSet::new();
            let initial: Vec<Vec<u8>> = (0..500).map(|_| random_string(&mut state, 12)).collect();
            for k in &initial {
                set.add(k);
            }
            let mut seen = std::collections::HashSet::new();
            let mut cursor = 0;
            let mut grow_budget = 3000;
            loop {
                cursor = set.scan(cursor, &mut |k| {
                    seen.insert(k.to_vec());
                });
                // Grow between scan calls; already-covered ranges must stay covered.
                for _ in 0..200 {
                    if grow_budget > 0 {
                        grow_budget -= 1;
                        set.add(&random_string(&mut state, 12));
                    }
                }
                if cursor == 0 {
                    break;
                }
            }
            for k in &initial {
                assert!(seen.contains(k), "initial member missed by scan");
            }
            drop(set);
        });
    }

    // C++ OAHSetTest.IntOnly (small numeric keys, below packing threshold)
    #[test]
    fn int_keys() {
        with_leak_check(|| {
            let mut set = OahSet::new();
            for i in 0..10000u32 {
                assert!(set.add(i.to_string().as_bytes()));
            }
            for i in 0..10000u32 {
                assert!(set.contains(i.to_string().as_bytes()));
                assert!(!set.add(i.to_string().as_bytes()));
            }
            drop(set);
        });
    }

    // C++ ShrinkTest.BasicShrink / ShrinkUsesOverloadAwareTarget
    #[test]
    fn shrink_preserves_members() {
        with_leak_check(|| {
            let mut set = OahSet::new();
            let keys: Vec<Vec<u8>> = (0..3000).map(|i| format!("shrink_{i}").into_bytes()).collect();
            for k in &keys {
                set.add(k);
            }
            // Erase most, then shrink hard.
            for k in keys.iter().skip(300) {
                set.erase(k);
            }
            let before = set.bucket_count();
            set.shrink(2);
            assert!(set.bucket_count() < before, "table must shrink");
            for k in keys.iter().take(300) {
                assert!(set.contains(k), "member lost in shrink");
            }
            assert_eq!(set.size_slow(), 300);
            drop(set);
        });
    }

    // C++ OAHSetTest.ClearStepIncremental / ClearStepFullBucketCount
    #[test]
    fn clear_step_incremental() {
        with_leak_check(|| {
            let mut set = OahSet::new();
            for i in 0..2000 {
                set.add_with_ttl(format!("cs_{i}").as_bytes(), 100);
            }
            let mut start = 0;
            loop {
                start = set.clear_step(start, 64);
                if start as usize >= set.capacity() as usize {
                    break;
                }
            }
            assert_eq!(set.upper_bound_size(), 0);
            assert!(!set.expiration_used(), "TTL flag resets once empty");
            assert_eq!(set.obj_malloc_used(), 0);
            drop(set);
        });
    }

    // C++ OAHSetTest.Fill
    #[test]
    fn fill_clones_members_and_ttl() {
        with_leak_check(|| {
            let mut set = OahSet::new();
            set.set_time(50);
            for i in 0..1000 {
                if i % 2 == 0 {
                    set.add(format!("fill_{i}").as_bytes());
                } else {
                    set.add_with_ttl(format!("fill_{i}").as_bytes(), 30 + i as u32);
                }
            }
            let mut other = OahSet::new();
            set.fill(&mut other);
            assert_eq!(other.upper_bound_size(), 1000);
            assert_eq!(other.time_now(), 50);
            for i in 0..1000 {
                let key = format!("fill_{i}");
                let found = other.find(key.as_bytes()).unwrap();
                if i % 2 == 1 {
                    assert_eq!(other.expiry_at(found), 50 + 30 + i as u32);
                }
            }
            drop(set);
            drop(other);
        });
    }

    // C++ OAHSetTest.GetRandomMember*
    #[test]
    fn random_member() {
        with_leak_check(|| {
            let mut set = OahSet::new();
            assert_eq!(set.get_random_member(), None);
            set.add(b"only");
            for _ in 0..10 {
                assert_eq!(set.get_random_member().unwrap(), b"only");
            }
            for i in 0..100 {
                set.add(format!("rm_{i}").as_bytes());
            }
            let m = set.get_random_member().unwrap();
            assert!(set.contains(&m));
            drop(set);
        });
    }

    // C++ OAHSetTest.ExpirationUsedTracking
    #[test]
    fn expiration_used_tracking() {
        with_leak_check(|| {
            let mut set = OahSet::new();
            set.add(b"plain");
            assert!(!set.expiration_used());
            set.add_with_ttl(b"ttl", 10);
            assert!(set.expiration_used());
            set.clear();
            assert!(!set.expiration_used());
            drop(set);
        });
    }

    // Hash portability: reference values generated by the vendored C++
    // rapidhashMicro_withSeed (cpp/oah/common/rapidhash.h, clang, seed
    // 24061983, data[i] = (i*131+7) & 0xFF) — every length the algorithm
    // branches on. Bit-exactness here is what makes bucket placement and the
    // twin-benchmark checksums match the C++ table.
    #[test]
    fn rapidhash_reference_vectors() {
        const VECTORS: &[(usize, u64)] = &[
            (0, 0x1823f636089ec450),
            (1, 0x01734ce06931a427),
            (3, 0x46fc1094db180c99),
            (4, 0xa09ab354948653d8),
            (7, 0x4327e5145e847b4f),
            (8, 0x3e72e00a375ba466),
            (15, 0x10539170a713c1e1),
            (16, 0x3d4291b19f654c04),
            (17, 0xb56a798750360815),
            (32, 0xb98aa0efb3118b62),
            (48, 0x82555bce0db1b912),
            (63, 0x8c4f133f7a09a048),
            (64, 0xf504c3492cb3918d),
            (80, 0x7fe91d48720dfc1d),
            (81, 0xa12bf46c911adb42),
            (100, 0xba824c98ec62ffc0),
            (160, 0xc4179156ec6b327c),
            (200, 0x160d47235f4d02a3),
        ];
        for &(len, expected) in VECTORS {
            let data: Vec<u8> = (0..len).map(|i| (i * 131 + 7) as u8).collect();
            assert_eq!(
                rapidhash::rapidhash_micro_with_seed(&data, 24061983),
                expected,
                "len {len}"
            );
        }
    }
}
