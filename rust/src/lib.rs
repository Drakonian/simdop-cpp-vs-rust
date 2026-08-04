//! A Rust port of DragonflyDB's `SimdOp<T, N>` (`src/core/simd_op.h`).
//!
//! [`SimdOp<N>`] wraps `N` consecutive `u64` lanes and provides lane-wise bit
//! operations, lane-wise equality that yields all-ones/all-zeros mask lanes,
//! and [`SimdOp::msbs`], which packs each lane's sign bit (bit 63) into a
//! scalar bitmask with x86 movemask semantics (LSB = lane 0) on every ISA.
//!
//! Name mapping from the C++ original:
//!
//! | C++                          | Rust                   |
//! |------------------------------|------------------------|
//! | `Fill(v)`                    | [`SimdOp::splat`]      |
//! | `Load(ptr)`                  | [`SimdOp::load`]       |
//! | `operator&`, `\|`, `~`, `>>` | `&`, `\|`, `!`, `>>`   |
//! | `operator==(SimdOp)`         | [`SimdOp::eq_mask`]    |
//! | `operator==(T)`              | [`SimdOp::eq_splat`]   |
//! | `GetMSBs()`                  | [`SimdOp::msbs`]       |
//!
//! Deliberate differences:
//! - Lanes are fixed to `u64`. The C++ template only admits 8-byte integral
//!   `T`, and DragonflyDB instantiates it with `uint64_t`; fixing the type
//!   makes `>>` unambiguously a logical shift.
//! - The C++ type widens storage to `bit_ceil(N)` lanes because GCC's
//!   `vector_size` requires a power of two, then strips the padding out of
//!   `GetMSBs()`. Rust needs no padding: the struct is exactly `[u64; N]` —
//!   8 bytes per lane, no more — and `msbs()` walks 256-bit groups with one
//!   128-bit tail (`N` is even), so there are never stray bits to mask.
//! - `GetMSBs()` returns `uint32_t` for `N <= 32` in C++; here it is always
//!   `u64` (no cost difference on 64-bit targets, one fewer type to juggle).
//! - `==` via `PartialEq` stays an ordinary `bool` comparison, as derived;
//!   the mask-producing compare is the named method [`SimdOp::eq_mask`].
//!
//! Lane count constraints match the C++ `static_assert`s: `N` must be even
//! and in `[2, 64]`. Violations are compile-time errors (reported when the
//! offending instantiation is codegenned).

pub mod oah;
pub mod opt;

use core::array;
use core::ops::{BitAnd, BitOr, Not, Shr};

/// `N` lanes of `u64`, exactly `8 * N` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct SimdOp<const N: usize> {
    lanes: [u64; N],
}

impl<const N: usize> SimdOp<N> {
    /// Number of lanes (C++ `kLanes`).
    pub const LANES: usize = N;

    const VALID: () = assert!(
        N >= 2 && N <= 64 && N % 2 == 0,
        "N must be an even lane count in [2, 64]"
    );

    /// Broadcasts `value` into every lane (C++ `Fill`).
    #[inline]
    #[must_use]
    pub const fn splat(value: u64) -> Self {
        const { Self::VALID };
        Self { lanes: [value; N] }
    }

    /// Loads `N` lanes (C++ `Load`; no padding lanes exist to zero here).
    #[inline]
    #[must_use]
    pub const fn load(lanes: &[u64; N]) -> Self {
        const { Self::VALID };
        Self { lanes: *lanes }
    }

    /// Loads the first `N` elements of `slice`; panics if it is shorter.
    #[inline]
    #[must_use]
    pub fn from_slice(slice: &[u64]) -> Self {
        Self::load(slice[..N].try_into().unwrap())
    }

    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [u64; N] {
        self.lanes
    }

    #[inline]
    #[must_use]
    pub const fn as_array(&self) -> &[u64; N] {
        &self.lanes
    }

    /// Lane-wise `==`: a lane becomes all-ones on match, all-zeros otherwise
    /// (C++ `operator==(SimdOp)`). Combine with [`Self::msbs`] to get a match
    /// bitmask.
    #[inline]
    #[must_use]
    pub fn eq_mask(self, other: Self) -> Self {
        Self {
            lanes: array::from_fn(|i| if self.lanes[i] == other.lanes[i] { u64::MAX } else { 0 }),
        }
    }

    /// Lane-wise `== value` (C++ `operator==(T)`).
    #[inline]
    #[must_use]
    pub fn eq_splat(self, value: u64) -> Self {
        self.eq_mask(Self::splat(value))
    }

    /// Packs each lane's bit 63 into a bitmask, LSB = lane 0 — x86 movemask
    /// semantics on all ISAs (C++ `GetMSBs`).
    ///
    /// Like the original, the movemask is hand-written per ISA: AVX2 uses
    /// `vmovmskpd` per 256-bit group (plus a 128-bit tail when `N % 4 != 0`),
    /// NEON uses the `vshrn` narrowing trick per 128-bit pair, and everything
    /// else falls back to a scalar fold.
    #[inline]
    #[must_use]
    pub fn msbs(self) -> u64 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        return self.msbs_avx2();
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        return self.msbs_neon();
        #[allow(unreachable_code)]
        self.msbs_scalar()
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline]
    fn msbs_avx2(&self) -> u64 {
        use core::arch::x86_64::{
            _mm_castsi128_pd, _mm_loadu_si128, _mm_movemask_pd, _mm256_castsi256_pd,
            _mm256_loadu_si256, _mm256_movemask_pd,
        };
        let ptr = self.lanes.as_ptr();
        let mut bits = 0u64;
        let mut i = 0;
        while i + 4 <= N {
            // SAFETY: lanes [i, i+4) are in bounds, loadu allows any
            // alignment, and the cfg gate guarantees AVX2 is compiled in.
            let group = unsafe {
                _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_loadu_si256(ptr.add(i).cast())))
            };
            bits |= (group as u64) << i;
            i += 4;
        }
        if i < N {
            // SAFETY: N is even so exactly lanes [i, i+2) remain in bounds,
            // and the cfg gate guarantees SSE2 (implied by AVX2) is compiled in.
            let tail = unsafe {
                _mm_movemask_pd(_mm_castsi128_pd(_mm_loadu_si128(ptr.add(i).cast())))
            };
            bits |= (tail as u64) << i;
        }
        bits
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn msbs_neon(&self) -> u64 {
        use core::arch::aarch64::{vget_lane_u64, vld1q_u64, vreinterpret_u64_u32, vshrn_n_u64};
        let ptr = self.lanes.as_ptr();
        let mut bits = 0u64;
        let mut i = 0;
        while i < N {
            // No NEON movemask; vshrn narrows each 64-bit lane's high half so
            // the two sign bits land at bits 31 and 63 of the packed result.
            // SAFETY: N is even so lanes [i, i+2) are in bounds, and the cfg
            // gate guarantees NEON is compiled in.
            let packed = unsafe {
                vget_lane_u64::<0>(vreinterpret_u64_u32(vshrn_n_u64::<32>(vld1q_u64(ptr.add(i)))))
            };
            bits |= (((packed >> 31) & 1) | ((packed >> 62) & 2)) << i;
            i += 2;
        }
        bits
    }

    fn msbs_scalar(&self) -> u64 {
        let mut bits = 0u64;
        let mut i = 0;
        while i < N {
            bits |= (self.lanes[i] >> 63) << i;
            i += 1;
        }
        bits
    }
}

impl<const N: usize> Default for SimdOp<N> {
    /// All-zero lanes (C++ default constructor).
    #[inline]
    fn default() -> Self {
        Self::splat(0)
    }
}

impl<const N: usize> BitAnd for SimdOp<N> {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self { lanes: array::from_fn(|i| self.lanes[i] & rhs.lanes[i]) }
    }
}

impl<const N: usize> BitOr for SimdOp<N> {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self { lanes: array::from_fn(|i| self.lanes[i] | rhs.lanes[i]) }
    }
}

impl<const N: usize> Not for SimdOp<N> {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        Self { lanes: array::from_fn(|i| !self.lanes[i]) }
    }
}

/// Lane-wise logical shift right by a uniform amount (C++ `operator>>`).
/// Debug builds panic if `shift >= 64` (the C++ version is UB there).
impl<const N: usize> Shr<u32> for SimdOp<N> {
    type Output = Self;
    #[inline]
    fn shr(self, shift: u32) -> Self {
        Self { lanes: array::from_fn(|i| self.lanes[i] >> shift) }
    }
}

#[cfg(test)]
mod tests {
    use super::SimdOp;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn msbs_ref<const N: usize>(lanes: &[u64; N]) -> u64 {
        lanes.iter().enumerate().fold(0, |bits, (i, l)| bits | ((l >> 63) << i))
    }

    fn random_lanes<const N: usize>(state: &mut u64) -> [u64; N] {
        core::array::from_fn(|_| splitmix64(state))
    }

    fn check_one_width<const N: usize>() {
        assert_eq!(size_of::<SimdOp<N>>(), N * 8, "must be exactly 8 bytes per lane");

        let mut state = 0xDEAD_BEEF_u64 ^ (N as u64);
        for round in 0..200 {
            let a: [u64; N] = random_lanes(&mut state);
            let b: [u64; N] = random_lanes(&mut state);
            let va = SimdOp::<N>::load(&a);
            let vb = SimdOp::<N>::load(&b);

            assert_eq!(va.msbs(), msbs_ref(&a), "msbs, round {round}");
            assert_eq!(
                (va & vb).to_array(),
                core::array::from_fn::<u64, N, _>(|i| a[i] & b[i])
            );
            assert_eq!(
                (va | vb).to_array(),
                core::array::from_fn::<u64, N, _>(|i| a[i] | b[i])
            );
            assert_eq!((!va).to_array(), a.map(|l| !l));
            let sh = (splitmix64(&mut state) % 64) as u32;
            assert_eq!((va >> sh).to_array(), a.map(|l| l >> sh));

            let expect_eq: [u64; N] =
                core::array::from_fn(|i| if a[i] == b[i] { u64::MAX } else { 0 });
            assert_eq!(va.eq_mask(vb).to_array(), expect_eq);

            // A needle taken from the data must be found at its lane.
            let idx = (splitmix64(&mut state) as usize) % N;
            let hits = va.eq_splat(a[idx]).msbs();
            assert_ne!(hits & (1 << idx), 0, "needle lane must match");
        }

        // Edge patterns for the movemask itself.
        assert_eq!(SimdOp::<N>::splat(u64::MAX).msbs(), if N == 64 { u64::MAX } else { (1 << N) - 1 });
        assert_eq!(SimdOp::<N>::splat(0).msbs(), 0);
        let alternating: [u64; N] =
            core::array::from_fn(|i| if i % 2 == 0 { 1 << 63 } else { 0 });
        assert_eq!(
            SimdOp::<N>::load(&alternating).msbs(),
            (0..N).step_by(2).fold(0u64, |m, i| m | (1 << i))
        );
    }

    #[test]
    fn all_supported_widths() {
        check_one_width::<2>();
        check_one_width::<4>();
        check_one_width::<6>();
        check_one_width::<8>();
        check_one_width::<10>();
        check_one_width::<14>();
        check_one_width::<16>();
        check_one_width::<24>();
        check_one_width::<32>();
        check_one_width::<40>();
        check_one_width::<48>();
        check_one_width::<64>();
    }

    #[test]
    fn splat_and_default() {
        assert_eq!(SimdOp::<8>::splat(7).to_array(), [7u64; 8]);
        assert_eq!(SimdOp::<8>::default().to_array(), [0u64; 8]);
    }

    #[test]
    fn from_slice_reads_prefix() {
        let data: Vec<u64> = (0..10).collect();
        assert_eq!(SimdOp::<4>::from_slice(&data).to_array(), [0, 1, 2, 3]);
    }

    #[test]
    #[should_panic]
    fn from_slice_panics_when_short() {
        let data = [1u64, 2, 3];
        let _ = SimdOp::<4>::from_slice(&data);
    }
}
