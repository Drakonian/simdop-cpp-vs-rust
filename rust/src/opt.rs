//! Optimized re-implementation of [`crate::SimdOp`] — the "third realization".
//!
//! Same idea, same semantics, same `[u64; N]` layout (exactly 8 bytes per
//! lane) and the same public API; every method is a drop-in replacement for
//! the baseline and must produce identical results (the tests cross-check
//! every operation against the baseline type).
//!
//! Two things change, both learned from measuring the baseline:
//!
//! - **The compare is explicit AVX2** (`vpcmpeqq` per 256-bit group) instead
//!   of auto-vectorized array code. Semantically identical, but the array
//!   form reaches LLVM's inliner as ~N scalar operations, and at N=64 that
//!   cost estimate stops inlining: the benchmark showed a literal `call` to
//!   `eq_splat` in the hot loop, returning its 512-byte mask through the
//!   stack — a 2× slowdown against clang. (GCC vector extensions don't hit
//!   this because a whole-vector compare is a single IR operation, which is
//!   why clang-compiled C++ inlined fine.) Small intrinsic IR plus
//!   `#[inline(always)]` on the hot methods removes the cliff.
//! - **`msbs()` keeps the baseline's shape** — one `vmovmskpd` per group,
//!   linear shift/or fold. Two "smarter" variants measured worse: hand-written
//!   saturating-pack fusion (LLVM re-canonicalizes it with `vpmaxsd`/`vpminsd`
//!   clamps it cannot prove redundant) and pairwise `a | (b << 4)` combining
//!   (LLVM fuses every pair into its pack+`vpermq`+`vmovmskps` pattern, which
//!   funnels all groups through the single shuffle port; its own mixed
//!   lowering of the plain chain balances ports better and wins at N=16/32).

use core::array;
use core::ops::{BitAnd, BitOr, Not, Shr};

/// `N` lanes of `u64`, exactly `8 * N` bytes. See [`crate::SimdOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct SimdOp<const N: usize> {
    lanes: [u64; N],
}

impl<const N: usize> SimdOp<N> {
    pub const LANES: usize = N;

    const VALID: () = assert!(
        N >= 2 && N <= 64 && N % 2 == 0,
        "N must be an even lane count in [2, 64]"
    );

    #[inline(always)]
    #[must_use]
    pub const fn splat(value: u64) -> Self {
        const { Self::VALID };
        Self { lanes: [value; N] }
    }

    #[inline(always)]
    #[must_use]
    pub const fn load(lanes: &[u64; N]) -> Self {
        const { Self::VALID };
        Self { lanes: *lanes }
    }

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

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    #[must_use]
    pub fn eq_mask(self, other: Self) -> Self {
        use core::arch::x86_64::{
            _mm_cmpeq_epi64, _mm_loadu_si128, _mm_storeu_si128, _mm256_cmpeq_epi64,
            _mm256_loadu_si256, _mm256_storeu_si256,
        };
        let a = self.lanes.as_ptr();
        let b = other.lanes.as_ptr();
        let mut out = [0u64; N];
        let o = out.as_mut_ptr();
        let mut i = 0;
        while i + 4 <= N {
            // SAFETY: lanes [i, i+4) are in bounds in all three arrays, loadu/
            // storeu allow any alignment, and the cfg gate guarantees AVX2.
            unsafe {
                let m = _mm256_cmpeq_epi64(
                    _mm256_loadu_si256(a.add(i).cast()),
                    _mm256_loadu_si256(b.add(i).cast()),
                );
                _mm256_storeu_si256(o.add(i).cast(), m);
            }
            i += 4;
        }
        if i < N {
            // SAFETY: N is even so exactly lanes [i, i+2) remain in bounds.
            unsafe {
                let m = _mm_cmpeq_epi64(
                    _mm_loadu_si128(a.add(i).cast()),
                    _mm_loadu_si128(b.add(i).cast()),
                );
                _mm_storeu_si128(o.add(i).cast(), m);
            }
        }
        Self { lanes: out }
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    #[inline(always)]
    #[must_use]
    pub fn eq_mask(self, other: Self) -> Self {
        Self {
            lanes: array::from_fn(|i| if self.lanes[i] == other.lanes[i] { u64::MAX } else { 0 }),
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn eq_splat(self, value: u64) -> Self {
        self.eq_mask(Self::splat(value))
    }

    /// Packs each lane's bit 63 into a bitmask, LSB = lane 0 — identical
    /// result to [`crate::SimdOp::msbs`].
    #[inline(always)]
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
    #[inline(always)]
    fn msbs_avx2(&self) -> u64 {
        use core::arch::x86_64::{
            _mm_castsi128_pd, _mm_loadu_si128, _mm_movemask_pd, _mm256_castsi256_pd,
            _mm256_loadu_si256, _mm256_movemask_pd,
        };
        let ptr = self.lanes.as_ptr();
        let mut bits = 0u64;
        let mut i = 0;
        while i + 4 <= N {
            // Same shape as the baseline on purpose: LLVM's own lowering of
            // this plain chain mixes movemask (port 0) with pack fusion
            // (shuffle port) better than any uniform hand-written strategy
            // we measured (see the module docs).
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

    // NEON and scalar paths are unchanged from the baseline; the inlining
    // problem this module fixes is specific to the AVX2 widths.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn msbs_neon(&self) -> u64 {
        use core::arch::aarch64::{vget_lane_u64, vld1q_u64, vreinterpret_u64_u32, vshrn_n_u64};
        let ptr = self.lanes.as_ptr();
        let mut bits = 0u64;
        let mut i = 0;
        while i < N {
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
    use crate::SimdOp as Baseline;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn random_lanes<const N: usize>(state: &mut u64) -> [u64; N] {
        core::array::from_fn(|_| splitmix64(state))
    }

    /// Every operation must agree exactly with the baseline implementation.
    fn check_against_baseline<const N: usize>() {
        assert_eq!(size_of::<SimdOp<N>>(), N * 8, "must be exactly 8 bytes per lane");

        let mut state = 0xC0FF_EE00_u64 ^ (N as u64);
        for round in 0..200 {
            let a: [u64; N] = random_lanes(&mut state);
            let b: [u64; N] = random_lanes(&mut state);
            let (oa, ob) = (SimdOp::<N>::load(&a), SimdOp::<N>::load(&b));
            let (ba, bb) = (Baseline::<N>::load(&a), Baseline::<N>::load(&b));

            assert_eq!(oa.msbs(), ba.msbs(), "msbs, round {round}");
            assert_eq!((oa & ob).to_array(), (ba & bb).to_array());
            assert_eq!((oa | ob).to_array(), (ba | bb).to_array());
            assert_eq!((!oa).to_array(), (!ba).to_array());
            let sh = (splitmix64(&mut state) % 64) as u32;
            assert_eq!((oa >> sh).to_array(), (ba >> sh).to_array());
            assert_eq!(oa.eq_mask(ob).to_array(), ba.eq_mask(bb).to_array());
            assert_eq!(oa.eq_splat(b[0]).msbs(), ba.eq_splat(b[0]).msbs());

            let idx = (splitmix64(&mut state) as usize) % N;
            assert_ne!(oa.eq_splat(a[idx]).msbs() & (1 << idx), 0, "needle lane must match");
        }

        // Edge patterns for the movemask itself.
        assert_eq!(
            SimdOp::<N>::splat(u64::MAX).msbs(),
            if N == 64 { u64::MAX } else { (1 << N) - 1 }
        );
        assert_eq!(SimdOp::<N>::splat(0).msbs(), 0);
        let alternating: [u64; N] =
            core::array::from_fn(|i| if i % 2 == 0 { 1 << 63 } else { 0 });
        assert_eq!(
            SimdOp::<N>::load(&alternating).msbs(),
            Baseline::<N>::load(&alternating).msbs()
        );
    }

    #[test]
    fn matches_baseline_at_all_widths() {
        check_against_baseline::<2>();
        check_against_baseline::<4>();
        check_against_baseline::<6>();
        check_against_baseline::<8>();
        check_against_baseline::<10>();
        check_against_baseline::<14>();
        check_against_baseline::<16>();
        check_against_baseline::<24>();
        check_against_baseline::<32>();
        check_against_baseline::<40>();
        check_against_baseline::<48>();
        check_against_baseline::<64>();
    }
}
