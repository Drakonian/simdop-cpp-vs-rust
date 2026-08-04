//! Port of the 7-bit ASCII packing codec (core/detail/bitpacking.cc scalar
//! paths). Byte-identical output to the C++: 8 ASCII bytes pack to 7 (each
//! byte contributes its low 7 bits, assembled little-endian), a tail of < 8
//! bytes stays verbatim.

/// Maps an ASCII length to its 7-bit packed length.
pub const fn binpacked_len(ascii_len: usize) -> usize {
    (ascii_len * 7 + 7) / 8
}

/// Fused validate + pack (C++ `ascii_try_pack`): returns the packed length,
/// or 0 if any byte has its high bit set. `bin` must hold
/// `binpacked_len(ascii.len())` bytes and is scratch even on failure. The
/// uninit-destination form mirrors the C++ packing into an uninitialized
/// stack buffer (ASCIIStr::buf_): only the returned prefix is written.
#[inline]
pub fn ascii_try_pack_uninit(ascii: &[u8], bin: &mut [core::mem::MaybeUninit<u8>]) -> usize {
    let mut hi: u8 = 0;
    let mut out = 0usize;
    let mut i = 0usize;

    while i + 8 <= ascii.len() {
        let mut val: u64 = 0;
        for j in 0..8 {
            hi |= ascii[i + j];
            val |= ((ascii[i + j] & 0x7F) as u64) << (7 * j);
        }
        for j in 0..7 {
            bin[out + j].write((val >> (8 * j)) as u8);
        }
        out += 7;
        i += 8;
    }
    while i < ascii.len() {
        hi |= ascii[i];
        bin[out].write(ascii[i]);
        out += 1;
        i += 1;
    }

    if hi & 0x80 != 0 { 0 } else { out }
}

pub fn ascii_try_pack(ascii: &[u8], bin: &mut [u8]) -> usize {
    // SAFETY: [u8] and [MaybeUninit<u8>] have identical layout; writing
    // through MaybeUninit to already-initialized bytes is fine.
    let uninit = unsafe {
        std::slice::from_raw_parts_mut(bin.as_mut_ptr().cast::<core::mem::MaybeUninit<u8>>(), bin.len())
    };
    ascii_try_pack_uninit(ascii, uninit)
}

/// Inverse of the packer (C++ `ascii_unpack`).
#[inline]
pub fn ascii_unpack(bin: &[u8], ascii_len: usize, ascii: &mut [u8]) {
    const KM: u8 = 0x7F;
    let mut p: u8 = 0;
    let mut src = 0usize;
    let mut dst = 0usize;
    let mut remaining = ascii_len;

    while remaining >= 8 {
        for i in 0..7u32 {
            let s = bin[src];
            // Widen like C++'s int promotion: p >> 8 (the i == 0 case) is 0,
            // with no per-byte branch.
            ascii[dst] = ((p as u32 >> (8 - i)) as u8) | ((s << i) & KM);
            p = s;
            src += 1;
            dst += 1;
        }
        remaining -= 8;
        ascii[dst] = p >> 1;
        dst += 1;
    }
    for _ in 0..remaining {
        ascii[dst] = bin[src];
        src += 1;
        dst += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_roundtrip() {
        let mut state = 0x1234_5678u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 33) as u8 & 0x7F
        };
        for len in 0..200usize {
            let ascii: Vec<u8> = (0..len).map(|_| next()).collect();
            let mut bin = vec![0u8; binpacked_len(len)];
            let packed = ascii_try_pack(&ascii, &mut bin);
            assert_eq!(packed, binpacked_len(len), "len {len}");
            let mut out = vec![0u8; len];
            ascii_unpack(&bin, len, &mut out);
            assert_eq!(out, ascii, "len {len}");
        }
    }

    #[test]
    fn non_ascii_rejected() {
        let mut bin = [0u8; 16];
        assert_eq!(ascii_try_pack(b"hello\x80world", &mut bin), 0);
        assert_ne!(ascii_try_pack(b"helloworld", &mut bin), 0);
    }
}
