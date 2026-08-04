//! Port of the shared key/size codecs (core/oah_base.h): the variable-width
//! size field, the key header + comparison, and `ASCIIStr` — a query key
//! reduced once to the bytes used for hashing/comparison (7-bit packed when
//! worth it).

use super::ascii_pack::{ascii_unpack, binpacked_len};

pub const ENCODING_BIT: u8 = 1 << 7;
pub const BIG_SIZE_BIT: u8 = 1 << 6;
pub const THREE_BYTES_BIT: u8 = 1 << 5;
pub const INLINE_SIZE_MASK: u8 = 0x3F;
pub const LOW_SIZE_MASK: u8 = 0x1F;
pub const LOW_SIZE_BITS: u32 = 5;
pub const INLINE_SIZE_MAX: u32 = INLINE_SIZE_MASK as u32;
pub const ONE_EXTRA_BYTE_MAX: u32 = (1 << 13) - 1;

pub const INLINE_FIELD_SIZE: u32 = 1;
pub const MEDIUM_FIELD_SIZE: u32 = 2;
pub const LARGE_FIELD_SIZE: u32 = 4;

#[inline]
pub fn size_field_size(size: u32) -> u32 {
    if size <= INLINE_SIZE_MAX {
        INLINE_FIELD_SIZE
    } else if size <= ONE_EXTRA_BYTE_MAX {
        MEDIUM_FIELD_SIZE
    } else {
        LARGE_FIELD_SIZE
    }
}

pub fn size_write(size: u32, field_size: u32, dest: &mut [u8]) {
    debug_assert_eq!(field_size, size_field_size(size));
    let control = if field_size == INLINE_FIELD_SIZE {
        size as u8
    } else if field_size == MEDIUM_FIELD_SIZE {
        BIG_SIZE_BIT | (size as u8 & LOW_SIZE_MASK)
    } else {
        BIG_SIZE_BIT | THREE_BYTES_BIT | (size as u8 & LOW_SIZE_MASK)
    };
    dest[0] = control;
    let mut extra = size >> LOW_SIZE_BITS;
    for i in 1..field_size as usize {
        dest[i] = (extra & 0xFF) as u8;
        extra >>= 8;
    }
}

#[inline]
pub fn size_read(src: &[u8]) -> (u32, u32) {
    let control = src[0];
    if control & BIG_SIZE_BIT == 0 {
        return ((control & INLINE_SIZE_MASK) as u32, INLINE_FIELD_SIZE);
    }
    let three_bytes = control & THREE_BYTES_BIT != 0;
    let mut extra = src[1] as u32;
    if three_bytes {
        extra |= (src[2] as u32) << 8;
        extra |= (src[3] as u32) << 16;
    }
    let size = (control & LOW_SIZE_MASK) as u32 | (extra << LOW_SIZE_BITS);
    (size, if three_bytes { LARGE_FIELD_SIZE } else { MEDIUM_FIELD_SIZE })
}

#[derive(Clone, Copy, Debug)]
pub struct KeyHeader {
    pub encoded: bool,
    pub len: u32,          // logical key length
    pub field_size: u32,   // header (control/size) bytes
    pub content_size: u32, // stored content bytes (packed or raw)
}

/// C++ `oah::key::WriteHeader`.
pub fn key_write_header(encoded_bit: u8, len: u32, hdr: &mut [u8]) -> u32 {
    let fs = size_field_size(len);
    size_write(len, fs, hdr);
    hdr[0] |= encoded_bit;
    fs
}

/// C++ `oah::key::ReadHeader`.
#[inline]
pub fn key_read_header(hdr: &[u8]) -> KeyHeader {
    let encoded = hdr[0] & ENCODING_BIT != 0;
    let (size, field_size) = size_read(hdr);
    let content_size = if encoded { binpacked_len(size as usize) as u32 } else { size };
    KeyHeader { encoded, len: size, field_size, content_size }
}

/// C++ `oah::key::Matches`: stored key (header + content) vs query key
/// (stored content bytes + logical length).
#[inline]
pub fn key_matches(h: &KeyHeader, content: &[u8], key_content: &[u8], key_len: u32) -> bool {
    let key_encoded = key_content.len() != key_len as usize;
    if h.encoded != key_encoded || (h.encoded && h.len != key_len) {
        return false;
    }
    h.content_size as usize == key_content.len() && content == key_content
}

pub const ASCII_MIN_LEN: usize = 8;
pub const ASCII_MAX_LEN: usize = 128;
const PACKED_MAX: usize = binpacked_len(ASCII_MAX_LEN);

/// C++ `ASCIIStr`: the query key reduced once to hash/compare bytes. Like the
/// C++ (whose `buf_` is an uninitialized char array), the pack buffer is not
/// zeroed — only the written prefix is ever read.
pub struct AsciiStr<'a> {
    raw: &'a [u8],
    packed_len: usize, // 0 => not packed, content() borrows `raw`
    buf: [core::mem::MaybeUninit<u8>; PACKED_MAX],
}

impl<'a> AsciiStr<'a> {
    #[inline]
    pub fn new(s: &'a [u8]) -> Self {
        let mut this = Self {
            raw: s,
            packed_len: 0,
            buf: [core::mem::MaybeUninit::uninit(); PACKED_MAX],
        };
        if s.len() >= ASCII_MIN_LEN && s.len() <= ASCII_MAX_LEN {
            this.packed_len = super::ascii_pack::ascii_try_pack_uninit(s, &mut this.buf);
        }
        this
    }

    pub fn content(&self) -> &[u8] {
        if self.packed_len != 0 {
            // SAFETY: ascii_try_pack_uninit initialized exactly this prefix.
            unsafe {
                std::slice::from_raw_parts(self.buf.as_ptr().cast::<u8>(), self.packed_len)
            }
        } else {
            self.raw
        }
    }

    #[inline]
    pub fn len(&self) -> u32 {
        self.raw.len() as u32
    }

    #[inline]
    pub fn encoded(&self) -> bool {
        self.packed_len != 0
    }
}

/// C++ `oah::key::Decoded` equivalent: an owned logical key (decoded when the
/// stored form is packed, copied verbatim otherwise).
pub fn decode_key(h: &KeyHeader, content: &[u8]) -> Vec<u8> {
    if h.encoded {
        let mut out = vec![0u8; h.len as usize];
        ascii_unpack(content, h.len as usize, &mut out);
        out
    } else {
        content.to_vec()
    }
}
