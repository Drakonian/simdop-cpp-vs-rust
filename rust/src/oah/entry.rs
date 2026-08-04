//! Port of OAHEntry (core/oah_entry.{h,cc}): a set member stored as a tagged
//! pointer to a `[expiry?, key-header, key-content]` heap blob. The top 12
//! bits of the word cache the ext-hash fingerprint, bit 0 stays clear (it is
//! OAHPtr's vector tag), bit 1 marks the presence of the 4-byte expiry field.
//! Functions take the TaggedPtr value (or `&mut` slot when they modify it),
//! mirroring the C++ accessor-over-slot design without fighting borrowck.

use super::codec::{self, KeyHeader};
use super::mem;

pub type TaggedPtr = u64;

pub const VECTOR_BIT: u64 = 1;
pub const EXPIRY_BIT: u64 = 1 << 1;
pub const EXT_HASH_SHIFT: u32 = 52;
pub const EXT_HASH_SIZE: u32 = 12;
pub const EXT_HASH_MASK: u64 = 0xFFF;
pub const EXT_HASH_SHIFTED_MASK: u64 = EXT_HASH_MASK << EXT_HASH_SHIFT;
pub const LOW_TAG_MASK: u64 = 7;
pub const TAG_MASK: u64 = EXT_HASH_SHIFTED_MASK | LOW_TAG_MASK;

pub const NO_EXPIRY: u32 = u32::MAX;

#[inline]
pub fn raw(tp: TaggedPtr) -> *mut u8 {
    (tp & !TAG_MASK) as *mut u8
}

#[inline]
pub fn is_empty(tp: TaggedPtr) -> bool {
    tp == 0
}

#[inline]
pub fn has_expiry(tp: TaggedPtr) -> bool {
    tp & EXPIRY_BIT != 0
}

#[inline]
fn expiry_size(tp: TaggedPtr) -> usize {
    if has_expiry(tp) { 4 } else { 0 }
}

/// Builds the entry blob storing already-encoded `content` verbatim.
/// C++ `OAHEntry::Create`.
pub fn create(content: &[u8], real_len: u32, expiry: u32) -> TaggedPtr {
    let encoded_bit = if content.len() != real_len as usize { codec::ENCODING_BIT } else { 0 };
    let exp_size = if expiry != NO_EXPIRY { 4 } else { 0 };
    let hdr_size = codec::size_field_size(real_len) as usize;
    let total = exp_size + hdr_size + content.len();

    let blob = mem::alloc_block(total);
    let mut tp = blob as TaggedPtr;
    debug_assert_eq!(tp & TAG_MASK, 0, "heap pointers must leave tag bits free");
    // SAFETY: blob is a fresh allocation of `total` bytes; all writes below
    // stay within it.
    unsafe {
        let mut p = blob;
        if exp_size != 0 {
            tp |= EXPIRY_BIT;
            p.cast::<u32>().write_unaligned(expiry);
            p = p.add(4);
        }
        let hdr = std::slice::from_raw_parts_mut(p, hdr_size);
        codec::key_write_header(encoded_bit, real_len, hdr);
        std::ptr::copy_nonoverlapping(content.as_ptr(), p.add(hdr_size), content.len());
    }
    tp
}

/// Frees the blob. Unlike C++ (where malloc tracks block sizes), the size is
/// recomputed from the blob's own header. C++ `OAHEntry::Destroy`.
pub fn destroy(tp: TaggedPtr) {
    if tp == 0 {
        return;
    }
    let size = alloc_size(tp);
    // SAFETY: `tp` was produced by `create`, whose blob is exactly this size.
    unsafe { mem::free_block(raw(tp), size) };
}

/// The blob allocation size: expiry field + key header + stored content.
/// (C++ returns mi_usable_size; see oah::mem for the accounting difference.)
#[inline]
pub fn alloc_size(tp: TaggedPtr) -> usize {
    let (h, _) = stored_key(tp);
    expiry_size(tp) + h.field_size as usize + h.content_size as usize
}

/// Deserializes the stored key header and returns it with the content bytes.
/// The returned slice aliases the entry blob: it is valid until the entry is
/// destroyed or rebuilt. C++ `OAHEntry::StoredKey`.
#[inline]
pub fn stored_key(tp: TaggedPtr) -> (KeyHeader, &'static [u8]) {
    debug_assert!(tp != 0);
    // SAFETY: the blob layout is [expiry?, header, content]; the control byte
    // determines the header width, so no read strays past the allocation.
    unsafe {
        let hdr_ptr = raw(tp).add(expiry_size(tp));
        let control = *hdr_ptr;
        let fs = if control & codec::BIG_SIZE_BIT == 0 {
            1
        } else if control & codec::THREE_BYTES_BIT != 0 {
            4
        } else {
            2
        };
        let hdr = std::slice::from_raw_parts(hdr_ptr, fs);
        let h = codec::key_read_header(hdr);
        debug_assert_eq!(h.field_size as usize, fs);
        let content =
            std::slice::from_raw_parts(hdr_ptr.add(fs), h.content_size as usize);
        (h, content)
    }
}

/// Stored (possibly packed) content bytes used for hashing.
#[inline]
pub fn key_content(tp: TaggedPtr) -> &'static [u8] {
    stored_key(tp).1
}

/// C++ `OAHEntry::KeyMatches`.
#[inline]
pub fn key_matches(tp: TaggedPtr, content: &[u8], len: u32) -> bool {
    let (h, stored) = stored_key(tp);
    codec::key_matches(&h, stored, content, len)
}

/// The decoded logical key (owned; test/convenience path).
pub fn decode_key(tp: TaggedPtr) -> Vec<u8> {
    let (h, stored) = stored_key(tp);
    codec::decode_key(&h, stored)
}

/// Allocation-free logical key, mirroring C++ `oah::key::Decoded`: raw keys
/// are viewed in place (zero-copy into the entry blob), packed keys are
/// unpacked into bounded inline storage.
pub enum DecodedRef {
    Raw(&'static [u8]),
    Unpacked { buf: [u8; codec::ASCII_MAX_LEN], len: u32 },
}

impl DecodedRef {
    #[inline]
    pub fn view(&self) -> &[u8] {
        match self {
            DecodedRef::Raw(s) => s,
            DecodedRef::Unpacked { buf, len } => &buf[..*len as usize],
        }
    }
}

/// C++ `OAHTable::DecodeKey` without the heap round-trip.
#[inline]
pub fn decode_key_ref(tp: TaggedPtr) -> DecodedRef {
    let (h, stored) = stored_key(tp);
    if h.encoded {
        let mut buf = [0u8; codec::ASCII_MAX_LEN];
        super::ascii_pack::ascii_unpack(stored, h.len as usize, &mut buf);
        DecodedRef::Unpacked { buf, len: h.len }
    } else {
        DecodedRef::Raw(stored)
    }
}

#[inline]
pub fn get_expiry(tp: TaggedPtr) -> u32 {
    if !has_expiry(tp) {
        return NO_EXPIRY;
    }
    // SAFETY: blobs with EXPIRY_BIT start with a 4-byte expiry field.
    unsafe { raw(tp).cast::<u32>().read_unaligned() }
}

#[inline]
pub fn get_hash(tp: TaggedPtr) -> u64 {
    (tp & EXT_HASH_SHIFTED_MASK) >> EXT_HASH_SHIFT
}

pub fn set_ext_hash(slot: &mut TaggedPtr, ext_hash: u64) {
    debug_assert!(*slot != 0);
    *slot = (*slot & !EXT_HASH_SHIFTED_MASK) | (ext_hash << EXT_HASH_SHIFT);
}

/// Fresh-entry fast path (fingerprint bits still zero). C++ `SetShiftedExtHash`.
pub fn set_shifted_ext_hash(slot: &mut TaggedPtr, shifted_ext_hash: u64) {
    debug_assert_eq!(shifted_ext_hash & !EXT_HASH_SHIFTED_MASK, 0);
    *slot |= shifted_ext_hash;
}

/// Rebuilds the blob with a (new) expiry, preserving key and fingerprint.
/// C++ `OAHEntry::Rebuild`.
fn rebuild(slot: &mut TaggedPtr, expiry: u32) {
    let saved_hash = get_hash(*slot);
    let (h, content) = stored_key(*slot);
    let mut rebuilt = create(content, h.len, expiry);
    set_ext_hash(&mut rebuilt, saved_hash);
    destroy(std::mem::replace(slot, rebuilt));
}

/// C++ `OAHEntry::SetExpiry` (absolute seconds).
pub fn set_expiry(slot: &mut TaggedPtr, at_sec: u32) {
    if has_expiry(*slot) {
        // SAFETY: expiry field exists at the blob start.
        unsafe { raw(*slot).cast::<u32>().write_unaligned(at_sec) };
    } else {
        rebuild(slot, at_sec);
    }
}

/// Lazily reaps the entry if expired. C++ `OAHEntry::ExpireIfNeeded`.
pub fn expire_if_needed(slot: &mut TaggedPtr, time_now: u32, set_size: &mut u32, alloc_used: &mut usize) {
    if get_expiry(*slot) <= time_now {
        *alloc_used -= alloc_size(*slot);
        destroy(std::mem::take(slot));
        *set_size -= 1;
    }
}

/// C++ `OAHTable::ExpireIfNeeded(Entry)`: runtime dispatch on the table's
/// expiration_used flag — no-TTL sets run no expiry code at all.
pub fn expire_if_needed_runtime(
    slot: &mut TaggedPtr,
    expiration_used: bool,
    time_now: u32,
    set_size: &mut u32,
    alloc_used: &mut usize,
) {
    if expiration_used && *slot != 0 {
        expire_if_needed(slot, time_now, set_size, alloc_used);
    }
}
