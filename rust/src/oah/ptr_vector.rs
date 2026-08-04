//! Port of PtrVector<TaggedPtr> (core/ptr_vector.h): a growable heap array of
//! tagged pointers addressed through one TaggedPtr control word. Bits 52-62
//! hold the element count (or its log2 when bit 63 is set), bit 0 is the
//! vector tag. Capacity grows by 2 up to 128 then doubles, so sizes stay even
//! for the 2-lane SIMD probe.

use super::entry::{TAG_MASK, TaggedPtr, VECTOR_BIT};
use super::mem;

const SIZE_SHIFT: u32 = 52;
const SIZE_MASK: u64 = 0x7FF;
const LOG_MODE_BIT: u64 = 1 << 63;
const SIZE_FIELD_MASK: u64 = (SIZE_MASK << SIZE_SHIFT) | LOG_MODE_BIT;
const LINEAR_MAX: usize = 128;

pub fn raw(tp: TaggedPtr) -> *mut TaggedPtr {
    (tp & !TAG_MASK) as *mut TaggedPtr
}

pub fn size(tp: TaggedPtr) -> usize {
    let field = ((tp >> SIZE_SHIFT) & SIZE_MASK) as usize;
    if tp & LOG_MODE_BIT != 0 { 1 << field } else { field }
}

pub fn alloc_size(tp: TaggedPtr) -> usize {
    size(tp) * size_of::<TaggedPtr>()
}

fn encode_size(ptr_bits: TaggedPtr, count: usize) -> TaggedPtr {
    let log_mode = count >= LINEAR_MAX;
    debug_assert!(!log_mode || count.is_power_of_two());
    let field = if log_mode { count.trailing_zeros() as u64 } else { count as u64 };
    debug_assert!(field <= SIZE_MASK);
    (ptr_bits & !SIZE_FIELD_MASK)
        | VECTOR_BIT
        | (field << SIZE_SHIFT)
        | if log_mode { LOG_MODE_BIT } else { 0 }
}

/// Allocates a zero-initialized array of `count` cells. C++ `PtrVector::Create`.
pub fn create(count: usize) -> TaggedPtr {
    let p = mem::alloc_block(count * size_of::<TaggedPtr>());
    encode_size(p as TaggedPtr, count)
}

/// Frees the array itself (cells are the caller's responsibility, as in C++
/// where TaggedPtr is trivially destructible). C++ `PtrVector::Destroy`.
pub fn destroy(tp: TaggedPtr) {
    let r = raw(tp);
    if r.is_null() {
        return;
    }
    // SAFETY: `tp` came from create/reallocate with exactly this size.
    unsafe { mem::free_block(r.cast(), alloc_size(tp)) };
}

/// SAFETY contract: `idx < size(tp)`.
pub fn get(tp: TaggedPtr, idx: usize) -> TaggedPtr {
    debug_assert!(idx < size(tp));
    unsafe { *raw(tp).add(idx) }
}

pub fn set(tp: TaggedPtr, idx: usize, value: TaggedPtr) {
    debug_assert!(idx < size(tp));
    unsafe { *raw(tp).add(idx) = value };
}

/// A read-only view of the cells. Valid until the vector is grown or destroyed.
pub fn cells(tp: TaggedPtr) -> &'static [TaggedPtr] {
    // SAFETY: the allocation holds exactly size(tp) cells.
    unsafe { std::slice::from_raw_parts(raw(tp), size(tp)) }
}

/// A mutable view of the cells. Valid until the vector is grown or destroyed;
/// callers must not hold two overlapping views across mutations.
pub fn cells_mut(tp: TaggedPtr) -> &'static mut [TaggedPtr] {
    // SAFETY: the allocation holds exactly size(tp) cells.
    unsafe { std::slice::from_raw_parts_mut(raw(tp), size(tp)) }
}

/// True when every cell is empty (or the slot itself is 0).
pub fn is_empty(tp: TaggedPtr) -> bool {
    if tp == 0 {
        return true;
    }
    cells_mut(tp).iter().all(|&c| c == 0)
}

/// Grow-by-2-then-double reallocation. Updates the slot in place and returns
/// nothing; the caller tracks allocation deltas via `alloc_size`.
/// C++ `PtrVector::Grow`.
pub fn grow(slot: &mut TaggedPtr) {
    let cur = size(*slot);
    let new_count = if cur < LINEAR_MAX { cur + 2 } else { cur * 2 };
    reallocate(slot, new_count);
}

/// Defragments into a fresh same-size buffer. C++ `PtrVector::Realloc`.
pub fn realloc(slot: &mut TaggedPtr) {
    reallocate(slot, size(*slot));
}

fn reallocate(slot: &mut TaggedPtr, new_count: usize) {
    let new_tp = create(new_count);
    let keep = size(*slot).min(new_count);
    // SAFETY: both allocations hold at least `keep` cells.
    unsafe { std::ptr::copy_nonoverlapping(raw(*slot), raw(new_tp), keep) };
    destroy(std::mem::replace(slot, new_tp));
}
