//! Thread-local allocation accounting — the Rust analog of dragonfly's
//! `zmalloc_used_memory_tl`. One deliberate difference: the C++ counts
//! mimalloc *usable* sizes (requested size rounded up to the allocator's size
//! class), while here we count exact requested sizes. The leak invariant
//! (counter back to 0 when everything is freed) holds identically; absolute
//! byte totals differ by the allocator's rounding.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::Cell;

thread_local! {
    static USED: Cell<isize> = const { Cell::new(0) };
}

pub fn used_memory() -> isize {
    USED.with(|u| u.get())
}

// Entry blobs are addressed through tagged pointers whose low 3 bits carry
// flags, so every allocation must be at least 8-aligned.
const ALIGN: usize = 8;

fn layout(size: usize) -> Layout {
    Layout::from_size_align(size.max(1), ALIGN).unwrap()
}

pub fn alloc_block(size: usize) -> *mut u8 {
    let p = unsafe { alloc_zeroed(layout(size)) };
    assert!(!p.is_null(), "allocation failed ({size} bytes)");
    USED.with(|u| u.set(u.get() + size as isize));
    p
}

/// SAFETY contract: `ptr` must come from `alloc_block(size)` with this size.
pub unsafe fn free_block(ptr: *mut u8, size: usize) {
    unsafe { dealloc(ptr, layout(size)) };
    USED.with(|u| u.set(u.get() - size as isize));
}
