//! Port of OAHTable/OAHSet (core/oah_table.h, core/oah_set.{h,cc}) plus the
//! OAHPtr slot logic (core/oah_ptr.h): an open-addressing hash set of string
//! members. Entries live in a flat array of TaggedPtr buckets; each bucket
//! holds either a single entry or a PtrVector collision chain (bit 0 tags
//! vectors). Lookups probe a 16-slot SIMD window around the home bucket and
//! spill overflow into the window's extension-point vector.
//!
//! Structure and naming follow the C++ closely so the two sides can be
//! diffed; the SIMD probes reuse this crate's `SimdOp` (the same type the
//! C++ uses), and hashing/packing are bit-exact ports, so bucket placement,
//! fingerprints and scan cursors match the C++ table exactly.

use crate::SimdOp;

use super::codec::AsciiStr;
use super::entry::{self, TaggedPtr};
use super::ptr_vector;
use super::rapidhash::table_hash;

pub const SHIFT_LOG: u32 = 4;
pub const DISPLACEMENT_SIZE: u32 = 1 << SHIFT_LOG; // 16
pub const OVERLOAD_FACTOR: u32 = 2;
pub const MIN_BUCKET_COUNT: usize = 2;
const ENTRY_LANE_STEP: usize = 4; // 4 x u64 = one AVX2 register
const VECTOR_LANE_STEP: usize = 2; // SSE pair for extension vectors

pub const NO_TTL: u32 = u32::MAX;

type EntryWide = SimdOp<ENTRY_LANE_STEP>;
type VectorWide = SimdOp<VECTOR_LANE_STEP>;

#[inline]
fn prefetch_read(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: prefetch is a hint; any address is allowed.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T2 }>(ptr.cast())
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Result of a SIMD probe over consecutive lanes (C++ `LaneMasks`).
#[derive(Clone, Copy, Default)]
struct LaneMasks {
    candidates: u32,
    empties: u32,
}

pub struct OahSet {
    entries: Vec<TaggedPtr>,
    capacity_log: u32,
    size: u32,
    time_now: u32,
    expiration_used: bool,
    obj_alloc_used: usize,
    ptr_vectors_alloc_used: usize,
}

/// Position of a found entry: its bucket and, for vector cells, the position
/// inside the collision array (C++ iterator's (bucket, pos)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    pub bucket: u32,
    pub pos: u32,
}

impl Default for OahSet {
    fn default() -> Self {
        Self::new()
    }
}

impl OahSet {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            capacity_log: 0,
            size: 0,
            time_now: 0,
            expiration_used: false,
            obj_alloc_used: 0,
            ptr_vectors_alloc_used: 0,
        }
    }

    // ---- sizes / bookkeeping (C++ names in comments) ----

    pub fn upper_bound_size(&self) -> usize {
        self.size as usize // UpperBoundSize
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0 // Empty
    }

    pub fn bucket_count(&self) -> u32 {
        if self.entries.is_empty() { 0 } else { 1 << self.capacity_log } // BucketCount
    }

    pub fn capacity(&self) -> u32 {
        (1 << self.capacity_log) + DISPLACEMENT_SIZE - 1 // Capacity
    }

    pub fn set_time(&mut self, val: u32) {
        self.time_now = val;
    }

    pub fn time_now(&self) -> u32 {
        self.time_now
    }

    pub fn obj_malloc_used(&self) -> usize {
        self.obj_alloc_used // ObjMallocUsed
    }

    pub fn set_malloc_used(&self) -> usize {
        self.entries.capacity() * size_of::<TaggedPtr>() + self.ptr_vectors_alloc_used // SetMallocUsed
    }

    pub fn expiration_used(&self) -> bool {
        self.expiration_used // ExpirationUsed
    }

    /// C++ `SizeSlow`: reaps every expired entry first.
    pub fn size_slow(&mut self) -> usize {
        if self.expiration_used {
            self.collect_expired();
        }
        self.size as usize
    }

    // ---- hashing helpers ----

    fn bucket_id(hash: u64, capacity_log: u32) -> u32 {
        (hash >> (64 - capacity_log)) as u32
    }

    fn calc_ext_hash(hash: u64, capacity_log: u32) -> u64 {
        let start_hash_bit = capacity_log.saturating_sub(SHIFT_LOG);
        let ext_hash_shift = 64 - start_hash_bit - entry::EXT_HASH_SIZE;
        let h = (hash >> ext_hash_shift) & entry::EXT_HASH_MASK;
        // All-zero fingerprints remap to 1 so empty slots never match.
        if h != 0 { h } else { 1 }
    }

    fn extension_point(bid: u32) -> u32 {
        bid | (DISPLACEMENT_SIZE - 1) // GetExtensionPoint
    }

    fn entry_ttl(&self, ttl_sec: u32) -> u32 {
        if ttl_sec == NO_TTL { ttl_sec } else { self.time_now + ttl_sec } // EntryTTL
    }

    // ---- OAHPtr-level slot helpers (C++ core/oah_ptr.h) ----

    fn slot_is_vector(tp: TaggedPtr) -> bool {
        tp & entry::VECTOR_BIT != 0
    }

    /// 0 if empty, 1 for a single entry, else the vector capacity.
    fn slot_elements_num(tp: TaggedPtr) -> usize {
        if tp == 0 {
            0
        } else if !Self::slot_is_vector(tp) {
            1
        } else {
            ptr_vector::size(tp)
        }
    }

    /// Entry at `pos`: the slot itself for singles, else a vector cell.
    fn slot_entry_at(tp: TaggedPtr, pos: usize) -> TaggedPtr {
        if !Self::slot_is_vector(tp) {
            debug_assert_eq!(pos, 0);
            tp
        } else {
            ptr_vector::get(tp, pos)
        }
    }

    /// Inserts an owned entry, promoting to / growing a vector as needed.
    /// Returns the added vector allocation size. C++ `OAHPtr::Insert`.
    fn slot_insert(slot: &mut TaggedPtr, tagged: TaggedPtr) -> usize {
        if *slot == 0 {
            *slot = tagged;
            return 0;
        }
        Self::slot_insert_non_empty(slot, tagged)
    }

    /// C++ `OAHPtr::InsertNonEmpty`.
    fn slot_insert_non_empty(slot: &mut TaggedPtr, tagged: TaggedPtr) -> usize {
        debug_assert!(*slot != 0);
        if !Self::slot_is_vector(*slot) {
            let arr = ptr_vector::create(2);
            ptr_vector::set(arr, 0, *slot);
            ptr_vector::set(arr, 1, tagged);
            *slot = arr;
            return ptr_vector::alloc_size(arr);
        }
        let cells = ptr_vector::cells_mut(*slot);
        for cell in cells.iter_mut() {
            if *cell == 0 {
                *cell = tagged;
                return 0;
            }
        }
        let prev_alloc = ptr_vector::alloc_size(*slot);
        let pos = ptr_vector::size(*slot);
        ptr_vector::grow(slot);
        ptr_vector::set(*slot, pos, tagged);
        ptr_vector::alloc_size(*slot) - prev_alloc
    }

    /// Moves out the entry at `pos`, leaving the cell empty. C++ `OAHPtr::Remove`.
    fn slot_remove(slot: &mut TaggedPtr, pos: usize) -> TaggedPtr {
        if *slot == 0 {
            debug_assert_eq!(pos, 0);
            return 0;
        }
        if !Self::slot_is_vector(*slot) {
            debug_assert_eq!(pos, 0);
            return std::mem::take(slot);
        }
        let tp = ptr_vector::get(*slot, pos);
        ptr_vector::set(*slot, pos, 0);
        tp
    }

    /// Frees the entry blob or collision vector and zeroes the slot.
    /// C++ `OAHPtr::Clear`.
    fn slot_clear(slot: &mut TaggedPtr) {
        if *slot == 0 {
            return;
        }
        if Self::slot_is_vector(*slot) {
            for &cell in ptr_vector::cells(*slot).iter() {
                entry::destroy(cell);
            }
            ptr_vector::destroy(std::mem::take(slot));
        } else {
            entry::destroy(std::mem::take(slot));
        }
    }

    /// Replaces the slot's contents with a single entry, freeing the old
    /// contents. C++ `OAHPtr::Assign`.
    fn slot_assign(slot: &mut TaggedPtr, tagged: TaggedPtr) {
        Self::slot_clear(slot);
        *slot = tagged;
    }

    // ---- SIMD probing ----

    /// The N-lane group starting at `idx`, without a bounds check on the hot
    /// path — mirroring the C++ raw-pointer loads. The table invariant
    /// (entries.len() == BucketCount + kDisplacementSize - 1) keeps every
    /// probe-window group in bounds for any valid bucket id.
    #[inline]
    fn group<const N: usize>(&self, idx: usize) -> &[u64; N] {
        debug_assert!(idx + N <= self.entries.len());
        // SAFETY: invariant above; N consecutive u64 starting at idx exist.
        unsafe { &*(self.entries.as_ptr().add(idx) as *const [u64; N]) }
    }

    /// Vectorized fingerprint probe over N consecutive lanes (C++ `ProbeLanes`).
    fn probe_lanes<const N: usize>(base: &[u64; N], shifted_ext_hash: u64) -> LaneMasks {
        debug_assert!(shifted_ext_hash != 0);
        let v = SimdOp::<N>::load(base);
        // Cover the vector bit so vector slots never match; ext-hash is never
        // 0, so empty lanes can't match either.
        let stored = v & SimdOp::<N>::splat(entry::EXT_HASH_SHIFTED_MASK | entry::VECTOR_BIT);
        LaneMasks {
            candidates: stored.eq_splat(shifted_ext_hash).msbs() as u32,
            empties: v.eq_splat(0).msbs() as u32,
        }
    }

    /// Combined candidate/empty masks over the 16-slot window (C++
    /// `ProbeWindowShifted`; lane i -> bit i).
    fn probe_window_shifted(&self, bid: u32, shifted_ext_hash: u64) -> LaneMasks {
        let mut w = LaneMasks::default();
        let base = bid as usize;
        let mut off = 0;
        while off < DISPLACEMENT_SIZE as usize {
            let m = Self::probe_lanes::<ENTRY_LANE_STEP>(self.group(base + off), shifted_ext_hash);
            w.candidates |= m.candidates << off;
            w.empties |= m.empties << off;
            off += ENTRY_LANE_STEP;
        }
        w
    }

    /// First empty slot in the window, or the extension point if full.
    /// C++ `FindEmptyAround`.
    fn find_empty_around(&self, bid: u32) -> u32 {
        let base = bid as usize;
        let mut off = 0;
        while off < DISPLACEMENT_SIZE as usize {
            let data = EntryWide::load(self.group(base + off));
            let empties = data.eq_splat(0).msbs() as u32;
            if empties != 0 {
                return bid + off as u32 + empties.trailing_zeros();
            }
            off += ENTRY_LANE_STEP;
        }
        let ext = Self::extension_point(bid);
        debug_assert!((ext as usize) < self.entries.len());
        ext
    }

    /// Searches the extension-point vector for the query key. Returns the
    /// vector position of the matched cell. C++ `ProbeExtensionVector`.
    fn probe_extension_vector(
        &self,
        ext_bid: u32,
        content: &[u8],
        len: u32,
        ext_hash: u64,
    ) -> Option<u32> {
        let vec_tp = self.entries[ext_bid as usize];
        let cells = ptr_vector::cells(vec_tp);
        debug_assert!(cells.len() >= VECTOR_LANE_STEP);
        debug_assert_eq!(cells.len() % VECTOR_LANE_STEP, 0);

        let shifted = ext_hash << entry::EXT_HASH_SHIFT;
        let mut base = 0;
        while base < cells.len() {
            // SAFETY: vector sizes are even (PtrVector::Grow), so a full
            // 2-lane group exists at every even base.
            let pair = unsafe { &*(cells.as_ptr().add(base) as *const [u64; VECTOR_LANE_STEP]) };
            let mut cand = Self::probe_lanes::<VECTOR_LANE_STEP>(pair, shifted).candidates;
            while cand != 0 {
                let j = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                if entry::key_matches(cells[base + j], content, len) {
                    return Some((base + j) as u32);
                }
            }
            base += VECTOR_LANE_STEP;
        }
        None
    }

    // ---- growth / rehash ----

    /// C++ `Reserve`.
    pub fn reserve(&mut self, sz: usize) {
        self.grow_capacity(sz.div_ceil(OVERLOAD_FACTOR as usize));
    }

    fn try_grow(&mut self) {
        if self.size as usize >= self.entries.len() * OVERLOAD_FACTOR as usize {
            let target = (self.size as usize + 1).div_ceil(OVERLOAD_FACTOR as usize);
            self.grow_capacity(target);
        }
    }

    /// C++ `GrowCapacity`.
    fn grow_capacity(&mut self, bucket_capacity: usize) {
        let bucket_capacity = bucket_capacity.max(MIN_BUCKET_COUNT).next_power_of_two();
        if bucket_capacity > self.entries.len() {
            self.capacity_log = bucket_capacity.trailing_zeros();
            let prev_size = self.entries.len();
            self.entries.resize(self.capacity() as usize, 0);
            self.rehash(prev_size);
        }
        debug_assert!(self.entries.len() >= DISPLACEMENT_SIZE as usize);
    }

    /// C++ `Rehash`: redistribute high-to-low, with the first
    /// `2*kDisplacementSize - 1` slots detached first to avoid re-processing.
    fn rehash(&mut self, prev_size: usize) {
        if prev_size == 0 {
            return;
        }
        const MIX_SIZE: usize = (2 << SHIFT_LOG) - 1;
        let mut old_buckets = [0 as TaggedPtr; MIX_SIZE];
        let mix_size = prev_size.min(MIX_SIZE);
        for i in 0..mix_size {
            old_buckets[i] = std::mem::take(&mut self.entries[i]);
        }

        let mut bucket_id = prev_size - 1;
        while bucket_id >= mix_size {
            let slot = std::mem::take(&mut self.entries[bucket_id]);
            self.redistribute_bucket(slot);
            bucket_id -= 1;
        }

        for slot in old_buckets.iter_mut().take(mix_size) {
            self.redistribute_bucket(std::mem::take(slot));
        }
    }

    /// C++ `RedistributeBucket`: re-inserts every entry of `slot`'s bucket.
    fn redistribute_bucket(&mut self, mut slot: TaggedPtr) {
        let size = Self::slot_elements_num(slot);
        for pos in 0..size {
            if Self::slot_entry_at(slot, pos) != 0 {
                let (tagged, home) = self.rehash_entry(Self::slot_remove(&mut slot, pos));
                let new_bucket = self.find_empty_around(home);
                self.ptr_vectors_alloc_used +=
                    Self::slot_insert(&mut self.entries[new_bucket as usize], tagged);
            }
        }
        if Self::slot_is_vector(slot) {
            self.ptr_vectors_alloc_used -= ptr_vector::alloc_size(slot);
        }
        Self::slot_clear(&mut slot);
    }

    /// Recomputes an entry's hash, refreshes its stored fingerprint, and
    /// returns the updated word plus its new home bucket. C++ `RehashEntry`.
    fn rehash_entry(&self, mut tagged: TaggedPtr) -> (TaggedPtr, u32) {
        let hash = table_hash(entry::key_content(tagged));
        entry::set_ext_hash(&mut tagged, Self::calc_ext_hash(hash, self.capacity_log));
        (tagged, Self::bucket_id(hash, self.capacity_log))
    }

    // ---- adding ----

    /// C++ `OAHSet::Add`.
    #[inline]
    pub fn add(&mut self, s: &[u8]) -> bool {
        self.add_with_ttl(s, NO_TTL)
    }

    #[inline]
    pub fn add_with_ttl(&mut self, s: &[u8], ttl_sec: u32) -> bool {
        let key = AsciiStr::new(s);
        self.add_impl(key.content(), key.len(), ttl_sec)
    }

    /// C++ `OAHSet::AddMany` (keepttl semantics included).
    pub fn add_many(&mut self, keys: &[&[u8]], ttl_sec: u32, keepttl: bool) -> u32 {
        self.reserve(keys.len());
        let mut res = 0;
        let has_ttl = ttl_sec != NO_TTL;
        for s in keys {
            let key = AsciiStr::new(s);
            if self.add_impl(key.content(), key.len(), ttl_sec) {
                res += 1;
            } else if has_ttl && !keepttl {
                if let Some(found) = self.find_encoded(key.content(), key.len()) {
                    self.set_expiry_at(found, ttl_sec);
                }
            }
        }
        res
    }

    /// C++ iterator::SetExpiryTime.
    fn set_expiry_at(&mut self, found: Found, ttl_sec: u32) {
        let ttl_abs = self.entry_ttl(ttl_sec);
        let bucket_tp = self.entries[found.bucket as usize];
        if !Self::slot_is_vector(bucket_tp) {
            let old = entry::alloc_size(bucket_tp);
            entry::set_expiry(&mut self.entries[found.bucket as usize], ttl_abs);
            let new_tp = self.entries[found.bucket as usize];
            self.obj_alloc_used = self.obj_alloc_used - old + entry::alloc_size(new_tp);
        } else {
            let cells = ptr_vector::cells_mut(bucket_tp);
            let old = entry::alloc_size(cells[found.pos as usize]);
            entry::set_expiry(&mut cells[found.pos as usize], ttl_abs);
            self.obj_alloc_used =
                self.obj_alloc_used - old + entry::alloc_size(cells[found.pos as usize]);
        }
        self.expiration_used = true;
    }

    /// C++ `OAHSet::AddImpl` — the set's hot insertion path.
    #[inline]
    fn add_impl(&mut self, content: &[u8], len: u32, ttl_sec: u32) -> bool {
        self.try_grow();
        debug_assert!(self.capacity() >= DISPLACEMENT_SIZE);

        let hash = table_hash(content);
        let bucket_id = Self::bucket_id(hash, self.capacity_log);
        prefetch_read(self.entries[bucket_id as usize..].as_ptr().cast());

        let ext_hash = Self::calc_ext_hash(hash, self.capacity_log);
        let shifted_ext_hash = ext_hash << entry::EXT_HASH_SHIFT;

        let mut entry_tagged = entry::create(content, len, self.entry_ttl(ttl_sec));
        entry::set_shifted_ext_hash(&mut entry_tagged, shifted_ext_hash);
        if ttl_sec != NO_TTL {
            self.expiration_used = true;
        }
        let entry_alloc_size = entry::alloc_size(entry_tagged);

        let ext_bid = Self::extension_point(bucket_id);
        prefetch_read(entry::raw(self.entries[ext_bid as usize]).cast_const());

        let masks = self.probe_window_shifted(bucket_id, shifted_ext_hash);

        // Locate a duplicate: window candidates first, then the ext vector.
        let mut matched: Option<Found> = None;
        let mut cand_bits = masks.candidates;
        while cand_bits != 0 {
            let idx = bucket_id + cand_bits.trailing_zeros();
            cand_bits &= cand_bits - 1;
            if entry::key_matches(self.entries[idx as usize], content, len) {
                matched = Some(Found { bucket: idx, pos: 0 });
                break;
            }
        }
        if matched.is_none() && Self::slot_is_vector(self.entries[ext_bid as usize]) {
            if let Some(pos) = self.probe_extension_vector(ext_bid, content, len, ext_hash) {
                matched = Some(Found { bucket: ext_bid, pos });
            }
        }

        if let Some(found) = matched {
            // Reap an already-expired duplicate so its cell can be reused.
            let dup_slot = self.slot_cell_mut(found);
            entry::expire_if_needed_runtime(
                dup_slot,
                self.expiration_used,
                self.time_now,
                &mut self.size,
                &mut self.obj_alloc_used,
            );
            let dup_slot = self.slot_cell_mut(found);
            if *dup_slot != 0 {
                entry::destroy(entry_tagged); // live duplicate
                return false;
            }
            self.obj_alloc_used += entry_alloc_size;
            self.size += 1;
            *self.slot_cell_mut(found) = entry_tagged;
            return true;
        }

        self.obj_alloc_used += entry_alloc_size;
        self.size += 1;
        if masks.empties != 0 {
            let idx = (bucket_id + masks.empties.trailing_zeros()) as usize;
            Self::slot_assign(&mut self.entries[idx], entry_tagged);
        } else {
            self.ptr_vectors_alloc_used +=
                Self::slot_insert_non_empty(&mut self.entries[ext_bid as usize], entry_tagged);
        }
        true
    }

    /// Mutable access to the cell a `Found` points at (bucket slot or vector cell).
    fn slot_cell_mut(&mut self, found: Found) -> &'static mut TaggedPtr {
        let slot = &mut self.entries[found.bucket as usize];
        if !Self::slot_is_vector(*slot) {
            debug_assert_eq!(found.pos, 0);
            // SAFETY: reborrow as 'static within the module: the reference is
            // used immediately and never stored (mirrors the C++ pointer use).
            unsafe { &mut *(slot as *mut TaggedPtr) }
        } else {
            &mut ptr_vector::cells_mut(*slot)[found.pos as usize]
        }
    }

    // ---- lookup ----

    /// C++ `Contains`.
    #[inline]
    pub fn contains(&mut self, member: &[u8]) -> bool {
        self.find(member).is_some()
    }

    /// C++ `Find(string_view)`.
    #[inline]
    pub fn find(&mut self, member: &[u8]) -> Option<Found> {
        if self.entries.is_empty() {
            return None;
        }
        let key = AsciiStr::new(member);
        self.find_encoded(key.content(), key.len())
    }

    /// C++ `Find(content, len)` + `FindInternal`.
    #[inline]
    fn find_encoded(&mut self, content: &[u8], len: u32) -> Option<Found> {
        let hash = table_hash(content);
        let bid = Self::bucket_id(hash, self.capacity_log);
        let ext_hash = Self::calc_ext_hash(hash, self.capacity_log);
        let masks = self.probe_window_shifted(bid, ext_hash << entry::EXT_HASH_SHIFT);

        let mut cand_bits = masks.candidates;
        while cand_bits != 0 {
            let bucket_id = bid + cand_bits.trailing_zeros();
            cand_bits &= cand_bits - 1;
            if entry::key_matches(self.entries[bucket_id as usize], content, len) {
                if self.expiration_used {
                    let slot = &mut self.entries[bucket_id as usize];
                    entry::expire_if_needed_runtime(
                        slot,
                        true,
                        self.time_now,
                        &mut self.size,
                        &mut self.obj_alloc_used,
                    );
                    if self.entries[bucket_id as usize] == 0 {
                        return None;
                    }
                }
                return Some(Found { bucket: bucket_id, pos: 0 });
            }
        }
        let ext_bid = Self::extension_point(bid);
        if Self::slot_is_vector(self.entries[ext_bid as usize]) {
            if let Some(pos) = self.probe_extension_vector(ext_bid, content, len, ext_hash) {
                if self.expiration_used {
                    let cell = &mut ptr_vector::cells_mut(self.entries[ext_bid as usize])
                        [pos as usize];
                    entry::expire_if_needed_runtime(
                        cell,
                        true,
                        self.time_now,
                        &mut self.size,
                        &mut self.obj_alloc_used,
                    );
                    if *cell == 0 {
                        return None;
                    }
                }
                return Some(Found { bucket: ext_bid, pos });
            }
        }
        None
    }

    /// Decoded logical key at a `Found` position.
    pub fn key_at(&self, found: Found) -> Vec<u8> {
        entry::decode_key(Self::slot_entry_at(self.entries[found.bucket as usize], found.pos as usize))
    }

    pub fn expiry_at(&self, found: Found) -> u32 {
        entry::get_expiry(Self::slot_entry_at(self.entries[found.bucket as usize], found.pos as usize))
    }

    // ---- erase ----

    /// C++ `Erase`.
    #[inline]
    pub fn erase(&mut self, s: &[u8]) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        let key = AsciiStr::new(s);
        let (content, len) = (key.content(), key.len());
        let hash = table_hash(content);
        let bid = Self::bucket_id(hash, self.capacity_log);
        let ext_hash = Self::calc_ext_hash(hash, self.capacity_log);
        let masks = self.probe_window_shifted(bid, ext_hash << entry::EXT_HASH_SHIFT);

        let mut matched: Option<Found> = None;
        let mut cand_bits = masks.candidates;
        while cand_bits != 0 {
            let idx = bid + cand_bits.trailing_zeros();
            cand_bits &= cand_bits - 1;
            if entry::key_matches(self.entries[idx as usize], content, len) {
                matched = Some(Found { bucket: idx, pos: 0 });
                break;
            }
        }
        let ext_bid = Self::extension_point(bid);
        let mut in_vector = false;
        if matched.is_none() && Self::slot_is_vector(self.entries[ext_bid as usize]) {
            if let Some(pos) = self.probe_extension_vector(ext_bid, content, len, ext_hash) {
                matched = Some(Found { bucket: ext_bid, pos });
                in_vector = true;
            }
        }
        let Some(found) = matched else {
            return false;
        };

        let victim = Self::slot_entry_at(self.entries[found.bucket as usize], found.pos as usize);
        // An already-expired target counts as not-removed (like Redis).
        let removed = !self.is_expired(victim);

        self.size -= 1;
        self.obj_alloc_used -= entry::alloc_size(victim);
        let cell = self.slot_cell_mut(found);
        entry::destroy(std::mem::take(cell));

        if in_vector {
            // Reclaim the vector if the erase emptied it.
            let slot = &mut self.entries[ext_bid as usize];
            if ptr_vector::is_empty(*slot) {
                self.ptr_vectors_alloc_used -= ptr_vector::alloc_size(*slot);
                Self::slot_clear(slot);
            }
        }
        removed
    }

    fn is_expired(&self, tagged: TaggedPtr) -> bool {
        entry::has_expiry(tagged) && entry::get_expiry(tagged) <= self.time_now
    }

    // ---- clearing / shrinking ----

    /// C++ `Clear`.
    pub fn clear(&mut self) {
        self.free_all_slots();
        self.capacity_log = 0;
        self.entries.clear();
        self.size = 0;
        self.obj_alloc_used = 0;
        self.ptr_vectors_alloc_used = 0;
        self.expiration_used = false;
    }

    /// C++ `ClearStep`: incrementally clears [start, start+count).
    pub fn clear_step(&mut self, start: u32, count: u32) -> u32 {
        let total = self.entries.len() as u32;
        let end = total.min(start + count);
        for i in start..end {
            let tp = self.entries[i as usize];
            if tp == 0 {
                continue;
            }
            if Self::slot_is_vector(tp) {
                for &cell in ptr_vector::cells_mut(tp).iter() {
                    if cell != 0 {
                        self.obj_alloc_used -= entry::alloc_size(cell);
                        self.size -= 1;
                    }
                }
                self.ptr_vectors_alloc_used -= ptr_vector::alloc_size(tp);
            } else {
                self.obj_alloc_used -= entry::alloc_size(tp);
                self.size -= 1;
            }
            Self::slot_clear(&mut self.entries[i as usize]);
        }
        if self.size == 0 {
            self.expiration_used = false;
        }
        end
    }

    fn free_all_slots(&mut self) {
        for i in 0..self.entries.len() {
            if self.entries[i] != 0 {
                Self::slot_clear(&mut self.entries[i]);
            }
        }
    }

    /// C++ `CollectExpired`.
    fn collect_expired(&mut self) {
        if self.time_now == 0 {
            return;
        }
        let now = self.time_now;
        for b in 0..self.entries.len() {
            let tp = self.entries[b];
            if tp == 0 {
                continue;
            }
            let n = Self::slot_elements_num(tp);
            for i in 0..n {
                let e = Self::slot_entry_at(self.entries[b], i);
                if e != 0 && entry::has_expiry(e) && entry::get_expiry(e) <= now {
                    let cell = self.slot_cell_mut(Found { bucket: b as u32, pos: i as u32 });
                    entry::expire_if_needed(cell, now, &mut self.size, &mut self.obj_alloc_used);
                }
            }
        }
    }

    /// C++ `Shrink`.
    pub fn shrink(&mut self, new_size: usize) {
        let required = self.size.div_ceil(OVERLOAD_FACTOR) as usize;
        let target = new_size.max(MIN_BUCKET_COUNT).max(required).next_power_of_two();
        if target >= self.bucket_count() as usize {
            return;
        }

        let prev_size = self.entries.len();
        self.capacity_log = target.trailing_zeros();

        for i in 0..prev_size {
            self.shrink_bucket(i as u32);
        }

        self.entries.resize(self.capacity() as usize, 0);
        self.entries.shrink_to_fit();
    }

    /// C++ `ShrinkBucket`.
    fn shrink_bucket(&mut self, bucket_id: u32) {
        let mut slot = std::mem::take(&mut self.entries[bucket_id as usize]);
        if slot == 0 {
            return;
        }

        let size = Self::slot_elements_num(slot);
        for pos in 0..size {
            let e = Self::slot_entry_at(slot, pos);
            if e == 0 {
                continue;
            }
            // Drop expired entries instead of rehashing them.
            if self.expiration_used && self.is_expired(e) {
                self.obj_alloc_used -= entry::alloc_size(e);
                self.size -= 1;
                continue;
            }
            let mut tagged = Self::slot_remove(&mut slot, pos);
            let hash = table_hash(entry::key_content(tagged));
            entry::set_ext_hash(&mut tagged, Self::calc_ext_hash(hash, self.capacity_log));
            let new_bucket = self.find_empty_around(Self::bucket_id(hash, self.capacity_log));
            self.ptr_vectors_alloc_used +=
                Self::slot_insert(&mut self.entries[new_bucket as usize], tagged);
        }

        if Self::slot_is_vector(slot) {
            self.ptr_vectors_alloc_used -= ptr_vector::alloc_size(slot);
        }
        // Frees the drained collision array and any expired entries left.
        Self::slot_clear(&mut slot);
    }

    // ---- iteration / scan ----

    /// Walks all live entries like the C++ iterator (including its lazy
    /// expiry), invoking `cb` with each decoded key.
    pub fn for_each(&mut self, mut cb: impl FnMut(&[u8])) {
        let now = self.time_now;
        for b in 0..self.entries.len() {
            let n = Self::slot_elements_num(self.entries[b]);
            for pos in 0..n {
                let e = Self::slot_entry_at(self.entries[b], pos);
                if e == 0 {
                    continue;
                }
                if now != 0 && entry::has_expiry(e) && entry::get_expiry(e) <= now {
                    let cell = self.slot_cell_mut(Found { bucket: b as u32, pos: pos as u32 });
                    entry::expire_if_needed(cell, now, &mut self.size, &mut self.obj_alloc_used);
                    continue;
                }
                cb(entry::decode_key_ref(e).view());
            }
        }
    }

    /// Collects every live key (test convenience).
    pub fn iter_keys(&mut self) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        self.for_each(|k| out.push(k.to_vec()));
        out
    }

    /// Stable SCAN with redis guarantees (C++ `Scan`). Returns the next
    /// cursor, 0 when done.
    pub fn scan(&mut self, cursor: u32, cb: &mut dyn FnMut(&[u8])) -> u32 {
        if self.entries.is_empty() {
            return 0;
        }
        let mut bucket_id = cursor >> (32 - self.capacity_log);
        while bucket_id < self.bucket_count() {
            if self.scan_home_bucket(bucket_id, cb) {
                break;
            }
            bucket_id += 1;
        }
        bucket_id += 1;
        if bucket_id >= self.bucket_count() { 0 } else { bucket_id << (32 - self.capacity_log) }
    }

    /// C++ `ScanWindowMask`: single-entry lanes affiliated with the home
    /// bucket, plus the vector lanes reported separately.
    fn scan_window_mask(&self, base: usize, target: u64, shift: u32) -> (u32, u32) {
        let mut cand = 0u32;
        let mut vec = 0u32;
        let mut off = 0;
        while off < DISPLACEMENT_SIZE as usize {
            let data = EntryWide::load(self.group(base + off));
            let isvec = (data & EntryWide::splat(entry::VECTOR_BIT))
                .eq_splat(entry::VECTOR_BIT)
                .msbs() as u32;
            let matched = (data >> shift).eq_splat(target).msbs() as u32;
            let is_empty = data.eq_splat(0).msbs() as u32;
            cand |= (matched & !is_empty & !isvec) << off;
            vec |= isvec << off;
            off += ENTRY_LANE_STEP;
        }
        (cand, vec)
    }

    /// C++ `AffiliationMask` over a vector's cells.
    fn affiliation_mask(cells: &[TaggedPtr], target: u64, shift: u32) -> u32 {
        let data = VectorWide::load(cells[..VECTOR_LANE_STEP].try_into().unwrap());
        let matched = (data >> shift).eq_splat(target).msbs() as u32;
        let is_empty = data.eq_splat(0).msbs() as u32;
        matched & !is_empty
    }

    /// C++ `ScanHomeBucket` (runtime expire dispatch instead of a template).
    fn scan_home_bucket(&mut self, bucket_id: u32, cb: &mut dyn FnMut(&[u8])) -> bool {
        let expire = self.expiration_used;
        let part = self.capacity_log.min(SHIFT_LOG);
        debug_assert!(part > 0);
        let shift = 64 - part;
        let target = (bucket_id as u64) & ((1u64 << part) - 1);

        let base = bucket_id as usize;
        for i in 0..DISPLACEMENT_SIZE as usize {
            prefetch_read(entry::raw(self.entries[base + i]).cast_const());
        }

        let (mut cand, vec_mask) = self.scan_window_mask(base, target, shift);
        let mut reported = false;

        while cand != 0 {
            let i = cand.trailing_zeros();
            cand &= cand - 1;
            let b = bucket_id + i;
            let e = self.entries[b as usize];
            if expire {
                let now = self.time_now;
                if e != 0 && entry::has_expiry(e) && entry::get_expiry(e) <= now {
                    let cell = self.slot_cell_mut(Found { bucket: b, pos: 0 });
                    entry::expire_if_needed(cell, now, &mut self.size, &mut self.obj_alloc_used);
                    continue;
                }
            }
            cb(entry::decode_key_ref(self.entries[b as usize]).view());
            reported = true;
        }

        if vec_mask != 0 {
            debug_assert_eq!(vec_mask & (vec_mask - 1), 0);
            let vi = vec_mask.trailing_zeros();
            let vec_bucket = bucket_id + vi;
            let vec_tp = self.entries[vec_bucket as usize];
            let vsize = ptr_vector::size(vec_tp);
            let mut b = 0;
            while b < vsize {
                let pair = [ptr_vector::get(vec_tp, b), ptr_vector::get(vec_tp, b + 1)];
                let mut m = Self::affiliation_mask(&pair, target, shift);
                while m != 0 {
                    let j = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let el = pair[j];
                    if expire {
                        let now = self.time_now;
                        if entry::has_expiry(el) && entry::get_expiry(el) <= now {
                            let cell = self
                                .slot_cell_mut(Found { bucket: vec_bucket, pos: (b + j) as u32 });
                            entry::expire_if_needed(
                                cell,
                                now,
                                &mut self.size,
                                &mut self.obj_alloc_used,
                            );
                            continue;
                        }
                    }
                    cb(entry::decode_key_ref(el).view());
                    reported = true;
                }
                b += VECTOR_LANE_STEP;
            }
        }

        reported
    }

    // ---- random member ----

    /// C++ `GetRandomMember` (rng: thread-local splitmix64 instead of absl).
    pub fn get_random_member(&mut self) -> Option<Vec<u8>> {
        use std::cell::Cell;
        thread_local! {
            static RNG: Cell<u64> = const { Cell::new(0x9E37_79B9_7F4A_7C15) };
        }
        if self.entries.is_empty() || self.size == 0 {
            return None;
        }
        let n = self.entries.len() as u32;
        let r = RNG.with(|s| {
            let mut z = s.get().wrapping_add(0x9E37_79B9_7F4A_7C15);
            s.set(z);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        });
        let start = (r % n as u64) as u32;

        if let Some(found) = self.scan_range(start, n) {
            return Some(self.key_at(found));
        }
        self.scan_range(0, start).map(|found| self.key_at(found))
    }

    /// C++ `ScanRange`: first live entry in [lo, hi), SIMD-strided.
    fn scan_range(&mut self, mut lo: u32, hi: u32) -> Option<Found> {
        while lo + ENTRY_LANE_STEP as u32 <= hi {
            let data = EntryWide::load(self.group(lo as usize));
            let mut used = (!data.eq_splat(0)).msbs() as u32;
            while used != 0 {
                let b = lo + used.trailing_zeros();
                used &= used - 1;
                if let Some(found) = self.pick_from_bucket(b) {
                    return Some(found);
                }
            }
            lo += ENTRY_LANE_STEP as u32;
        }
        while lo < hi {
            if self.entries[lo as usize] != 0 {
                if let Some(found) = self.pick_from_bucket(lo) {
                    return Some(found);
                }
            }
            lo += 1;
        }
        None
    }

    /// C++ `PickFromBucket`.
    fn pick_from_bucket(&mut self, b: u32) -> Option<Found> {
        let tp = self.entries[b as usize];
        if !Self::slot_is_vector(tp) {
            let found = Found { bucket: b, pos: 0 };
            let cell = self.slot_cell_mut(found);
            entry::expire_if_needed_runtime(
                cell,
                self.expiration_used,
                self.time_now,
                &mut self.size,
                &mut self.obj_alloc_used,
            );
            return if self.entries[b as usize] == 0 { None } else { Some(found) };
        }
        let vsize = ptr_vector::size(tp);
        for pos in 0..vsize {
            if ptr_vector::get(tp, pos) == 0 {
                continue;
            }
            let found = Found { bucket: b, pos: pos as u32 };
            let cell = self.slot_cell_mut(found);
            entry::expire_if_needed_runtime(
                cell,
                self.expiration_used,
                self.time_now,
                &mut self.size,
                &mut self.obj_alloc_used,
            );
            if ptr_vector::get(tp, pos) != 0 {
                return Some(found);
            }
        }
        None
    }

    // ---- fill (clone) ----

    /// C++ `OAHSet::Fill`: copies stored (already-encoded) content verbatim.
    pub fn fill(&mut self, other: &mut OahSet) {
        assert!(other.entries.is_empty());
        other.reserve(self.upper_bound_size());
        other.set_time(self.time_now());
        let now = self.time_now;
        for b in 0..self.entries.len() {
            let n = Self::slot_elements_num(self.entries[b]);
            for pos in 0..n {
                let e = Self::slot_entry_at(self.entries[b], pos);
                if e == 0 {
                    continue;
                }
                if now != 0 && entry::has_expiry(e) && entry::get_expiry(e) <= now {
                    let cell = self.slot_cell_mut(Found { bucket: b as u32, pos: pos as u32 });
                    entry::expire_if_needed(cell, now, &mut self.size, &mut self.obj_alloc_used);
                    continue;
                }
                let (h, content) = entry::stored_key(e);
                let ttl = if entry::has_expiry(e) {
                    entry::get_expiry(e) - self.time_now
                } else {
                    NO_TTL
                };
                other.add_impl(content, h.len, ttl);
            }
        }
    }
}

impl Drop for OahSet {
    fn drop(&mut self) {
        self.free_all_slots();
    }
}
