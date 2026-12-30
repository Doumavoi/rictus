//! Transposition table shared by all search threads without locks: an entry is one atomic word, so a reader never sees half of one.
//! It keeps 16 bits of the key besides those that choose the bucket: with a full table about one hit in 3000 belongs to another position, which the search
//! survives because it checks the move before it plays it. The evaluation is not stored: the search computes it while the bucket travels from memory.
use crate::board::Move;
use crate::par::{Params, DEFAULT};
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering::Relaxed};

pub const LOWER: u8 = 1; // score >= beta
pub const UPPER: u8 = 2; // score <= alpha
pub const EXACT: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    pub mv: u16,
    pub score: i16,
    pub depth: i8,
    pub bound: u8,
    pub age: u8,
    /// The position was once searched on the main line.
    pub pv: bool,
}

impl Entry {
    /// key 16 bits, move 16, score 16, depth 7, bound 2, main line 1, age 6
    #[inline(always)]
    fn pack(&self, key: u64) -> u64 {
        key & 0xFFFF
            | (self.mv as u64) << 16
            | (self.score as u16 as u64) << 32
            | (self.depth as u64 & 127) << 48
            | (self.bound as u64) << 55
            | (self.pv as u64) << 57
            | (self.age as u64 & AGES) << 58
    }

    #[inline(always)]
    fn unpack(d: u64) -> Entry {
        Entry { mv: (d >> 16) as u16, score: (d >> 32) as i16, depth: (d >> 48 & 127) as i8, bound: (d >> 55 & 3) as u8, age: (d >> 58) as u8, pv: d >> 57 & 1 != 0 }
    }
}

/// The age of an entry counts searches modulo 64.
const AGES: u64 = 63;

/// Pages of 2 MB, for which a table must start on their boundary.
const LARGE_PAGE: usize = 2 << 20;

/// Eight entries share one 64-byte cache line: a position may live in any of them, and a store evicts the least valuable one.
type Bucket = [AtomicU64; 8];

/// A counter away from the fields above and below: each write to it takes its line of memory from all the threads, which read the others at every node.
#[derive(Default)]
#[repr(align(128))]
pub struct Alone(pub AtomicU64);

pub struct Tt {
    /// The memory of the table, and in it the first bucket on a large page (see `clear`), as an atomic only because the threads share it.
    memory: Vec<AtomicU64>,
    first: AtomicPtr<Bucket>,
    buckets: usize,
    age: u8,
    /// Nodes searched by the helper threads in the current search, for the output.
    pub helper_nodes: Alone,
    /// Settings of the replacement rule (`TT_R`, `TT_A`).
    pub p: Params,
}

impl Tt {
    pub fn new(mb: usize) -> Tt {
        let mut t = Tt { memory: Vec::new(), first: AtomicPtr::default(), buckets: 0, age: 0, helper_nodes: Alone::default(), p: DEFAULT };
        t.resize(mb);
        t
    }

    pub fn resize(&mut self, mb: usize) {
        self.buckets = (mb.max(1) << 20) / std::mem::size_of::<Bucket>();
        self.clear();
    }

    /// A new empty table, zeroed by the system. Rust would do it itself, slowly, for a block asked for on a given boundary under Linux: hence a spare part,
    /// to start on a boundary ourselves.
    pub fn clear(&mut self) {
        self.memory = Vec::new(); // free the old table first so that both are never in memory
        let n = 8 * self.buckets + LARGE_PAGE / 8;
        let layout = std::alloc::Layout::array::<AtomicU64>(n).expect("hash size");
        // SAFETY: `n` is at least 1, all zero is a valid atomic word, and the vector gets the exact layout it will free.
        self.memory = unsafe {
            let p = std::alloc::alloc_zeroed(layout) as *mut AtomicU64;
            if p.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            large_pages(p as *mut u8, layout.size());
            Vec::from_raw_parts(p, n, n)
        };
        let spare = self.memory.as_ptr().align_offset(LARGE_PAGE);
        *self.first.get_mut() = self.memory[spare..][..8 * self.buckets].as_mut_ptr().cast();
        self.age = 0;
    }

    pub fn new_search(&mut self) {
        self.age = self.age.wrapping_add(1);
        self.helper_nodes.0.store(0, Relaxed);
    }

    #[inline]
    fn bucket(&self, key: u64) -> &Bucket {
        let i = ((key as u128 * self.buckets as u128) >> 64) as usize;
        // SAFETY: `i` is below `buckets`, and `clear` checked that so many follow `first` in `memory`.
        unsafe { &*self.first.load(Relaxed).add(i) }
    }

    /// Starts loading the bucket of `key`, so that the probe a few dozen instructions later does not wait for memory.
    #[inline]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: a prefetch never faults, and the address is inside the table anyway.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(self.bucket(key).as_ptr() as *const i8);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<Entry> {
        for w in self.bucket(key) {
            let d = w.load(Relaxed);
            if Self::holds(d, key) {
                return Some(Entry::unpack(d));
            }
        }
        None
    }

    /// Is `d` an entry, and for the position of `key`?
    #[inline(always)]
    fn holds(d: u64, key: u64) -> bool {
        (d ^ key) & 0xFFFF == 0 && d >> 55 & 3 != 0
    }

    pub fn store(&self, key: u64, mv: Move, score: i32, depth: i32, bound: u8, pv: bool) {
        let age = self.age & AGES as u8;
        let entry = |mv: u16| Entry { mv, score: score as i16, depth: depth.clamp(0, 127) as i8, bound, age, pv }.pack(key);
        let bucket = self.bucket(key);
        // Same position already in the bucket: update it under the old single-slot rule. Otherwise evict the least valuable slot
        // (empty first, then lowest depth minus `TT_A` per search of age).
        let (mut target, mut worst) = (0, i32::MAX);
        for (i, w) in bucket.iter().enumerate() {
            let d = w.load(Relaxed);
            let old = Entry::unpack(d);
            if Self::holds(d, key) {
                if bound == EXACT || old.age != age || depth + self.p.TT_R() > old.depth as i32 {
                    // keep the old move when this search found none for the same position
                    w.store(entry(if mv.0 == 0 { old.mv } else { mv.0 }), Relaxed);
                }
                return;
            }
            let worth = if old.bound == 0 { i32::MIN } else { old.depth as i32 - self.p.TT_A() * (age.wrapping_sub(old.age) & AGES as u8) as i32 };
            if worth < worst {
                (target, worst) = (i, worth);
            }
        }
        bucket[target].store(entry(mv.0), Relaxed);
    }
}

/// Asks Linux for large pages, which the processor finds faster (10 % more speed with 256 MB), and touches each one: a page that is read before it is
/// written would be a small one. One thread per GB, so that a table of any size is ready soon and spread over the memory of all the processors.
#[cfg(all(target_os = "linux", not(miri)))]
fn large_pages(start: *mut u8, size: usize) {
    extern "C" {
        fn madvise(start: *mut u8, size: usize, advice: i32) -> i32;
    }
    let skip = start.align_offset(LARGE_PAGE); // the block is larger than that
    // SAFETY: the pages are inside the block, and only advice is given: a refusal changes nothing.
    unsafe { madvise(start.add(skip), size - skip, 14) }; // MADV_HUGEPAGE
    let (first, threads) = (start as usize + skip, 1 + (size >> 30));
    std::thread::scope(|s| {
        for t in 0..threads {
            s.spawn(move || {
                for page in (first + t * LARGE_PAGE..first + size - skip).step_by(threads * LARGE_PAGE) {
                    // SAFETY: inside the block, which is all zero and which nobody else knows yet.
                    unsafe { (page as *mut u8).write_volatile(0) };
                }
            });
        }
    });
}
#[cfg(not(all(target_os = "linux", not(miri))))]
fn large_pages(_: *mut u8, _: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_probe_round_trip() {
        let mut tt = Tt::new(1);
        let key = 0xDEAD_BEEF_1234_5678;
        for (score, depth, bound) in [(-321, 17, EXACT), (31000, 127, LOWER), (-31000, 0, UPPER), (5, 1, EXACT)] {
            tt.store(key, Move(0xF234), score, depth, bound, depth == 127);
            assert_eq!(tt.probe(key), Some(Entry { mv: 0xF234, score: score as i16, depth: depth as i8, bound, age: 0, pv: depth == 127 }));
            assert!(tt.probe(key ^ 1).is_none());
            tt.clear();
            assert!(tt.probe(key).is_none());
        }
        let full = Entry { mv: 65535, score: -1, depth: 127, bound: 3, age: 63, pv: true };
        assert_eq!((Entry::unpack(full.pack(0)), full.pack(0) & 0xFFFF), (full, 0));
        let low = Entry { mv: 0, score: i16::MIN, depth: 0, bound: 1, age: 0, pv: false };
        assert_eq!(Entry::unpack(low.pack(u64::MAX)), low);
    }

    #[test]
    fn a_bucket_holds_eight_positions_and_evicts_the_shallowest() {
        let tt = Tt::new(1); // 1 MB = 16384 buckets: keys with the same top 14 bits share a bucket
        let at = |key| tt.bucket(key).as_ptr() as usize;
        assert_eq!((at(0) % 64, at(u64::MAX) - at(0)), (0, 64 * 16383)); // on a cache line
        let key = |i: u64| (5u64 << 50) | i;
        for (i, d) in [(1u64, 9), (2, 3), (3, 12), (4, 7), (5, 8), (6, 20), (7, 5), (8, 4)] {
            tt.store(key(i), Move(i as u16), 0, d, LOWER, false);
        }
        assert!((1..=8).all(|i| tt.probe(key(i)).is_some_and(|e| e.mv as u64 == i)));
        tt.store(key(9), Move(9), 0, 10, LOWER, false); // evicts depth 3
        assert!(tt.probe(key(2)).is_none() && [1, 3, 4, 5, 6, 7, 8, 9].iter().all(|&i| tt.probe(key(i)).is_some()));
    }

    #[test]
    fn old_entries_leave_first_and_a_store_without_move_keeps_the_old_one() {
        let mut tt = Tt::new(1);
        let key = |i: u64| (5u64 << 50) | i;
        for i in 1..=8 {
            tt.store(key(i), Move(i as u16), 0, if i == 1 { 10 } else { 8 }, LOWER, false);
        }
        for _ in 0..64 {
            tt.new_search(); // the age goes round once
        }
        assert_eq!(tt.probe(key(3)).unwrap().age, tt.age & AGES as u8);
        tt.new_search();
        tt.store(key(1), Move(0), 7, 5, UPPER, false);
        let e = tt.probe(key(1)).unwrap();
        assert_eq!((e.mv, e.score, e.depth, e.bound), (1, 7, 5, UPPER));
        tt.store(key(9), Move(9), 0, 1, LOWER, false); // depth 5 of this search is worth more than depth 8 of the last one
        assert!(tt.probe(key(1)).is_some() && tt.probe(key(9)).is_some() && tt.probe(key(2)).is_none());
    }
}
