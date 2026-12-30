//! Bitboards and attack tables. Square 0 = a1, 63 = h8.
use std::cell::UnsafeCell;
use std::sync::Once;

pub type Bb = u64;

const fn leaper(deltas: &[(i32, i32)]) -> [Bb; 64] {
    let mut t = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let (f, r) = ((sq % 8) as i32, (sq / 8) as i32);
        let mut i = 0;
        while i < deltas.len() {
            let (nf, nr) = (f + deltas[i].0, r + deltas[i].1);
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                t[sq] |= 1u64 << (nr * 8 + nf);
            }
            i += 1;
        }
        sq += 1;
    }
    t
}

pub const KNIGHT_ATT: [Bb; 64] =
    leaper(&[(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]);
pub const KING_ATT: [Bb; 64] =
    leaper(&[(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]);
/// PAWN_ATT[color][sq]: squares attacked by a pawn of `color` standing on `sq`.
pub const PAWN_ATT: [[Bb; 64]; 2] = [leaper(&[(-1, 1), (1, 1)]), leaper(&[(-1, -1), (1, -1)])];

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

fn slow_attacks(sq: usize, occ: Bb, dirs: &[(i32, i32)]) -> Bb {
    let mut att = 0;
    for &(df, dr) in dirs {
        let (mut f, mut r) = ((sq % 8) as i32 + df, (sq / 8) as i32 + dr);
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let b = 1u64 << (r * 8 + f);
            att |= b;
            if occ & b != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    att
}

#[derive(Clone, Copy)]
struct Magic {
    mask: Bb,
    magic: u64,
    shift: u32,
    offset: usize,
}

const ROOK_ENTRIES: usize = 102_400;
const BISHOP_ENTRIES: usize = 5_248;

struct Sliders {
    rook: [Magic; 64],
    bishop: [Magic; 64],
    table: [Bb; ROOK_ENTRIES + BISHOP_ENTRIES],
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn sparse(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
}

fn build_slider(dirs: &[(i32, i32)], rng: &mut Rng, magics: &mut [Magic; 64], mut offset: usize, table: &mut [Bb]) {
    for sq in 0..64 {
        let (f, r) = (sq % 8, sq / 8);
        let rank_edges = (0xFFu64 | (0xFFu64 << 56)) & !(0xFFu64 << (r * 8));
        let file_edges = (0x0101010101010101u64 | 0x8080808080808080) & !(0x0101010101010101u64 << f);
        let mask = slow_attacks(sq, 0, dirs) & !(rank_edges | file_edges);
        let bits = mask.count_ones();
        let size = 1usize << bits;
        // Enumerate every subset of the mask (carry-rippler) with its true attacks.
        let mut occs = Vec::with_capacity(size);
        let mut atts = Vec::with_capacity(size);
        let mut sub: Bb = 0;
        loop {
            occs.push(sub);
            atts.push(slow_attacks(sq, sub, dirs));
            sub = sub.wrapping_sub(mask) & mask;
            if sub == 0 {
                break;
            }
        }
        let shift = 64 - bits;
        let mut tab = vec![0u64; size];
        let magic = loop {
            let m = rng.sparse();
            if (mask.wrapping_mul(m) >> 56).count_ones() < 6 {
                continue;
            }
            tab.fill(0); // 0 = free: a slider always attacks at least one square
            let mut ok = true;
            for i in 0..size {
                let idx = (occs[i].wrapping_mul(m) >> shift) as usize;
                if tab[idx] == 0 {
                    tab[idx] = atts[i];
                } else if tab[idx] != atts[i] {
                    ok = false;
                    break;
                }
            }
            if ok {
                break m;
            }
        };
        magics[sq] = Magic { mask, magic, shift, offset };
        table[offset..offset + size].copy_from_slice(&tab);
        offset += size;
    }
}

struct Shared(UnsafeCell<Sliders>);
// SAFETY: written once, inside `INIT`; only read afterwards, by code that holds a position (see `init`).
unsafe impl Sync for Shared {}

const EMPTY: Magic = Magic { mask: 0, magic: 0, shift: 0, offset: 0 };
static SLIDERS: Shared = Shared(UnsafeCell::new(Sliders { rook: [EMPTY; 64], bishop: [EMPTY; 64], table: [0; ROOK_ENTRIES + BISHOP_ENTRIES] }));
static INIT: Once = Once::new();

/// Builds the magic tables (about a millisecond) unless it is done already. The lookups do not check: `Position::from_fen` calls this.
pub fn init() {
    INIT.call_once(|| {
        // SAFETY: `Once` runs this alone, and nothing reads the tables before `init` returns.
        let s = unsafe { &mut *SLIDERS.0.get() };
        let mut rng = Rng(0x9E3779B97F4A7C15);
        build_slider(&ROOK_DIRS, &mut rng, &mut s.rook, 0, &mut s.table);
        build_slider(&BISHOP_DIRS, &mut rng, &mut s.bishop, ROOK_ENTRIES, &mut s.table);
    });
}

#[inline(always)]
fn lookup(m: &Magic, table: &[Bb], occ: Bb) -> Bb {
    let i = m.offset + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
    debug_assert!(i < table.len());
    // SAFETY: `build_slider` gave each square a block of 2^(64 - shift) entries inside the table.
    unsafe { *table.get_unchecked(i) }
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: Bb) -> Bb {
    debug_assert!(INIT.is_completed());
    // SAFETY: never written again after `init`.
    let s = unsafe { &*SLIDERS.0.get() };
    lookup(&s.rook[sq], &s.table, occ)
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: Bb) -> Bb {
    debug_assert!(INIT.is_completed());
    // SAFETY: never written again after `init`.
    let s = unsafe { &*SLIDERS.0.get() };
    lookup(&s.bishop[sq], &s.table, occ)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magics_match_slow_attacks() {
        init();
        let mut rng = Rng(12345);
        for sq in 0..64 {
            for _ in 0..200 {
                let occ = rng.next() & rng.next();
                assert_eq!(rook_attacks(sq, occ), slow_attacks(sq, occ, &ROOK_DIRS));
                assert_eq!(bishop_attacks(sq, occ), slow_attacks(sq, occ, &BISHOP_DIRS));
            }
        }
    }
}
