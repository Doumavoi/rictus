//! The head of a layered net: the two halves of each accumulator are multiplied together (`HIDDEN` products from 0 to 127), then `HIDDEN -> 16 -> 32 -> 1`
//! with squared clipped activations and one set of weights per output bucket. Everything is in whole numbers: bytes for the first layer, 16 bits for the two
//! small ones. Each step exists in plain Rust (the reference), AVX2 and AVX-512; all give the same result, and the processor chooses when the net is loaded.
use crate::nnue::{HIDDEN, QA};
#[cfg(target_arch = "x86_64")]
use std::{arch::x86_64::*, mem::MaybeUninit};

pub const BUCKETS: usize = 8;
const L1: usize = 16;
const L2: usize = 32;

const _: () = assert!(HIDDEN % 128 == 0, "the AVX-512 code packs 64 products at a time, for each half");

/// What stands for 1.0 in the first layer's sums: a product of two activations of 255 is stored as `(x * y + 256) >> 9`, a weight as `128 * w` (the
/// trainer's `Q1`). `square` divides by 2^14, hence the two after it.
const ONE_1: f64 = 255.0 * 255.0 * 128.0 / 512.0;
const ONE_2: f64 = ONE_1 * ONE_1 / 16384.0;
const ONE_3: f64 = ONE_2 * ONE_2 / 16384.0;
/// The weights of the two small layers have 11 bits after the point. They stay below 2 (checked by `from_bytes`), so no sum can leave 32 bits.
const SHIFT: i32 = 11;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Cpu {
    Plain,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl Cpu {
    fn best() -> Cpu {
        #[cfg(target_arch = "x86_64")]
        {
            use std::is_x86_feature_detected as has;
            if has!("avx2") && has!("popcnt") {
                let wide = has!("avx512f") && has!("avx512bw") && has!("avx512vl") && has!("avx512vnni") && has!("avx512vbmi2");
                return if wide { Cpu::Avx512 } else { Cpu::Avx2 };
            }
        }
        Cpu::Plain
    }
}

#[repr(C, align(64))]
pub struct Layers {
    /// [bucket][group of 4 inputs][output][input in the group], the order the vector code reads.
    w1: [[[[i8; 4]; L1]; HIDDEN / 4]; BUCKETS],
    /// [bucket][pair of inputs][output][input in the pair]
    w2: [[[[i16; 2]; L2]; L1 / 2]; BUCKETS],
    w3: [[i16; L2]; BUCKETS],
    b1: [[i32; L1]; BUCKETS],
    b2: [[i32; L2]; BUCKETS],
    b3: [i32; BUCKETS],
    /// What the processor has: written by `from_bytes` only.
    cpu: Cpu,
}

#[repr(align(64))]
struct Products([u8; HIDDEN]);

/// The positions of the bits of each byte, first ones first.
#[cfg(target_arch = "x86_64")]
static BITS: [[u16; 8]; 256] = {
    let mut t = [[0; 8]; 256];
    let mut b = 0;
    while b < 256 {
        let (mut i, mut n) = (0, 0);
        while i < 8 {
            if b >> i & 1 != 0 {
                t[b][n] = i as u16;
                n += 1;
            }
            i += 1;
        }
        b += 1;
    }
    t
};

/// The products, and the groups of four that are not all zero: the others add nothing (a list, because a loop over the bits of each mask is badly
/// predicted). Left unset at first: clearing them would cost more than a percent of the search. The list has room for the last store.
#[cfg(target_arch = "x86_64")]
struct Packed {
    p: MaybeUninit<Products>,
    live: MaybeUninit<[u16; HIDDEN / 4 + 16]>,
    n: usize,
}

#[cfg(target_arch = "x86_64")]
impl Packed {
    /// The four products of group `j`.
    #[inline(always)]
    unsafe fn group(&self, j: u16) -> i32 {
        (self.p.as_ptr() as *const i32).add(j as usize).read()
    }
    #[inline(always)]
    unsafe fn live(&self) -> &[u16] {
        std::slice::from_raw_parts(self.live.as_ptr() as *const u16, self.n)
    }
}

impl Layers {
    /// Bytes of the head in the file: w1 (input by input), b1, w2 and w3 (neuron by neuron) each followed by its biases.
    pub const BYTES: usize = BUCKETS * (HIDDEN * L1 + 4 * (L1 + L1 * L2 + L2 + L2 + 1));

    pub fn from_bytes(b: &[u8]) -> Result<Box<Layers>, String> {
        assert_eq!(b.len(), Self::BYTES);
        let (w1, rest) = b.split_at(BUCKETS * HIDDEN * L1);
        let f: Vec<f32> = rest.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (b1, f) = f.split_at(BUCKETS * L1);
        let (w2, f) = f.split_at(BUCKETS * L1 * L2);
        let (b2, f) = f.split_at(BUCKETS * L2);
        let (w3, b3) = f.split_at(BUCKETS * L2);
        // Built in place: it is too large for the stack of a test thread.
        let layout = std::alloc::Layout::new::<Layers>();
        // SAFETY: the layout is that of `Layers`, whose fields are plain numbers and an enum with a variant 0 (all-zero bytes are a valid value); the
        // pointer is checked.
        let mut l: Box<Layers> = unsafe {
            let p = std::alloc::alloc_zeroed(layout) as *mut Layers;
            if p.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(p)
        };
        l.cpu = Cpu::best();
        for k in 0..BUCKETS {
            for i in 0..HIDDEN {
                for o in 0..L1 {
                    l.w1[k][i / 4][o][i % 4] = w1[(i * BUCKETS + k) * L1 + o] as i8;
                }
            }
            let weight = |w: f32| (w as f64 * (1 << SHIFT) as f64).round() as i16;
            let bias = |b: f32, one: f64| (b as f64 * one).round() as i32;
            for o in 0..L2 {
                for i in 0..L1 {
                    l.w2[k][i / 2][o][i % 2] = weight(w2[(k * L2 + o) * L1 + i]);
                }
                l.w3[k][o] = weight(w3[k * L2 + o]);
                l.b2[k][o] = bias(b2[k * L2 + o], ONE_2 * (1 << SHIFT) as f64);
            }
            for o in 0..L1 {
                l.b1[k][o] = bias(b1[k * L1 + o], ONE_1);
            }
            l.b3[k] = bias(b3[k], ONE_3 * (1 << SHIFT) as f64);
        }
        // The trainer keeps them there. The AVX2 code relies on it: it adds up four products in 16 bits (4 * 127 * 64 < 32768).
        if w1.iter().any(|&w| (w as i8).unsigned_abs() > 64) {
            return Err("a weight of the first layer is beyond 0.5 (the trainer keeps them there since 2026-12-24)".into());
        }
        // The largest sum is that of the last layer: 32 * 15878 * 2 + 2 * 15879, times 2^11, is below 2^31.
        if [b1, w2, b2, w3, b3].into_iter().flatten().any(|w| !(w.abs() < 2.0)) {
            return Err("a weight of the small layers is not below 2".into());
        }
        Ok(l)
    }

    /// The net's raw output for the side to move (accumulator `us` first), output bucket `k`.
    pub fn forward(&self, us: &[i16; HIDDEN], them: &[i16; HIDDEN], k: usize) -> f32 {
        self.sum(us, them, k) as f32 * (1.0 / (ONE_3 * (1 << SHIFT) as f64)) as f32
    }

    #[inline(always)]
    fn sum(&self, us: &[i16; HIDDEN], them: &[i16; HIDDEN], k: usize) -> i32 {
        match self.cpu {
            Cpu::Plain => self.last_plain(self.first_plain(&products_plain(us, them), k), k),
            // SAFETY: `Cpu::best` found every instruction set that these functions enable.
            #[cfg(target_arch = "x86_64")]
            Cpu::Avx2 => unsafe { self.forward_avx2(us, them, k) },
            #[cfg(target_arch = "x86_64")]
            Cpu::Avx512 => unsafe { self.forward_avx512(us, them, k) },
        }
    }

    fn first_plain(&self, p: &Products, k: usize) -> [i32; L1] {
        let mut sums = [0i32; L1];
        for (g, w) in p.0.chunks_exact(4).zip(&self.w1[k]) {
            for (s, w) in sums.iter_mut().zip(w) {
                *s += g.iter().zip(w).map(|(&x, &w)| x as i32 * w as i32).sum::<i32>();
            }
        }
        sums
    }

    fn last_plain(&self, sums: [i32; L1], k: usize) -> i32 {
        let square = |v: i32, one: f64| {
            let c = v.clamp(0, one as i32);
            (2 * c * c + (1 << 14)) >> 15
        };
        let x: [i32; L1] = std::array::from_fn(|i| square(sums[i] + self.b1[k][i], ONE_1));
        let mut out = self.b3[k];
        for o in 0..L2 {
            let h = self.b2[k][o] + (0..L1).map(|i| x[i] * self.w2[k][i / 2][o][i % 2] as i32).sum::<i32>();
            out += square(h >> SHIFT, ONE_2) * self.w3[k][o] as i32;
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn forward_avx2(&self, us: &[i16; HIDDEN], them: &[i16; HIDDEN], k: usize) -> i32 {
        self.last_avx2(self.first_avx2(&products_avx2(us, them), k), k)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn first_avx2(&self, p: &Packed, k: usize) -> [__m256i; 2] {
        let w = self.w1[k].as_ptr() as *const __m256i;
        let ones = _mm256_set1_epi16(1);
        let part = |j: u16, half: usize| _mm256_maddubs_epi16(_mm256_set1_epi32(p.group(j)), _mm256_load_si256(w.add(2 * j as usize + half)));
        let mut s = [_mm256_setzero_si256(); 2];
        // two groups at a time, see `from_bytes`
        let (pairs, last) = p.live().split_at(p.n & !1);
        for j in pairs.chunks_exact(2) {
            for half in 0..2 {
                s[half] = _mm256_add_epi32(s[half], _mm256_madd_epi16(_mm256_add_epi16(part(j[0], half), part(j[1], half)), ones));
            }
        }
        for &j in last {
            for half in 0..2 {
                s[half] = _mm256_add_epi32(s[half], _mm256_madd_epi16(part(j, half), ones));
            }
        }
        s
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn last_avx2(&self, sums: [__m256i; 2], k: usize) -> i32 {
        let (b1, b2, w2, w3) = (self.b1[k].as_ptr() as *const __m256i, self.b2[k].as_ptr() as *const __m256i, self.w2[k].as_ptr() as *const __m256i, self.w3[k].as_ptr() as *const __m256i);
        // two vectors of 32 bits into one of 16 (`packs` takes their halves crosswise, the permutation puts them back), clipped and squared
        let square = |a: __m256i, b: __m256i, one: f64| {
            let v = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0b11_01_10_00);
            let c = _mm256_min_epi16(_mm256_max_epi16(v, _mm256_setzero_si256()), _mm256_set1_epi16(one as i16));
            _mm256_mulhrs_epi16(c, _mm256_add_epi16(c, c))
        };
        let mut x = [0i32; L1 / 2]; // the inputs of the second layer, two by two
        _mm256_storeu_si256(x.as_mut_ptr() as *mut __m256i, square(_mm256_add_epi32(sums[0], _mm256_load_si256(b1)), _mm256_add_epi32(sums[1], _mm256_load_si256(b1.add(1))), ONE_1));
        let mut h: [__m256i; L2 / 8] = std::array::from_fn(|o| _mm256_load_si256(b2.add(o)));
        for i in 0..L1 / 2 {
            let v = _mm256_set1_epi32(x[i]);
            for o in 0..L2 / 8 {
                h[o] = _mm256_add_epi32(h[o], _mm256_madd_epi16(v, _mm256_load_si256(w2.add(L2 / 8 * i + o))));
            }
        }
        let h = h.map(|h| _mm256_srai_epi32(h, SHIFT));
        let s = _mm256_add_epi32(_mm256_madd_epi16(square(h[0], h[1], ONE_2), _mm256_load_si256(w3)), _mm256_madd_epi16(square(h[2], h[3], ONE_2), _mm256_load_si256(w3.add(1))));
        let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01))) + self.b3[k]
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi2,popcnt")]
    unsafe fn forward_avx512(&self, us: &[i16; HIDDEN], them: &[i16; HIDDEN], k: usize) -> i32 {
        self.last_avx512(self.first_avx512(&products_avx512(us, them), k), k)
    }

    /// One instruction multiplies a group by its 64 weights and adds up. Four sums, because each addition waits for the one before it.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512vnni")]
    #[inline]
    unsafe fn first_avx512(&self, p: &Packed, k: usize) -> __m512i {
        let w = self.w1[k].as_ptr() as *const __m512i;
        let mut s = [_mm512_setzero_si512(); 4];
        let add = |s: &mut __m512i, j: u16| *s = _mm512_dpbusd_epi32(*s, _mm512_set1_epi32(p.group(j)), _mm512_load_si512(w.add(j as usize)));
        let mut fours = p.live().chunks_exact(4);
        for j in &mut fours {
            for i in 0..4 {
                add(&mut s[i], j[i]);
            }
        }
        for (s, &j) in s.iter_mut().zip(fours.remainder()) {
            add(s, j);
        }
        _mm512_add_epi32(_mm512_add_epi32(s[0], s[1]), _mm512_add_epi32(s[2], s[3]))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    unsafe fn last_avx512(&self, sums: __m512i, k: usize) -> i32 {
        let (b2, w2) = (self.b2[k].as_ptr() as *const __m512i, self.w2[k].as_ptr() as *const __m512i);
        let c = _mm256_min_epi16(_mm256_max_epi16(_mm512_cvtsepi32_epi16(_mm512_add_epi32(sums, _mm512_load_si512(self.b1[k].as_ptr() as *const __m512i))), _mm256_setzero_si256()), _mm256_set1_epi16(ONE_1 as i16));
        let mut x = [0i32; L1 / 2]; // the inputs of the second layer, two by two
        _mm256_storeu_si256(x.as_mut_ptr() as *mut __m256i, _mm256_mulhrs_epi16(c, _mm256_add_epi16(c, c)));
        let mut h: [__m512i; L2 / 16] = std::array::from_fn(|o| _mm512_load_si512(b2.add(o)));
        for i in 0..L1 / 2 {
            let v = _mm512_set1_epi32(x[i]);
            for o in 0..L2 / 16 {
                h[o] = _mm512_dpwssd_epi32(h[o], v, _mm512_load_si512(w2.add(L2 / 16 * i + o)));
            }
        }
        let v = _mm512_packs_epi32(_mm512_srai_epi32(h[0], SHIFT as u32), _mm512_srai_epi32(h[1], SHIFT as u32));
        let v = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), v);
        let c = _mm512_min_epi16(_mm512_max_epi16(v, _mm512_setzero_si512()), _mm512_set1_epi16(ONE_2 as i16));
        let c = _mm512_mulhrs_epi16(c, _mm512_add_epi16(c, c));
        _mm512_reduce_add_epi32(_mm512_madd_epi16(c, _mm512_load_si512(self.w3[k].as_ptr() as *const __m512i))) + self.b3[k]
    }
}

fn products_plain(us: &[i16; HIDDEN], them: &[i16; HIDDEN]) -> Products {
    let mut p = Products([0; HIDDEN]);
    for (half, x) in [us, them].into_iter().enumerate() {
        for i in 0..HIDDEN / 2 {
            let (a, b) = ((x[i] as i32).clamp(0, QA), (x[i + HIDDEN / 2] as i32).clamp(0, QA));
            p.0[half * HIDDEN / 2 + i] = ((a * b + 256) >> 9) as u8;
        }
    }
    p
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[inline]
unsafe fn products_avx2(us: &[i16; HIDDEN], them: &[i16; HIDDEN]) -> Packed {
    let (zero, qa) = (_mm256_setzero_si256(), _mm256_set1_epi16(QA as i16));
    let mut out = Packed { p: MaybeUninit::uninit(), live: MaybeUninit::uninit(), n: 0 };
    let (p, live, mut n) = (out.p.as_mut_ptr() as *mut u8, out.live.as_mut_ptr() as *mut u16, 0);
    for (half, x) in [us, them].into_iter().enumerate() {
        let at = |i: usize| _mm256_min_epi16(_mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i), qa);
        // (64 a * b + 2^14) >> 15 = (a * b + 256) >> 9. One factor may stay negative: `packus` turns a negative product into 0.
        let mul = |i: usize| _mm256_mulhrs_epi16(_mm256_slli_epi16(_mm256_max_epi16(at(i), zero), 6), at(i + HIDDEN / 2));
        for i in (0..HIDDEN / 2).step_by(32) {
            let v = _mm256_permute4x64_epi64(_mm256_packus_epi16(mul(i), mul(i + 16)), 0b11_01_10_00);
            _mm256_store_si256(p.add(half * HIDDEN / 2 + i) as *mut __m256i, v);
            let mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v, zero))) as usize;
            let first = _mm_set1_epi16(((half * HIDDEN / 2 + i) / 4) as i16);
            _mm_storeu_si128(live.add(n) as *mut __m128i, _mm_add_epi16(first, _mm_loadu_si128(BITS[mask].as_ptr() as *const __m128i)));
            n += mask.count_ones() as usize;
        }
    }
    out.n = n;
    out
}

/// The same with 64 products at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt")]
#[inline]
unsafe fn products_avx512(us: &[i16; HIDDEN], them: &[i16; HIDDEN]) -> Packed {
    let (zero, qa) = (_mm512_setzero_si512(), _mm512_set1_epi16(QA as i16));
    let order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    let mut groups = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let mut out = Packed { p: MaybeUninit::uninit(), live: MaybeUninit::uninit(), n: 0 };
    let (p, live, mut n) = (out.p.as_mut_ptr() as *mut u8, out.live.as_mut_ptr() as *mut u16, 0);
    for (half, x) in [us, them].into_iter().enumerate() {
        let at = |i: usize| _mm512_min_epi16(_mm512_loadu_si512(x.as_ptr().add(i) as *const __m512i), qa);
        let mul = |i: usize| _mm512_mulhrs_epi16(_mm512_slli_epi16(_mm512_max_epi16(at(i), zero), 6), at(i + HIDDEN / 2));
        for i in (0..HIDDEN / 2).step_by(64) {
            let v = _mm512_permutexvar_epi64(order, _mm512_packus_epi16(mul(i), mul(i + 32)));
            _mm512_store_si512(p.add(half * HIDDEN / 2 + i) as *mut __m512i, v);
            let mask = _mm512_test_epi32_mask(v, v);
            _mm256_storeu_si256(live.add(n) as *mut __m256i, _mm256_maskz_compress_epi16(mask, groups));
            groups = _mm256_add_epi16(groups, _mm256_set1_epi16(16));
            n += mask.count_ones() as usize;
        }
    }
    out.n = n;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Dice(u64);
    impl Dice {
        fn below(&mut self, m: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 20) % m
        }
    }

    /// The bytes of a head: `w1` gives the weights of the first layer, the others are at random between -2 and 2.
    fn head(dice: &mut Dice, mut w1: impl FnMut(&mut Dice) -> i8) -> Vec<u8> {
        let mut b: Vec<u8> = (0..BUCKETS * HIDDEN * L1).map(|_| w1(dice) as u8).collect();
        while b.len() < Layers::BYTES {
            b.extend(((dice.below(3999) as f32 - 1999.0) / 1000.0).to_le_bytes());
        }
        b
    }

    fn all_cpus() -> Vec<Cpu> {
        let mut v = vec![Cpu::Plain];
        #[cfg(target_arch = "x86_64")]
        {
            let best = Cpu::best();
            if best != Cpu::Plain {
                v.push(Cpu::Avx2);
            }
            if best == Cpu::Avx512 {
                v.push(best);
            }
        }
        v
    }

    /// Every version gives the same bits on accumulators of all kinds: usual ones, nothing active, everything at the ceiling, one neuron alone, any 16-bit value.
    #[test]
    fn every_version_gives_the_same_bits() {
        let mut dice = Dice(0x1357_9BDF_0246_8ACE);
        let usual = head(&mut dice, |d| (d.below(129) as i32 - 64) as i8);
        let highest = head(&mut dice, |_| 64); // with everything at the ceiling, the largest sums that the 16-bit additions can meet
        let lowest = head(&mut dice, |_| -64);
        let mut distinct = std::collections::HashSet::new();
        for bytes in [&usual, &highest, &lowest] {
            let mut l = Layers::from_bytes(bytes).unwrap();
            for round in 0..if cfg!(miri) { 6 } else { 600 } {
                let alone = dice.below(HIDDEN as u64) as usize;
                let mut value = |i: usize| match round % 6 {
                    0 | 1 => if dice.below(3) == 0 { 0 } else { dice.below(700) as i16 - 250 },
                    2 => if dice.below(8) == 0 { dice.below(300) as i16 } else { -(dice.below(90) as i16) }, // few active neurons, as in a trained net
                    3 => 255 + dice.below(2) as i16 * 1000,
                    4 => if i % (HIDDEN / 2) == alone % (HIDDEN / 2) { 200 } else { 0 },
                    _ => dice.below(65536) as u16 as i16,
                };
                let acc: [[i16; HIDDEN]; 2] = std::array::from_fn(|_| std::array::from_fn(&mut value));
                let k = round % BUCKETS;
                let out = all_cpus().into_iter().map(|cpu| {
                    l.cpu = cpu;
                    l.forward(&acc[0], &acc[1], k)
                }).collect::<Vec<_>>();
                assert!(out.iter().all(|v| v.to_bits() == out[0].to_bits()), "round {round}: {out:?}");
                distinct.insert(out[0].to_bits());
            }
            // nothing active at all: the list of groups is empty
            let none = [-5i16; HIDDEN];
            let out: Vec<f32> = all_cpus().into_iter().map(|cpu| { l.cpu = cpu; l.forward(&none, &none, 3) }).collect();
            assert!(out.iter().all(|v| v.to_bits() == out[0].to_bits()), "{out:?}");
        }
        assert!(cfg!(miri) || distinct.len() > 400, "the test net is saturated: {} values", distinct.len());
    }

    /// The bytes of the first layer stay close to the exact computation of the network they come from.
    #[test]
    fn the_rounded_head_is_close_to_the_exact_one() {
        let mut dice = Dice(0xFEDC_BA98_7654_3211);
        let bytes = head(&mut dice, |d| d.below(33) as i8 - 16);
        let l = Layers::from_bytes(&bytes).unwrap();
        let f: Vec<f64> = bytes[BUCKETS * HIDDEN * L1..].chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect();
        let (b1, f) = f.split_at(BUCKETS * L1);
        let (w2, f) = f.split_at(BUCKETS * L1 * L2);
        let (b2, f) = f.split_at(BUCKETS * L2);
        let (w3, b3) = f.split_at(BUCKETS * L2);
        let mut worst: f64 = 0.0;
        for round in 0..200 {
            let acc: [[i16; HIDDEN]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| dice.below(600) as i16 - 300));
            let k = round % BUCKETS;
            let one = |v: i16| (v as f64 / 255.0).clamp(0.0, 1.0);
            let x: Vec<f64> = acc.iter().flat_map(|a| (0..HIDDEN / 2).map(|i| one(a[i]) * one(a[i + HIDDEN / 2])).collect::<Vec<_>>()).collect();
            let square = |v: f64| v.clamp(0.0, 1.0).powi(2);
            let h1: Vec<f64> = (0..L1).map(|o| square((0..HIDDEN).map(|i| x[i] * l.w1[k][i / 4][o][i % 4] as f64 / 128.0).sum::<f64>() + b1[k * L1 + o])).collect();
            let h2: Vec<f64> = (0..L2).map(|o| square((0..L1).map(|i| h1[i] * w2[(k * L2 + o) * L1 + i]).sum::<f64>() + b2[k * L2 + o])).collect();
            let exact = (0..L2).map(|o| h2[o] * w3[k * L2 + o]).sum::<f64>() + b3[k];
            worst = worst.max((l.forward(&acc[0], &acc[1], k) as f64 - exact).abs());
        }
        assert!(worst < 0.5, "off by {worst}");
    }

    #[test]
    fn weights_that_could_overflow_a_sum_are_refused() {
        let mut b = head(&mut Dice(77), |_| 1);
        b[5] = 65;
        assert!(Layers::from_bytes(&b).is_err());
        b[5] = -65i8 as u8;
        assert!(Layers::from_bytes(&b).is_err());
        b[5] = -64i8 as u8;
        assert!(Layers::from_bytes(&b).is_ok());
        let last = b.len() - 4 * BUCKETS - 4; // a weight of the last layer
        for wild in [2.0f32, -2.0, f32::NAN, f32::INFINITY] {
            b[last..last + 4].copy_from_slice(&wild.to_le_bytes());
            assert!(Layers::from_bytes(&b).is_err(), "{wild}");
        }
    }

    /// `RICTUS_NET=<layered net> RICTUS_FENS=<lines that start with a position> cargo test --release cost_of_each_step -- --ignored --nocapture`
    #[test]
    #[ignore = "a measure, to be run on a quiet machine"]
    #[cfg(target_arch = "x86_64")]
    fn cost_of_each_step() {
        use crate::{board::Position, nnue};
        crate::bitboard::init();
        let var = |v: &str| std::env::var(v).unwrap_or_else(|_| panic!("set {v}"));
        let net = nnue::read(&var("RICTUS_NET")).unwrap();
        let text = std::fs::read_to_string(var("RICTUS_FENS")).unwrap();
        let every = (text.lines().count() / 256).max(1);
        let mut pos: Vec<Position> = text.lines().step_by(every).take(256).map(|l| Position::from_fen(l.split(" | ").next().unwrap()).unwrap()).collect();
        pos.sort_by_key(|p| p.occupied().count_ones()); // a search stays in the same bucket for long
        let acc: Vec<nnue::Acc> = pos.iter().map(|p| nnue::Acc::refresh(&net, p)).collect();
        let of = |i: usize| (&acc[i].v[pos[i].stm], &acc[i].v[pos[i].stm ^ 1], (pos[i].occupied().count_ones() as usize - 2) / 4);
        let l = net.layers.as_ref().expect("a layered net");
        let (mut groups, mut active) = (0, 0);
        for i in 0..pos.len() {
            let p = products_plain(of(i).0, of(i).1).0;
            groups += p.chunks(4).filter(|g| g.iter().any(|&x| x > 0)).count();
            active += p.iter().filter(|&&x| x > 0).count();
        }
        println!("{} positions: {:.1} % of the products are not zero, {:.1} % of the groups of four", pos.len(), 100.0 * active as f64 / (pos.len() * HIDDEN) as f64, 400.0 * groups as f64 / (pos.len() * HIDDEN) as f64);
        // The best of many rounds: another program can only make a round slower. The accumulators are copied first, to be at hand as in a search.
        let time = |f: &dyn Fn(&[[i16; HIDDEN]; 2], usize)| {
            let mut hot = [[0i16; HIDDEN]; 2];
            (0..600).map(|_| {
                let t = std::time::Instant::now();
                for i in 0..pos.len() {
                    let (us, them, k) = of(i);
                    (hot[0], hot[1]) = (*us, *them);
                    f(std::hint::black_box(&hot), k);
                }
                t.elapsed().as_nanos() as f64 / pos.len() as f64
            }).fold(f64::MAX, f64::min)
        };
        let copy = time(&|_, _| ());
        let show = |name: &str, steps: [&dyn Fn(&[[i16; HIDDEN]; 2], usize); 3]| {
            let t = steps.map(|f| time(f) - copy);
            println!("{name:8} products {:5.1} ns, first layer {:5.1}, last two {:5.1}, all {:5.1}", t[0], t[1] - t[0], t[2] - t[1], t[2]);
        };
        use std::hint::black_box as bb;
        // SAFETY: `Cpu::best` tells what the processor has.
        unsafe {
            if Cpu::best() != Cpu::Plain {
                show("AVX2", [&|h, _| { bb(&products_avx2(&h[0], &h[1])); }, &|h, k| { bb(l.first_avx2(&products_avx2(&h[0], &h[1]), k)); }, &|h, k| { bb(l.forward_avx2(&h[0], &h[1], k)); }]);
            }
            if Cpu::best() == Cpu::Avx512 {
                show("AVX-512", [&|h, _| { bb(&products_avx512(&h[0], &h[1])); }, &|h, k| { bb(l.first_avx512(&products_avx512(&h[0], &h[1]), k)); }, &|h, k| { bb(l.forward_avx512(&h[0], &h[1], k)); }]);
            }
        }
        show("plain", [&|h, _| { bb(products_plain(&h[0], &h[1])); }, &|h, k| { bb(l.first_plain(&products_plain(&h[0], &h[1]), k)); }, &|h, k| { bb(l.last_plain(l.first_plain(&products_plain(&h[0], &h[1]), k), k)); }]);
    }
}
