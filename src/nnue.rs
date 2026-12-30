//! NNUE inference: `(768 -> HIDDEN) x 2 -> 1`, SCReLU, quantised (QA = 255, QB = 64, SCALE = 180).
//!
//! Input layout is bullet's `Chess768`, seen from perspective P (one accumulator per colour):
//! `idx = (piece colour == P ? 0 : 384) + 64 * piece type + (P == White ? sq : sq ^ 56)`.
//! The net file is bullet's `quantised.bin`: little-endian i16 `l0w` ([768][HIDDEN], one column per
//! feature), `l0b`, `l1w` (side-to-move half first, then the other half), `l1b`, then zero padding.
//! A second kind of net is accepted, the layered one: its head is in `layers.rs`. The size of the file tells which kind it is.
//! Accumulators are computed lazily: a node's accumulator is derived from its parent's only when the
//! node is evaluated, so illegal, pruned or cut-off moves never pay for it.
use crate::bitboard::Bb;
use crate::board::*;
use crate::layers::{self, Layers};
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

/// Width of the embedded net (`NET_BYTES`).
const EMBEDDED: usize = 1024;
// shortcut: one compile-time width. The default is the width of the embedded net; `RICTUS_HIDDEN=256 cargo build` makes an analysis
// build (e.g. `nnloss` of a wider net). Such a build cannot use the embedded net: it starts with a blank one, to be replaced through `EvalFile`.
pub const HIDDEN: usize = match option_env!("RICTUS_HIDDEN") {
    Some(s) => parse_width(s),
    None => EMBEDDED,
};

const fn parse_width(s: &str) -> usize {
    let b = s.as_bytes();
    let (mut i, mut n) = (0, 0);
    while i < b.len() {
        n = n * 10 + (b[i] - b'0') as usize;
        i += 1;
    }
    n
}
pub const QA: i32 = 255;
const QB: i32 = 64;

/// King-bucketed inputs: a net whose file holds `kb` x 768 input columns (kb = 2, 4 or 8), trained with bullet's `ChessBucketsMirrored::new(layout)`.
/// The king of perspective P, seen from P (square ^ 56 for black), picks a bucket and a horizontal mirror (files e-h are flipped onto a-d).
/// A layout is indexed `rank * 4 + file` for files a-d, rank 0 = the perspective's back rank. The trainer (`tools/trainer`) uses the same arrays.
#[cfg(test)]
pub const KB_COUNTS: [usize; 3] = [2, 4, 8];

pub fn kb_layout(kb: usize) -> [usize; 32] {
    match kb {
        // castled / flank vs centre kings on the first two ranks, then advanced, then far advanced
        8 => [0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7],
        4 => [0, 0, 0, 1, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        2 => [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        _ => panic!("no king-bucket layout for {kb} buckets"),
    }
}
/// Must equal the trainer's eval scale (`rictus-trainer ... <scale>`); the net's output is `SCALE * raw`.
// shortcut: `RICTUS_SCALE=180 cargo build` makes an analysis build for nets trained at another scale (nnloss); the default is the scale of the embedded net.
pub const SCALE: i32 = match option_env!("RICTUS_SCALE") {
    Some(s) => parse_width(s) as i32,
    None => 180,
};
/// Below the scores that count a distance (`search::DISTANCE`), with room for the corrections.
const MAX_ABS_EVAL: i32 = 19_000;

static NET_BYTES: &[u8] = include_bytes!("../nets/rictus-1.0.nnue");
// shortcut: process-wide switch (UCI option UseNNUE); per-search state arrives with Lazy SMP.
static ENABLED: AtomicBool = AtomicBool::new(true);
/// The net in use: the embedded one unless `load` replaced it.
static NET: AtomicPtr<Net> = AtomicPtr::new(std::ptr::null_mut());

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

pub fn set_enabled(on: bool) {
    if on {
        net(); // fail loudly now rather than in the middle of a search
    }
    ENABLED.store(on, Ordering::Relaxed);
}

#[inline]
pub fn net() -> &'static Net {
    let p = NET.load(Ordering::Acquire);
    if p.is_null() {
        return embedded();
    }
    // SAFETY: the pointer comes from `install`, which leaks the net: it stays valid and is never written again.
    unsafe { &*p }
}

#[cold]
fn embedded() -> &'static Net {
    let blank = if HIDDEN == EMBEDDED { Vec::new() } else { vec![0; (769 * HIDDEN + 2 * HIDDEN + 1) * 2] };
    install(Net::from_bytes(if HIDDEN == EMBEDDED { NET_BYTES } else { &blank }).expect("embedded net is invalid"), false)
}

/// Makes `net` the current one; without `replace`, only if there is none yet. A replaced net is leaked on purpose (a search may still read it).
fn install(net: Net, replace: bool) -> &'static Net {
    let new = Box::into_raw(Box::new(net));
    if replace {
        NET.store(new, Ordering::Release);
    } else if let Err(first) = NET.compare_exchange(std::ptr::null_mut(), new, Ordering::AcqRel, Ordering::Acquire) {
        // SAFETY: `new` was not published, so it is still ours to free; `first` was installed by another thread.
        return unsafe {
            drop(Box::from_raw(new));
            &*first
        };
    }
    // SAFETY: just leaked, see `net`.
    unsafe { &*new }
}

/// UCI option `EvalFile`: plays with the net of a file (same hidden width as the embedded one).
pub fn load(path: &str) -> Result<(), String> {
    install(read(path)?, true);
    Ok(())
}

pub fn read(path: &str) -> Result<Net, String> {
    Net::from_bytes(&std::fs::read(path).map_err(|e| e.to_string())?)
}

/// `HIDDEN` weights at the start of a cache line, so that no vector load straddles two lines.
#[derive(Clone)]
#[repr(C, align(64))]
struct Column([i16; HIDDEN]);

fn columns(v: &[i16]) -> Vec<Column> {
    v.chunks_exact(HIDDEN).map(|c| Column(c.try_into().unwrap())).collect()
}

pub struct Net {
    feat: Vec<Column>, // [768 * kb]
    bias: [i16; HIDDEN],
    /// Number of king buckets of the inputs: 1 = plain 768 inputs (no mirror), 2, 4 or 8 = king-bucketed and mirrored (`kb_layout`).
    kb: usize,
    /// The king-bucket layout of `kb` (all zeros for plain nets, never read then).
    layout: [usize; 32],
    buckets: usize,
    out_w: Vec<Column>, // [buckets][2], the stm half first
    /// Every output weight is within [-128, 128]: then `clamp(x) * w` fits an i16 (255 * 128 < 32768) and the AVX2 dot product can use `mullo` + `madd`.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    fast_out: bool,
    out_b: Vec<i16>, // [buckets]
    /// The layered head; when present, `out_w` and `out_b` are empty.
    pub layers: Option<Box<Layers>>,
}

impl Net {
    pub fn from_bytes(b: &[u8]) -> Result<Net, String> {
        // King buckets (1, 2, 4 or 8) times three heads give twelve possible sizes: one output row, 8 (bucket = (pieces - 2) / 4, as the trainer's
        // MaterialCount<8>), or 8 sets of layers (written here as 0 rows).
        let size = |kb: usize, rows: usize| (768 * kb * HIDDEN + HIDDEN + rows * (2 * HIDDEN + 1)) * 2 + if rows == 0 { Layers::BYTES } else { 0 };
        let (kb, rows) = [1, 2, 4, 8]
            .into_iter()
            .flat_map(|kb| [1, 8, 0].into_iter().map(move |rows| (kb, rows)))
            .find(|&(kb, rows)| b.len() >= size(kb, rows) && b.len() < size(kb, rows) + 64)
            .ok_or_else(|| format!("net has {} bytes, which matches no (king buckets, output buckets) layout (+ < 64 bytes of padding)", b.len()))?;
        let layers = if rows == 0 { Some(Layers::from_bytes(&b[size(kb, 0) - Layers::BYTES..size(kb, 0)])?) } else { None };
        let buckets = if rows == 0 { layers::BUCKETS } else { rows };
        let v: Vec<i16> = b[..(768 * kb * HIDDEN + HIDDEN + rows * (2 * HIDDEN + 1)) * 2].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        let (feat, rest) = v.split_at(768 * kb * HIDDEN);
        let (bias, rest) = rest.split_at(HIDDEN);
        let (out_w, out_b) = rest.split_at(rows * 2 * HIDDEN);
        // The output dot product accumulates x^2 * w (x <= QA) in i32: reject a net whose worst case could overflow it.
        for row in out_w.chunks_exact(2 * HIDDEN) {
            let pos: i64 = row.iter().filter(|&&w| w > 0).map(|&w| w as i64).sum();
            let neg: i64 = row.iter().filter(|&&w| w < 0).map(|&w| -(w as i64)).sum();
            if pos.max(neg) * (QA * QA) as i64 > i32::MAX as i64 {
                return Err("output weights too large: the i32 accumulation could overflow".into());
            }
        }
        Ok(Net {
            feat: columns(feat),
            bias: bias.try_into().unwrap(),
            kb,
            layout: if kb > 1 { kb_layout(kb) } else { [0; 32] },
            buckets,
            fast_out: out_w.iter().all(|&w| (-128..=128).contains(&w)),
            out_w: columns(out_w),
            out_b: out_b.to_vec(),
            layers,
        })
    }

    /// Output in centipawns from the side to move's point of view. `pieces` = number of pieces on the board (selects the output bucket).
    pub fn evaluate(&self, acc: &Acc, stm: usize, pieces: u32) -> i32 {
        let men = pieces.saturating_sub(2) as usize;
        // the usual 8 buckets without the two divisions: 1 % of the time of the whole search
        let bucket = if self.buckets == 8 { men / 4 } else { men / 32usize.div_ceil(self.buckets) }.min(self.buckets - 1);
        let (us, them) = (&acc.v[stm], &acc.v[stm ^ 1]);
        if let Some(l) = &self.layers {
            return ((l.forward(us, them, bucket) * SCALE as f32) as i32).clamp(-MAX_ABS_EVAL, MAX_ABS_EVAL);
        }
        let w = &self.out_w[2 * bucket..][..2];
        #[cfg(all(target_feature = "avx512bw", target_feature = "avx512vnni"))]
        if self.fast_out {
            // SAFETY: the whole build requires AVX-512; `fast_out` guarantees the i16 products cannot overflow.
            return self.scaled(unsafe { screlu_dot_avx512(us, them, w) }, bucket);
        }
        #[cfg(target_arch = "x86_64")]
        let sum = if self.fast_out && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was just checked; `fast_out` guarantees the i16 products cannot overflow.
            unsafe { screlu_dot_avx2(us, them, w) }
        } else {
            screlu_dot_generic(us, them, w)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let sum = screlu_dot_generic(us, them, w);
        self.scaled(sum, bucket)
    }

    /// The loop sum is bounded at load time (see `from_bytes`); the product with SCALE is done in i64 to leave no doubt.
    #[inline(always)]
    fn scaled(&self, sum: i32, bucket: usize) -> i32 {
        let out = ((sum / QA + self.out_b[bucket] as i32) as i64 * SCALE as i64) / (QA * QB) as i64;
        (out as i32).clamp(-MAX_ABS_EVAL, MAX_ABS_EVAL)
    }

    /// Reference implementation for the tests: the plain-Rust dot product whatever the CPU.
    #[cfg(test)]
    fn evaluate_generic(&self, acc: &Acc, stm: usize, pieces: u32) -> i32 {
        let bucket = (pieces.saturating_sub(2) as usize / 32usize.div_ceil(self.buckets)).min(self.buckets - 1);
        let w = &self.out_w[2 * bucket..][..2];
        let sum = screlu_dot_generic(&acc.v[stm], &acc.v[stm ^ 1], w);
        let out = ((sum / QA + self.out_b[bucket] as i32) as i64 * SCALE as i64) / (QA * QB) as i64;
        (out as i32).clamp(-MAX_ABS_EVAL, MAX_ABS_EVAL)
    }

    fn column(&self, idx: usize) -> &[i16; HIDDEN] {
        &self.feat[idx].0
    }

    /// King state of perspective `persp` for its king on `ksq` (a board square): `bucket * 2 + mirror`. Always 0 for plain 768-input nets.
    fn king_state(&self, persp: usize, ksq: usize) -> u8 {
        if self.kb == 1 {
            return 0;
        }
        let s = if persp == WHITE { ksq } else { ksq ^ 56 };
        let file = s % 8;
        let bucket = self.layout[(s / 8) * 4 + if file > 3 { 7 - file } else { file }];
        (bucket * 2 + (file > 3) as usize) as u8
    }
}

/// sum of `clamp(x, 0, QA)^2 * w` over both halves, in i32 (exact: the loader bounds it).
fn screlu_dot_generic(us: &[i16; HIDDEN], them: &[i16; HIDDEN], w: &[Column]) -> i32 {
    let mut sum: i32 = 0;
    for i in 0..HIDDEN {
        let x = (us[i] as i32).clamp(0, QA);
        sum += x * x * w[0].0[i] as i32;
        let y = (them[i] as i32).clamp(0, QA);
        sum += y * y * w[1].0[i] as i32;
    }
    sum
}

const _: () = assert!(HIDDEN % 32 == 0, "the vector code works on 16 or 32 lanes");

/// Same value as `screlu_dot_generic`, bit for bit, when every `w` is within [-128, 128]: `clamp(x) * w` is exact in i16, `madd` then
/// multiplies it by `clamp(x)` and adds neighbours in i32 ("Lizard SCReLU", Liam McGuire; see CREDITS.md).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn screlu_dot_avx2(us: &[i16; HIDDEN], them: &[i16; HIDDEN], w: &[Column]) -> i32 {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(QA as i16);
    let mut sum = _mm256_setzero_si256();
    for (half, x) in [us, them].into_iter().enumerate() {
        let wp = w[half].0.as_ptr();
        for i in (0..HIDDEN).step_by(16) {
            let v = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
            let c = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
            let wv = _mm256_loadu_si256(wp.add(i) as *const __m256i);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_mullo_epi16(c, wv), c));
        }
    }
    let lo = _mm256_castsi256_si128(sum);
    let hi = _mm256_extracti128_si256(sum, 1);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0b01_00_11_10));
    let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01));
    _mm_cvtsi128_si32(s1)
}

/// Same value as `screlu_dot_avx2`, 32 lanes at a time. Only in builds made for such processors (`-C target-feature=+avx512bw,+avx512vnni`, 4 % faster):
/// choosing at run time costs what the wider vectors gain.
#[cfg(all(target_feature = "avx512bw", target_feature = "avx512vnni"))]
#[inline(always)]
unsafe fn screlu_dot_avx512(us: &[i16; HIDDEN], them: &[i16; HIDDEN], w: &[Column]) -> i32 {
    use std::arch::x86_64::*;
    let (zero, qa) = (_mm512_setzero_si512(), _mm512_set1_epi16(QA as i16));
    let mut sum = [zero; 2];
    for (half, x) in [us, them].into_iter().enumerate() {
        let wp = w[half].0.as_ptr();
        for i in (0..HIDDEN).step_by(32) {
            let c = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(x.as_ptr().add(i) as *const __m512i), zero), qa);
            let wv = _mm512_loadu_si512(wp.add(i) as *const __m512i);
            let s = &mut sum[i / 32 % 2];
            *s = _mm512_dpwssd_epi32(*s, _mm512_mullo_epi16(c, wv), c);
        }
    }
    _mm512_reduce_add_epi32(_mm512_add_epi32(sum[0], sum[1]))
}

/// `out = parent - subs + adds`, 32 lanes at a time.
#[cfg(all(target_feature = "avx512bw", target_feature = "avx512vnni"))]
#[inline(always)]
unsafe fn fuse_avx512(out: &mut [i16; HIDDEN], par: &[i16; HIDDEN], subs: &[&[i16; HIDDEN]], adds: &[&[i16; HIDDEN]]) {
    use std::arch::x86_64::*;
    let at = |p: &[i16; HIDDEN], i: usize| _mm512_loadu_si512(p.as_ptr().add(i) as *const __m512i);
    macro_rules! pass {
        ($($s:expr),*; $($a:expr),*) => {
            for i in (0..HIDDEN).step_by(32) {
                let v = at(par, i);
                $(let v = _mm512_sub_epi16(v, at($s, i));)*
                $(let v = _mm512_add_epi16(v, at($a, i));)*
                _mm512_storeu_si512(out.as_mut_ptr().add(i) as *mut __m512i, v);
            }
        };
    }
    match (subs, adds) {
        ([a], [c]) => pass!(a; c),
        ([a, b], [c]) => pass!(a, b; c),
        ([a, b], [c, d]) => pass!(a, b; c, d),
        _ => pass!(; ), // a null move
    }
}

/// Packed (colour, piece type, square) of one piece.
type Piece = u16;

fn pack(colour: usize, pt: u8, sq: usize) -> Piece {
    ((colour << 9) | ((pt as usize) << 6) | sq) as Piece
}

fn feature(persp: usize, p: Piece, state: u8) -> usize {
    let (colour, pt, sq) = ((p >> 9) as usize, ((p >> 6) & 7) as usize, (p & 63) as usize);
    let idx = (if colour == persp { 0 } else { 384 }) + 64 * pt + if persp == WHITE { sq } else { sq ^ 56 };
    768 * (state >> 1) as usize + (idx ^ (state & 1) as usize * 7)
}

/// Both perspectives' hidden layers, indexed by colour (white, black).
#[derive(Clone, Copy)]
#[repr(align(64))]
pub struct Acc {
    pub v: [[i16; HIDDEN]; 2],
    /// King state (see `Net::king_state`) each perspective's column choice was made with.
    ks: [u8; 2],
}

impl Acc {
    /// Built from scratch from a position.
    pub fn refresh(net: &Net, pos: &Position) -> Acc {
        let ks = [net.king_state(WHITE, pos.king_sq(WHITE)), net.king_state(BLACK, pos.king_sq(BLACK))];
        Acc { v: [refresh_persp(net, pos, WHITE, ks[WHITE]), refresh_persp(net, pos, BLACK, ks[BLACK])], ks }
    }
}

/// For each side and king state, the last hidden layer rebuilt and the pieces it was made of. A king that changes bucket or half of the board starts from there
/// and corrects the pieces that differ, instead of adding up the whole board again ("Finny tables", Finn Eggers; see CREDITS.md).
pub struct Cache(Vec<(Column, [Bb; 6], [Bb; 2])>);

impl Cache {
    fn new(net: &Net) -> Cache {
        Cache(vec![(Column(net.bias), [0; 6], [0; 2]); 2 * 16])
    }

    #[inline(always)]
    fn rebuild(&mut self, net: &Net, pos: &Position, persp: usize, state: u8) -> &[i16; HIDDEN] {
        let (v, pieces, colors) = &mut self.0[16 * persp + state as usize];
        for i in 0..12 {
            let (pt, colour) = (i / 2, i % 2);
            let (was, now) = (pieces[pt] & colors[colour], pos.pieces[pt] & pos.colors[colour]);
            let mut changed = was ^ now;
            while changed != 0 {
                let sq = changed.trailing_zeros() as usize;
                changed &= changed - 1;
                let column = net.column(feature(persp, pack(colour, pt as u8, sq), state));
                if now >> sq & 1 != 0 { add_column_generic(&mut v.0, column) } else { sub_column_generic(&mut v.0, column) }
            }
        }
        (*pieces, *colors) = (pos.pieces, pos.colors);
        &v.0
    }
}

/// One perspective's hidden layer from scratch, with the columns chosen by king state `state`.
fn refresh_persp(net: &Net, pos: &Position, persp: usize, state: u8) -> [i16; HIDDEN] {
    let mut v = net.bias;
    let mut occ = pos.occupied();
    while occ != 0 {
        let sq = occ.trailing_zeros() as usize;
        occ &= occ - 1;
        let colour = if pos.colors[WHITE] & (1u64 << sq) != 0 { WHITE } else { BLACK };
        add_column(&mut v, net.column(feature(persp, pack(colour, pos.mailbox[sq], sq), state)));
    }
    v
}

#[inline(always)]
fn add_column_generic(acc: &mut [i16; HIDDEN], w: &[i16; HIDDEN]) {
    for (a, w) in acc.iter_mut().zip(w) {
        *a += *w;
    }
}

#[inline(always)]
fn sub_column_generic(acc: &mut [i16; HIDDEN], w: &[i16; HIDDEN]) {
    for (a, w) in acc.iter_mut().zip(w) {
        *a -= *w;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_column_avx2(acc: &mut [i16; HIDDEN], w: &[i16; HIDDEN]) {
    add_column_generic(acc, w)
}

fn add_column(acc: &mut [i16; HIDDEN], w: &[i16; HIDDEN]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was just checked; the callee is plain safe code compiled with AVX2 enabled.
        return unsafe { add_column_avx2(acc, w) };
    }
    add_column_generic(acc, w)
}

/// The piece changes made by one move (a null move changes nothing).
#[derive(Clone, Copy, Default)]
pub struct Delta {
    sub: [Piece; 2],
    add: [Piece; 2],
    n_sub: u8,
    n_add: u8,
    /// The mover is a king (castling included): the only case where a king bucket or mirror can change.
    king: bool,
}

impl Delta {
    /// Mirrors `Position::make`: what leaves and what arrives on the board when `m` is played.
    pub fn of_move(pos: &Position, m: Move) -> Delta {
        let (us, them) = (pos.stm, pos.stm ^ 1);
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        let pt = pos.mailbox[from];
        let mut d = Delta { king: pt == KING, ..Delta::default() };
        let sub = |d: &mut Delta, p: Piece| {
            d.sub[d.n_sub as usize] = p;
            d.n_sub += 1;
        };
        let add = |d: &mut Delta, p: Piece| {
            d.add[d.n_add as usize] = p;
            d.n_add += 1;
        };
        sub(&mut d, pack(us, pt, from));
        if flag & F_CAPTURE != 0 {
            let csq = if flag == F_EP { if us == WHITE { to - 8 } else { to + 8 } } else { to };
            sub(&mut d, pack(them, pos.mailbox[csq], csq));
        }
        let new_pt = if m.is_promo() { (flag & 3) as u8 + KNIGHT } else { pt };
        add(&mut d, pack(us, new_pt, to));
        if flag == F_KCASTLE {
            sub(&mut d, pack(us, ROOK, to + 1));
            add(&mut d, pack(us, ROOK, to - 1));
        } else if flag == F_QCASTLE {
            sub(&mut d, pack(us, ROOK, to - 2));
            add(&mut d, pack(us, ROOK, to + 1));
        }
        d
    }

    fn apply_into(&self, net: &Net, parent: &Acc, child: &Position, acc: &mut Acc, cache: &mut Cache) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was just checked; the callee is plain safe code compiled with AVX2 enabled.
            return unsafe { self.apply_avx2(net, parent, child, acc, cache) };
        }
        self.apply_generic(net, parent, child, acc, cache)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn apply_avx2(&self, net: &Net, parent: &Acc, child: &Position, acc: &mut Acc, cache: &mut Cache) {
        self.apply_generic(net, parent, child, acc, cache)
    }

    /// One pass per perspective: parent minus the removed columns plus the added ones. Same wrapping i16 arithmetic as `Acc::add`/`Acc::sub`,
    /// so the result is bit-identical to applying them one by one (the shapes not listed take that slow path).
    #[inline(always)]
    fn apply_generic(&self, net: &Net, parent: &Acc, child: &Position, acc: &mut Acc, cache: &mut Cache) {
        acc.ks = parent.ks;
        for persp in 0..2 {
            // a king that changes bucket or mirror changes every column of its perspective
            let ks = if self.king { net.king_state(persp, child.king_sq(persp)) } else { parent.ks[persp] };
            if ks != parent.ks[persp] {
                acc.v[persp] = *cache.rebuild(net, child, persp, ks);
                acc.ks[persp] = ks;
                continue;
            }
            let col = |p: Piece| net.column(feature(persp, p, ks));
            let (out, par) = (&mut acc.v[persp], &parent.v[persp]);
            #[cfg(all(target_feature = "avx512bw", target_feature = "avx512vnni"))]
            if matches!((self.n_sub, self.n_add), (0, 0) | (1, 1) | (2, 1) | (2, 2)) {
                let (s, a) = (self.sub.map(col), self.add.map(col));
                // SAFETY: the whole build requires AVX-512.
                unsafe { fuse_avx512(out, par, &s[..self.n_sub as usize], &a[..self.n_add as usize]) };
                continue;
            }
            match (self.n_sub, self.n_add) {
                (1, 1) => {
                    let (s0, a0) = (col(self.sub[0]), col(self.add[0]));
                    for i in 0..HIDDEN {
                        out[i] = par[i].wrapping_sub(s0[i]).wrapping_add(a0[i]);
                    }
                }
                (2, 1) => {
                    let (s0, s1, a0) = (col(self.sub[0]), col(self.sub[1]), col(self.add[0]));
                    for i in 0..HIDDEN {
                        out[i] = par[i].wrapping_sub(s0[i]).wrapping_sub(s1[i]).wrapping_add(a0[i]);
                    }
                }
                (2, 2) => {
                    let (s0, s1, a0, a1) = (col(self.sub[0]), col(self.sub[1]), col(self.add[0]), col(self.add[1]));
                    for i in 0..HIDDEN {
                        out[i] = par[i].wrapping_sub(s0[i]).wrapping_sub(s1[i]).wrapping_add(a0[i]).wrapping_add(a1[i]);
                    }
                }
                _ => {
                    *out = *par;
                    for &p in &self.sub[..self.n_sub as usize] {
                        sub_column_generic(out, col(p));
                    }
                    for &p in &self.add[..self.n_add as usize] {
                        add_column_generic(out, col(p));
                    }
                }
            }
        }
    }

    /// Allocating form of `apply_into`, for tests.
    #[cfg(test)]
    fn apply(&self, net: &Net, parent: &Acc, child: &Position, cache: &mut Cache) -> Acc {
        let mut acc = Acc { v: [[0; HIDDEN]; 2], ks: parent.ks };
        self.apply_into(net, parent, child, &mut acc, cache);
        acc
    }
}

/// One-off evaluation from scratch (debugging and cross-checks against the trainer).
pub fn evaluate_position(pos: &Position) -> i32 {
    let net = net();
    net.evaluate(&Acc::refresh(net, pos), pos.stm, pos.occupied().count_ones())
}

/// Per-search accumulator stack: entry `ply` belongs to the node at that ply.
pub struct Stack {
    /// The net this search plays with: the current one, unless a lab match gives each player its own.
    pub own_net: Option<&'static Net>,
    net: &'static Net,
    acc: Vec<Acc>,
    delta: Vec<Delta>,
    /// The position of every node (a king move can force a rebuild of one perspective, which needs the pieces).
    pos: Vec<Position>,
    valid: Vec<bool>,
    cache: Cache,
}

impl Stack {
    pub fn new(plies: usize) -> Stack {
        Stack { own_net: None, cache: Cache::new(net()), net: net(), acc: vec![Acc { v: [[0; HIDDEN]; 2], ks: [0; 2] }; plies], delta: vec![Delta::default(); plies], pos: Vec::new(), valid: vec![false; plies] }
    }

    /// Sets the root accumulator (only meaningful while NNUE is enabled).
    pub fn set_root(&mut self, pos: &Position) {
        self.net = self.own_net.unwrap_or_else(net);
        self.cache = Cache::new(self.net);
        self.acc[0] = Acc::refresh(self.net, pos);
        self.valid[0] = true;
        self.pos = vec![*pos; self.acc.len()];
    }

    /// Records the move that leads from `ply - 1` to `ply`; the accumulator is built on demand.
    pub fn push(&mut self, ply: usize, d: Delta, child: &Position) {
        self.delta[ply] = d;
        if d.king {
            self.pos[ply] = *child; // only a king move can need the pieces (bucket or mirror change)
        }
        self.valid[ply] = false;
    }

    pub fn push_null(&mut self, ply: usize, child: &Position) {
        self.push(ply, Delta::default(), child);
    }

    /// Static evaluation of the node at `ply`, in centipawns for the side to move.
    pub fn eval(&mut self, ply: usize, pos: &Position) -> i32 {
        let net = self.net;
        let mut first = ply;
        while !self.valid[first] {
            first -= 1; // ply 0 is always valid after set_root
        }
        for p in first + 1..=ply {
            let (done, rest) = self.acc.split_at_mut(p);
            self.delta[p].apply_into(net, &done[p - 1], &self.pos[p], &mut rest[0], &mut self.cache);
            self.valid[p] = true;
        }
        net.evaluate(&self.acc[ply], pos.stm, pos.occupied().count_ones())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::MoveList;

    fn random_net(seed: u64, kb: usize) -> Net {
        let mut s = seed | 1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 33) % 61) as i16 - 30
        };
        Net {
            feat: columns(&(0..768 * kb * HIDDEN).map(|_| next()).collect::<Vec<_>>()),
            bias: std::array::from_fn(|_| next()),
            kb,
            layout: if kb > 1 { kb_layout(kb) } else { [0; 32] },
            buckets: 8,
            out_w: columns(&(0..8 * 2 * HIDDEN).map(|_| next()).collect::<Vec<_>>()),
            fast_out: true,
            out_b: (0..8).map(|_| next()).collect(),
            layers: None,
        }
    }

    /// If a future net has an output weight outside [-128, 128] the fast dot product is silently skipped: make that visible.
    #[test]
    fn embedded_net_takes_the_fast_output_path() {
        assert!(net().fast_out, "the embedded net has an output weight outside [-128, 128]: the AVX2 dot product would not be used");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_dot_product_equals_the_generic_one_exactly() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        for round in 0..if cfg!(miri) { 8 } else { 2000 } {
            let mut us = [0i16; HIDDEN];
            let mut them = [0i16; HIDDEN];
            let mut w = vec![0i16; 2 * HIDDEN];
            for i in 0..HIDDEN {
                // values below 0, inside [0, 255] and above 255, plus the exact edges
                let pick = |r: u64| match r % 8 {
                    0 => 255,
                    1 => 0,
                    2 => -1,
                    3 => 256,
                    4 => i16::MAX,
                    5 => i16::MIN,
                    _ => (r % 600) as i16 - 150,
                };
                us[i] = pick(next(1 << 30));
                them[i] = pick(next(1 << 30));
            }
            for x in w.iter_mut() {
                *x = match (round + next(7) as usize) % 5 {
                    0 => 128,
                    1 => -128,
                    _ => next(257) as i16 - 128,
                };
            }
            let w = columns(&w);
            let (a, b) = (screlu_dot_generic(&us, &them, &w), unsafe { screlu_dot_avx2(&us, &them, &w) });
            assert_eq!(a, b, "round {round}");
            #[cfg(all(target_feature = "avx512bw", target_feature = "avx512vnni"))]
            assert_eq!(a, unsafe { screlu_dot_avx512(&us, &them, &w) }, "round {round}");
        }
    }

    fn walk(net: &Net, pos: &Position, acc: &Acc, depth: u32, checked: &mut u32, cache: &mut Cache) {
        if depth == 0 {
            return;
        }
        let mut list = MoveList::new();
        pos.pseudo_moves(&mut list);
        for &m in list.as_slice() {
            let child = pos.make(m);
            if child.is_attacked(child.king_sq(pos.stm), pos.stm ^ 1) {
                continue;
            }
            let inc = Delta::of_move(pos, m).apply(net, acc, &child, cache);
            let scratch = Acc::refresh(net, &child);
            assert!(inc.v == scratch.v, "accumulator mismatch after {} in {}", m.to_uci(), pos.to_fen());
            *checked += 1;
            walk(net, &child, &inc, depth - 1, checked, cache);
        }
    }

    #[test]
    fn incremental_accumulator_matches_refresh() {
        crate::bitboard::init();
        let net = random_net(42, 1);
        let (mut checked, mut cache) = (0, Cache::new(&net));
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", // castling, captures
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", // promotions
            "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",                  // en passant
        ] {
            let pos = Position::from_fen(fen).unwrap();
            walk(&net, &pos, &Acc::refresh(&net, &pos), 3, &mut checked, &mut cache);
        }
        assert!(checked > 10_000);
    }

    /// Flips a FEN vertically and swaps colours: the same position seen from the other side.
    fn mirror(fen: &str) -> String {
        let f: Vec<&str> = fen.split(' ').collect();
        let ranks: Vec<String> = f[0]
            .split('/')
            .rev()
            .map(|r| r.chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect())
            .collect();
        let stm = if f[1] == "w" { "b" } else { "w" };
        let castling: String = if f[2] == "-" {
            "-".into()
        } else {
            let mut c: Vec<char> = f[2].chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect();
            c.sort_by_key(|c| "KQkq".find(*c).unwrap());
            c.into_iter().collect()
        };
        let ep = if f[3] == "-" {
            "-".to_string()
        } else {
            let b = f[3].as_bytes();
            format!("{}{}", b[0] as char, 9 - (b[1] - b'0'))
        };
        format!("{} {} {} {} {} {}", ranks.join("/"), stm, castling, ep, f[4], f[5])
    }

    #[test]
    fn colour_flipped_position_evaluates_the_same() {
        crate::bitboard::init();
        let net = random_net(7, 1);
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ] {
            let a = Position::from_fen(fen).unwrap();
            let b = Position::from_fen(&mirror(fen)).unwrap();
            assert_eq!(net.evaluate(&Acc::refresh(&net, &a), a.stm, a.occupied().count_ones()), net.evaluate(&Acc::refresh(&net, &b), b.stm, b.occupied().count_ones()), "{fen}");
        }
    }

    #[test]
    fn dispatched_paths_equal_generic() {
        crate::bitboard::init();
        let net = random_net(11, 1);
        let pos = Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        let acc = Acc::refresh(&net, &pos);
        for pieces in [2, 5, 17, 32] {
            assert_eq!(net.evaluate(&acc, WHITE, pieces), net.evaluate_generic(&acc, WHITE, pieces));
        }
        let (mut a, mut b) = ([5i16; HIDDEN], [5i16; HIDDEN]);
        add_column(&mut a, net.column(100));
        add_column_generic(&mut b, net.column(100));
        sub_column_generic(&mut a, net.column(7));
        sub_column_generic(&mut b, net.column(7));
        assert!(a == b);
    }

    #[test]
    fn fused_apply_equals_a_full_refresh_on_every_legal_move() {
        crate::bitboard::init();
        let net = random_net(23, 1);
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", // castling, captures, ep-ready
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", // promotions and promotion captures
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", // en passant
        ] {
            let pos = Position::from_fen(fen).unwrap();
            let acc = Acc::refresh(&net, &pos);
            for &m in pos.legal_moves().as_slice() {
                let child = pos.make(m);
                let fused = Delta::of_move(&pos, m).apply(&net, &acc, &child, &mut Cache::new(&net));
                assert!(fused.v == Acc::refresh(&net, &child).v, "{fen} {}", m.to_uci());
            }
        }
    }

    /// The same checks on a king-bucketed, mirrored net (every king move may rebuild one perspective).
    #[test]
    fn king_bucketed_net_incremental_matches_refresh() {
        crate::bitboard::init();
        for kb in KB_COUNTS {
        let net = random_net(5 + kb as u64, kb);
        let (mut checked, mut cache) = (0, Cache::new(&net));
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", // castling moves the king across the mirror axis
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k3/8/8/8/8/8/3PPP2/R3K2R w KQ - 0 1", // king on e1 (mirrored), castling both ways
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            walk(&net, &pos, &Acc::refresh(&net, &pos), 3, &mut checked, &mut cache);
        }
        assert!(checked > 10_000);
        }
    }

    #[test]
    fn king_bucketed_net_colour_flip_and_stack_agree() {
        crate::bitboard::init();
        for kb in KB_COUNTS {
        let net = random_net(9 + kb as u64, kb);
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
        ] {
            let a = Position::from_fen(fen).unwrap();
            let b = Position::from_fen(&mirror(fen)).unwrap();
            assert_eq!(net.evaluate(&Acc::refresh(&net, &a), a.stm, a.occupied().count_ones()), net.evaluate(&Acc::refresh(&net, &b), b.stm, b.occupied().count_ones()), "{fen}");
        }
        }
    }

    #[test]
    fn embedded_net_loads() {
        assert!(Net::from_bytes(NET_BYTES).is_ok());
    }
}
