//! Pseudo-legal generation plus a legality filter, and perft.
use crate::bitboard::*;
use crate::board::*;

pub struct MoveList {
    moves: [Move; 256],
    len: usize,
}

impl MoveList {
    pub fn new() -> MoveList {
        MoveList { moves: [Move(0); 256], len: 0 }
    }
    #[inline]
    pub fn push(&mut self, m: Move) {
        self.moves[self.len & 255] = m; // 218 moves at most in a real game, about 240 with any 16 pieces: the mask only spares the bounds check
        self.len += 1;
    }
    pub fn len(&self) -> usize {
        self.len
    }
    /// Removes the move at `i`; the last one takes its place.
    pub fn swap_remove(&mut self, i: usize) {
        self.len -= 1;
        self.moves[i] = self.moves[self.len];
    }
    pub fn truncate(&mut self, len: usize) {
        self.len = len;
    }
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }
}

/// Scores of a move list, with room for the vector code to read past the end.
pub struct Scores([i32; 256 + LANES]);

#[cfg(target_feature = "avx2")]
const LANES: usize = 8;
#[cfg(not(target_feature = "avx2"))]
const LANES: usize = 4;

impl Scores {
    pub fn new() -> Scores {
        Scores([0; 256 + LANES])
    }

    /// To be called once the `len` scores are written: what follows them must never win.
    pub fn close(&mut self, len: usize) {
        self.0[len..len + LANES].fill(i32::MIN);
    }

    /// Index of the best score among `from..len`, the last one when several are equal. This is a fifth of the search time in plain code.
    #[inline(always)]
    pub fn best(&self, from: usize, len: usize) -> usize {
        debug_assert!(from < len && len <= 256 && self.0[len] == i32::MIN);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        // SAFETY: AVX2 is enabled for the whole build; the reads stop at most LANES - 1 past `len`, inside the array.
        return unsafe {
            use std::arch::x86_64::*;
            let at = |i: usize| _mm256_loadu_si256(self.0.as_ptr().add(i) as *const __m256i);
            let mut m = at(from);
            let mut last = from;
            while last + LANES < len {
                last += LANES;
                m = _mm256_max_epi32(m, at(last));
            }
            let h = _mm_max_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
            let h = _mm_max_epi32(h, _mm_shuffle_epi32(h, 0b01_00_11_10));
            let h = _mm_max_epi32(h, _mm_shuffle_epi32(h, 0b10_11_00_01));
            let top = _mm256_broadcastd_epi32(h);
            loop {
                let eq = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(at(last), top))) as u32;
                if eq != 0 {
                    break last + 31 - eq.leading_zeros() as usize;
                }
                last -= LANES;
            }
        };
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        // SAFETY: SSE2 is part of x86-64; the reads stop at most LANES - 1 past `len`, inside the array.
        return unsafe {
            use std::arch::x86_64::*;
            let at = |i: usize| _mm_loadu_si128(self.0.as_ptr().add(i) as *const __m128i);
            let max = |a: __m128i, b: __m128i| {
                let gt = _mm_cmpgt_epi32(a, b);
                _mm_or_si128(_mm_and_si128(gt, a), _mm_andnot_si128(gt, b))
            };
            let mut m = at(from);
            let mut last = from;
            while last + LANES < len {
                last += LANES;
                m = max(m, at(last));
            }
            m = max(m, _mm_shuffle_epi32(m, 0b01_00_11_10));
            let top = _mm_shuffle_epi32(max(m, _mm_shuffle_epi32(m, 0b10_11_00_01)), 0);
            loop {
                let eq = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(at(last), top))) as u32;
                if eq != 0 {
                    break last + 31 - eq.leading_zeros() as usize;
                }
                last -= LANES;
            }
        };
        #[cfg(not(target_arch = "x86_64"))]
        (from..len).max_by_key(|&j| self.0[j]).unwrap()
    }
}

impl std::ops::Index<usize> for Scores {
    type Output = i32;
    #[inline(always)]
    fn index(&self, i: usize) -> &i32 {
        &self.0[i]
    }
}

impl std::ops::IndexMut<usize> for Scores {
    #[inline(always)]
    fn index_mut(&mut self, i: usize) -> &mut i32 {
        &mut self.0[i]
    }
}

impl Position {
    pub fn pseudo_moves(&self, list: &mut MoveList) {
        self.gen_pseudo(list, true, true, !0, None);
    }

    /// Captures, en passant and promotions.
    pub fn pseudo_captures(&self, list: &mut MoveList) {
        self.gen_pseudo(list, true, false, !0, None);
    }

    /// The other moves.
    #[cfg(test)]
    pub fn pseudo_quiets(&self, list: &mut MoveList) {
        self.gen_pseudo(list, false, true, !0, None);
    }

    /// The quiet moves that give check, in the order of `gen_pseudo`: only the pieces and the squares that can give one are looked at.
    pub fn quiet_checks(&self, list: &mut MoveList, map: &CheckMap) {
        let us = self.stm;
        let (occ, own) = (self.occupied(), self.colors[us]);
        let (up, start_rank, promo_rank): (i32, usize, usize) = if us == WHITE { (8, 1, 6) } else { (-8, 6, 1) };
        let mut add = |m: Move| {
            if self.gives_check_with(m, map) {
                list.push(m);
            }
        };
        let direct = map.from[PAWN as usize] & !occ;
        let one_back = if us == WHITE { direct >> 8 } else { direct << 8 };
        let two_back = if us == WHITE { direct >> 16 } else { direct << 16 };
        let mut pawns = self.pieces[PAWN as usize] & own & (one_back | two_back | map.screen) & !(0xFFu64 << (8 * promo_rank));
        while pawns != 0 {
            let from = pawns.trailing_zeros() as usize;
            pawns &= pawns - 1;
            let one = (from as i32 + up) as usize;
            if occ & (1u64 << one) == 0 {
                add(Move::new(from, one, F_QUIET));
                let two = (one as i32 + up) as usize;
                if from / 8 == start_rank && occ & (1u64 << two) == 0 {
                    add(Move::new(from, two, F_DOUBLE));
                }
            }
        }
        for pt in [KNIGHT, BISHOP, ROOK, QUEEN, KING] {
            let mut bb = self.pieces[pt as usize] & own;
            while bb != 0 {
                let from = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                let screen = map.screen & (1u64 << from) != 0;
                let targets = !occ & if screen { !0 } else { map.from[pt as usize] };
                if targets == 0 {
                    continue;
                }
                let mut t = targets & match pt {
                    KNIGHT => KNIGHT_ATT[from],
                    BISHOP => bishop_attacks(from, occ),
                    ROOK => rook_attacks(from, occ),
                    QUEEN => bishop_attacks(from, occ) | rook_attacks(from, occ),
                    _ => KING_ATT[from],
                };
                while t != 0 {
                    let to = t.trailing_zeros() as usize;
                    t &= t - 1;
                    add(Move::new(from, to, F_QUIET));
                }
            }
        }
        if self.castling & if us == WHITE { WK | WQ } else { BK | BQ } != 0 {
            let from = list.len();
            self.castles(list, None);
            let mut n = from;
            for k in from..list.len() {
                let m = list.as_slice()[k];
                if self.gives_check(m) {
                    list.as_mut_slice()[n] = m;
                    n += 1;
                }
            }
            list.truncate(n);
        }
    }

    /// Captures or quiet moves for the search, which knows the squares its opponent attacks (`danger`) and, in check, where a piece other than the king
    /// must go (`block`, see `evasion_squares`): the king does not enter an attacked square, and the others do not leave it in check. Pins are still left
    /// to the caller.
    pub fn pseudo_useful(&self, list: &mut MoveList, captures: bool, block: Bb, danger: Bb) {
        self.gen_pseudo(list, captures, !captures, block, Some(danger));
    }

    /// In check: the square of the piece that gives it and those between it and the king; nothing against two at once, only the king can move.
    pub fn evasion_squares(&self) -> Bb {
        let (king, them, occ) = (self.king_sq(self.stm), self.stm ^ 1, self.occupied());
        let (theirs, queens) = (self.colors[them], self.pieces[QUEEN as usize]);
        let (diag, line) = (bishop_attacks(king, occ), rook_attacks(king, occ));
        let d = diag & (self.pieces[BISHOP as usize] | queens) & theirs;
        let l = line & (self.pieces[ROOK as usize] | queens) & theirs;
        let near = (KNIGHT_ATT[king] & self.pieces[KNIGHT as usize] | PAWN_ATT[self.stm][king] & self.pieces[PAWN as usize]) & theirs;
        let all = d | l | near;
        if all.count_ones() != 1 {
            return 0;
        }
        let sq = all.trailing_zeros() as usize;
        all | if d != 0 { diag & bishop_attacks(sq, occ) } else if l != 0 { line & rook_attacks(sq, occ) } else { 0 }
    }

    fn gen_pseudo(&self, list: &mut MoveList, captures: bool, quiets: bool, block: Bb, danger: Option<Bb>) {
        let (us, them) = (self.stm, self.stm ^ 1);
        let occ = self.occupied();
        let own = self.colors[us];
        let enemy = self.colors[them];
        let (up, start_rank, promo_rank): (i32, usize, usize) = if us == WHITE { (8, 1, 6) } else { (-8, 6, 1) };

        let mut pawns = self.pieces[PAWN as usize] & own;
        if !quiets {
            // only the pawns that can take or promote: the squares from which a pawn attacks `prey`, and the last rank before promotion
            let prey = enemy | if self.ep != NO_EP { 1u64 << self.ep } else { 0 };
            let (a, h) = (prey & !0x0101_0101_0101_0101, prey & !0x8080_8080_8080_8080);
            pawns &= if us == WHITE { a >> 9 | h >> 7 } else { a << 7 | h << 9 } | 0xFFu64 << (8 * promo_rank);
        }
        while pawns != 0 {
            let from = pawns.trailing_zeros() as usize;
            pawns &= pawns - 1;
            let promo = from / 8 == promo_rank;
            let one = (from as i32 + up) as usize;
            if occ & (1u64 << one) == 0 {
                if promo {
                    for k in (0..4).rev().filter(|_| captures && block & (1u64 << one) != 0) {
                        list.push(Move::new(from, one, F_PROMO + k));
                    }
                } else if quiets {
                    if block & (1u64 << one) != 0 {
                        list.push(Move::new(from, one, F_QUIET));
                    }
                    let two = (one as i32 + up) as usize;
                    if from / 8 == start_rank && occ & (1u64 << two) == 0 && block & (1u64 << two) != 0 {
                        list.push(Move::new(from, two, F_DOUBLE));
                    }
                }
            }
            if !captures {
                continue;
            }
            let mut caps = PAWN_ATT[us][from] & enemy & block;
            while caps != 0 {
                let to = caps.trailing_zeros() as usize;
                caps &= caps - 1;
                if promo {
                    for k in (0..4).rev() {
                        list.push(Move::new(from, to, F_PROMO + 4 + k));
                    }
                } else {
                    list.push(Move::new(from, to, F_CAPTURE));
                }
            }
            if self.ep != NO_EP && PAWN_ATT[us][from] & (1u64 << self.ep) != 0 {
                list.push(Move::new(from, self.ep as usize, F_EP));
            }
        }

        let targets = if captures { enemy } else { 0 } | if quiets { !occ } else { 0 };
        for pt in [KNIGHT, BISHOP, ROOK, QUEEN, KING] {
            let targets = targets & if pt == KING { !danger.unwrap_or(0) } else { block };
            let mut bb = self.pieces[pt as usize] & own;
            while bb != 0 {
                let from = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                let att = match pt {
                    KNIGHT => KNIGHT_ATT[from],
                    BISHOP => bishop_attacks(from, occ),
                    ROOK => rook_attacks(from, occ),
                    QUEEN => bishop_attacks(from, occ) | rook_attacks(from, occ),
                    _ => KING_ATT[from],
                } & targets;
                let mut t = att;
                while t != 0 {
                    let to = t.trailing_zeros() as usize;
                    t &= t - 1;
                    let flag = if enemy & (1u64 << to) != 0 { F_CAPTURE } else { F_QUIET };
                    list.push(Move::new(from, to, flag));
                }
            }
        }

        if quiets && block == !0 {
            self.castles(list, danger);
        }
    }

    /// Castling: the rights guarantee king and rook are on their home squares.
    fn castles(&self, list: &mut MoveList, danger: Option<Bb>) {
        let (us, them, occ) = (self.stm, self.stm ^ 1, self.occupied());
        let base = if us == WHITE { 0 } else { 56 };
        let (k_right, q_right) = if us == WHITE { (WK, WQ) } else { (BK, BQ) };
        let king = base + 4;
        let hit = |sq: usize| danger.map_or_else(|| self.is_attacked(sq, them), |d| d & (1u64 << sq) != 0);
        if self.castling & (k_right | q_right) != 0 && !hit(king) {
            if self.castling & k_right != 0
                && occ & (0x60u64 << base) == 0
                && !hit(base + 5)
                && !hit(base + 6)
            {
                list.push(Move::new(king, base + 6, F_KCASTLE));
            }
            if self.castling & q_right != 0
                && occ & (0x0Eu64 << base) == 0
                && !hit(base + 3)
                && !hit(base + 2)
            {
                list.push(Move::new(king, base + 2, F_QCASTLE));
            }
        }
    }

    /// Would `pseudo_moves` produce this move? For a move that comes from the hash table, where another position may have left it.
    pub fn is_pseudo_legal(&self, m: Move) -> bool {
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        let (us, occ, dst) = (self.stm, self.occupied(), 1u64 << to);
        let (own, enemy) = (self.colors[us], self.colors[us ^ 1]);
        if own & (1u64 << from) == 0 || own & dst != 0 {
            return false;
        }
        if matches!(flag, F_KCASTLE | F_QCASTLE | F_EP) {
            let mut all = MoveList::new();
            self.pseudo_moves(&mut all);
            return all.as_slice().contains(&m); // rare
        }
        let capture = enemy & dst != 0;
        if self.mailbox[from] == PAWN {
            let (up, start, last): (i32, usize, usize) = if us == WHITE { (8, 1, 7) } else { (-8, 6, 0) };
            if m.is_promo() != (to / 8 == last) || (flag & F_CAPTURE != 0) != capture {
                return false;
            }
            let one = from as i32 + up;
            return match flag {
                F_DOUBLE => from / 8 == start && to as i32 == one + up && occ & (dst | 1u64 << one) == 0,
                _ if capture => (m.is_promo() || flag == F_CAPTURE) && PAWN_ATT[us][from] & dst != 0,
                _ => (m.is_promo() || flag == F_QUIET) && to as i32 == one,
            };
        }
        flag == if capture { F_CAPTURE } else { F_QUIET }
            && dst & match self.mailbox[from] {
                KNIGHT => KNIGHT_ATT[from],
                BISHOP => bishop_attacks(from, occ),
                ROOK => rook_attacks(from, occ),
                QUEEN => bishop_attacks(from, occ) | rook_attacks(from, occ),
                _ => KING_ATT[from],
            } != 0
    }

    pub fn legal_moves(&self) -> MoveList {
        let mut pseudo = MoveList::new();
        self.pseudo_moves(&mut pseudo);
        let mut legal = MoveList::new();
        for &m in pseudo.as_slice() {
            let child = self.make(m);
            if !child.is_attacked(child.king_sq(self.stm), self.stm ^ 1) {
                legal.push(m);
            }
        }
        legal
    }
}

pub fn perft(p: &Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = p.legal_moves();
    if depth == 1 {
        return moves.len() as u64;
    }
    moves.as_slice().iter().map(|&m| perft(&p.make(m), depth - 1)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(fen: &str, expected: &[u64]) {
        init();
        let p = Position::from_fen(fen).unwrap();
        for (i, &n) in expected.iter().enumerate() {
            assert_eq!(perft(&p, i as u32 + 1), n, "{fen} depth {}", i + 1);
        }
    }

    fn hashes_match(p: &Position, depth: u32) {
        assert_eq!(p.hash, p.compute_hash());
        if depth > 0 {
            for &m in p.legal_moves().as_slice() {
                hashes_match(&p.make(m), depth - 1);
            }
        }
    }

    #[test]
    fn incremental_hash_matches_recomputed() {
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ] {
            hashes_match(&Position::from_fen(fen).unwrap(), 3);
        }
    }

    fn see(fen: &str, uci: &str, threshold: i32) -> bool {
        init();
        let p = Position::from_fen(fen).unwrap();
        let m = p.legal_moves().as_slice().iter().copied().find(|m| m.to_uci() == uci).unwrap();
        p.see(m, threshold, !0)
    }

    /// The knight that guards c4 is pinned to e8 by the rook, not to f8; in the last one the rook that pins is the piece that takes.
    #[test]
    fn a_pinned_piece_takes_no_part_in_an_exchange() {
        crate::bitboard::init();
        for (fen, uci, wins) in [
            ("4k3/8/8/4n3/2p5/8/4R3/2Q1K3 w - - 0 1", "c1c4", true),
            ("5k2/8/8/4n3/2p5/8/4R3/2Q1K3 w - - 0 1", "c1c4", false),
            ("4k3/8/2n5/4p3/8/8/4R3/4K3 w - - 0 1", "e2e5", false),
            ("4k3/4n3/2p5/2R1p3/8/8/4R3/4K3 w - - 0 1", "c5c6", false),
        ] {
            let p = Position::from_fen(fen).unwrap();
            let m = p.legal_moves().as_slice().iter().copied().find(|m| m.to_uci() == uci).unwrap();
            assert_eq!(p.see(m, 0, !0), wins, "{fen} {uci}");
        }
    }

    #[test]
    fn see_basics() {
        // free pawn
        assert!(see("k7/8/8/3p4/4P3/8/8/K7 w - - 0 1", "e4d5", 100));
        assert!(!see("k7/8/8/3p4/4P3/8/8/K7 w - - 0 1", "e4d5", 101));
        // pawn trade: even
        assert!(see("k7/8/2p5/3p4/4P3/8/8/K7 w - - 0 1", "e4d5", 0));
        assert!(!see("k7/8/2p5/3p4/4P3/8/8/K7 w - - 0 1", "e4d5", 1));
        // queen for a defended pawn: loses
        assert!(!see("k7/8/2p5/3p4/8/8/8/K2Q4 w - - 0 1", "d1d5", 0));
        // x-ray: the second white rook recaptures through the first (+100 -500 +500)
        assert!(see("k7/3r4/8/3p4/8/8/3R4/K2R4 w - - 0 1", "d2d5", 100));
        assert!(!see("k7/3r4/8/3p4/8/8/3R4/K2R4 w - - 0 1", "d2d5", 101));
        // single rook, same defender: loses the exchange
        assert!(!see("k7/3r4/8/3p4/8/8/3R4/K7 w - - 0 1", "d2d5", 0));
    }

    #[test]
    fn startpos() {
        check(START_FEN, &[20, 400, 8902, 197281, 4865609]);
    }
    #[test]
    fn kiwipete() {
        check("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &[48, 2039, 97862, 4085603]);
    }
    #[test]
    fn position3() {
        check("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43238, 674624, 11030083]);
    }
    #[test]
    fn position4() {
        check("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", &[6, 264, 9467, 422333]);
    }
    #[test]
    fn position5() {
        check("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", &[44, 1486, 62379, 2103487]);
    }
    #[test]
    fn position6() {
        check("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", &[46, 2079, 89890, 3894594]);
    }
}

#[cfg(test)]
mod pseudo_legal {
    use super::*;
    #[test]
    fn is_pseudo_legal_equals_the_generator_for_every_code() {
        let mut r = 0x1357_9BDF_0246_8ACEu64;
        let mut starts: Vec<Position> = ["r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1"]
            .iter().map(|f| Position::from_fen(f).unwrap()).collect();
        starts.push(Position::startpos());
        for game in 0..24 {
            let mut p = starts[game % 4];
            for _ in 0..40 {
                let mut all = MoveList::new();
                p.pseudo_moves(&mut all);
                let mut known = vec![false; 65536];
                all.as_slice().iter().for_each(|m| known[m.0 as usize] = true);
                for code in 0..=65535u16 {
                    assert_eq!(p.is_pseudo_legal(Move(code)), known[code as usize], "{} {} flag {}", p.to_fen(), Move(code).to_uci(), code >> 12);
                }
                // the two stages of the search make the same moves
                let mut parts = MoveList::new();
                p.pseudo_captures(&mut parts);
                assert!(parts.as_slice().iter().all(|m| m.flag() & F_CAPTURE != 0 || m.is_promo()));
                p.pseudo_quiets(&mut parts);
                parts.as_mut_slice().sort_by_key(|m| m.0);
                all.as_mut_slice().sort_by_key(|m| m.0);
                assert!(parts.as_slice() == all.as_slice(), "{}", p.to_fen());
                let legal = p.legal_moves();
                if legal.len() == 0 {
                    break;
                }
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                p = p.make(legal.as_slice()[(r % legal.len() as u64) as usize]);
            }
        }
    }
}

#[cfg(test)]
mod scores {
    use super::*;
    #[test]
    fn best_is_the_last_of_the_largest() {
        let mut r = 0x2468_ACE1_3579_BDF1u64;
        let mut next = |n: u64| {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            (r >> 11) % n
        };
        for round in 0..if cfg!(miri) { 60 } else { 20_000 } {
            let len = if round < 300 { 256 - round % 40 } else { 1 + next(60) as usize };
            let spread = [2, 5, 1000, 1 << 31][round % 4]; // small spreads give many equal scores
            let mut s = Scores::new();
            for i in 0..len {
                s[i] = next(spread) as i32 - (spread / 2) as i32;
            }
            s.close(len);
            for from in [0, len / 3, len - 1] {
                assert_eq!(s.best(from, len), (from..len).max_by_key(|&j| s[j]).unwrap(), "from {from}, {len} scores");
            }
        }
    }
}

#[cfg(test)]
mod same_moves {
    use super::*;

    fn list(f: impl Fn(&mut MoveList)) -> Vec<Move> {
        let mut l = MoveList::new();
        f(&mut l);
        l.as_slice().to_vec()
    }

    /// Plays a random game of at most 160 moves from each position of `starts`. At every position, the ways of the search to make, test and play its moves
    /// must agree with the plain ones: the complete list, the legal moves, the check test on every move, and the hash computed from nothing.
    /// Counts the positions, those in check, those in check from two pieces, the en passant captures and the castlings.
    fn compare(starts: &[String]) -> [u32; 5] {
        let mut z = 0x1234_5678_9ABC_DEF1u64;
        let mut random = move |n: usize| {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            (z >> 20) as usize % n
        };
        let mut count = [0; 5];
        for fen in starts {
            let mut p = Position::from_fen(fen).unwrap();
            for _ in 0..160 {
                let here = p.to_fen();
                let legal = p.legal_moves().as_slice().to_vec();
                let pseudo = list(|l| p.pseudo_moves(l));
                let noisy = |m: &Move| m.flag() & F_CAPTURE != 0 || m.is_promo();
                let (captures, quiets): (Vec<Move>, Vec<Move>) = pseudo.iter().partition(|m| noisy(m));
                assert_eq!(list(|l| p.pseudo_captures(l)), captures, "captures, {here}");
                assert_eq!(list(|l| p.pseudo_quiets(l)), quiets, "quiet moves, {here}");

                // the quiet checks, in the same order as when every quiet move was tested, and right for every legal move
                let map = p.check_map();
                let checks = list(|l| p.quiet_checks(l, &map));
                assert_eq!(checks, quiets.iter().copied().filter(|&m| p.gives_check_with(m, &map)).collect::<Vec<_>>(), "checks, {here}");
                for m in quiets.iter().filter(|m| legal.contains(m)) {
                    assert_eq!(checks.contains(m), p.make(*m).in_check(), "check {}, {here}", m.to_uci());
                }

                // the lists of the search keep the order of the complete list and lose no legal move
                let in_check = p.in_check();
                let block = if in_check { p.evasion_squares() } else { !0 };
                let danger = p.attacks_of(p.stm ^ 1);
                for (taking, all) in [(true, &captures), (false, &quiets)] {
                    let useful = list(|l| p.pseudo_useful(l, taking, block, danger));
                    let mut rest = all.iter();
                    assert!(useful.iter().all(|m| rest.any(|x| x == m)), "another order, {here}");
                    let only_legal = |l: &[Move]| l.iter().copied().filter(|m| legal.contains(m)).collect::<Vec<_>>();
                    assert_eq!(only_legal(&useful), only_legal(all), "a legal move is missing, {here}");
                }

                for &m in &pseudo {
                    assert_eq!(p.hash_after(m), p.make(m).compute_hash(), "hash after {}, {here}", m.to_uci());
                    assert!(in_check || p.may_expose(m) || legal.contains(&m), "{} exposes the king, {here}", m.to_uci());
                    count[3] += (m.flag() == F_EP) as u32;
                    count[4] += (m.flag() == F_KCASTLE || m.flag() == F_QCASTLE) as u32;
                }
                count[0] += 1;
                count[1] += in_check as u32;
                count[2] += (block == 0) as u32;
                if legal.is_empty() || p.halfmove > 99 {
                    break;
                }
                // a check more often than by chance, so that the rare cases come up
                let checking: Vec<Move> = legal.iter().copied().filter(|&m| p.make(m).in_check()).collect();
                let from = if !checking.is_empty() && random(3) == 0 { &checking } else { &legal };
                p = p.make(from[random(from.len())]);
            }
        }
        count
    }

    /// Positions rich in castlings, promotions, pins and en passant captures, each one `n` times.
    fn odd_positions(n: usize) -> Vec<String> {
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k2r/8/8/8/8/8/8/R3K3 w Qk - 0 1",
            "r3k3/8/8/8/8/8/8/4K2R b Kq - 0 1",
            "3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1",
        ];
        fens.iter().flat_map(|f| vec![f.to_string(); n]).collect()
    }

    #[test]
    fn the_search_makes_the_moves_of_the_plain_generator() {
        let n = if cfg!(miri) { 1 } else { 60 };
        let mut starts = odd_positions(n);
        // a knight before a rook or a bishop: checks from two pieces, too rare elsewhere
        for fen in ["4k3/8/8/8/4N3/8/8/K3R3 w - - 0 1", "k7/8/8/3N4/8/8/6B1/K7 w - - 0 1", "k3r3/8/8/4n3/8/2b5/3n4/4K3 b - - 0 1"] {
            starts.extend(vec![fen.to_string(); 4 * n]);
        }
        let count = compare(&starts);
        assert!(cfg!(miri) || count.iter().all(|&n| n > 50), "a case is too rare: {count:?}");
    }

    /// The same from the openings of the matches, 628,121 positions: `cargo test --release openings_of_the_matches -- --ignored --nocapture`.
    /// RICTUS_TOOLS: the folder that holds `books`, like for `rictus lab`.
    #[test]
    #[ignore = "reads the opening book of the matches"]
    fn the_same_from_the_openings_of_the_matches() {
        let file = format!("{}/books/UHO_4060_v4.epd", std::env::var("RICTUS_TOOLS").unwrap_or("../chess-tools".into()));
        let book = std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{file}: {e}"));
        let mut starts: Vec<String> = book.lines().step_by(60).map(|l| l.split(" c").next().unwrap().trim().to_string()).collect();
        starts.extend(odd_positions(60));
        let [positions, in_check, double, en_passant, castlings] = compare(&starts);
        println!("{positions} positions, {in_check} in check, {double} from two pieces, {en_passant} en passant captures, {castlings} castlings: no difference");
    }
}
