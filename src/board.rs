//! Position, FEN, move encoding and copy-make.
use crate::bitboard::*;
use crate::zobrist;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;
pub const PAWN: u8 = 0;
pub const KNIGHT: u8 = 1;
pub const BISHOP: u8 = 2;
pub const ROOK: u8 = 3;
pub const QUEEN: u8 = 4;
pub const KING: u8 = 5;
pub const NONE: u8 = 6;

// Castling rights bits.
pub const WK: u8 = 1;
pub const WQ: u8 = 2;
pub const BK: u8 = 4;
pub const BQ: u8 = 8;

pub const NO_EP: u8 = 64;

// Move flags (standard 4-bit encoding).
pub const F_QUIET: u16 = 0;
pub const F_DOUBLE: u16 = 1;
pub const F_KCASTLE: u16 = 2;
pub const F_QCASTLE: u16 = 3;
pub const F_CAPTURE: u16 = 4;
pub const F_EP: u16 = 5;
/// Promotion flags are 8 + piece offset (0=N,1=B,2=R,3=Q); +4 when capturing.
pub const F_PROMO: u16 = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Move(pub u16);

impl Move {
    #[inline]
    pub fn new(from: usize, to: usize, flag: u16) -> Move {
        Move(from as u16 | (to as u16) << 6 | flag << 12)
    }
    #[inline]
    pub fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline]
    pub fn to(self) -> usize {
        ((self.0 >> 6) & 63) as usize
    }
    #[inline]
    pub fn flag(self) -> u16 {
        self.0 >> 12
    }
    pub fn is_promo(self) -> bool {
        self.flag() >= F_PROMO
    }
    pub fn to_uci(self) -> String {
        let sq = |s: usize| format!("{}{}", (b'a' + (s % 8) as u8) as char, s / 8 + 1);
        let promo = if self.is_promo() { ["n", "b", "r", "q"][(self.flag() & 3) as usize] } else { "" };
        format!("{}{}{}", sq(self.from()), sq(self.to()), promo)
    }
}

const fn castle_mask() -> [u8; 64] {
    let mut m = [15u8; 64];
    m[0] = 15 & !WQ;
    m[4] = 15 & !(WK | WQ);
    m[7] = 15 & !WK;
    m[56] = 15 & !BQ;
    m[60] = 15 & !(BK | BQ);
    m[63] = 15 & !BK;
    m
}
/// Piece values of the static exchange evaluation: pawn, knight, bishop, rook, queen, king, empty.
pub const SEE_VAL: [i32; 7] = [100, 300, 300, 500, 900, 20000, 0];
const CASTLE_MASK: [u8; 64] = castle_mask();

#[derive(Clone, Copy)]
pub struct Position {
    pub pieces: [Bb; 6],
    pub colors: [Bb; 2],
    pub mailbox: [u8; 64],
    pub stm: usize,
    pub castling: u8,
    pub ep: u8,
    pub halfmove: u8,
    pub fullmove: u16,
    pub hash: u64,
}

/// See `Position::check_map`.
pub struct CheckMap {
    /// By piece type: the squares from which it checks the enemy king.
    pub from: [Bb; 6],
    /// Own pieces that may uncover a check when they leave (some do not: `gives_check` decides).
    pub screen: Bb,
}

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

impl Position {
    pub fn startpos() -> Position {
        Position::from_fen(START_FEN).unwrap()
    }

    pub fn from_fen(fen: &str) -> Result<Position, String> {
        init(); // every position starts here, so the attack tables are always ready
        let mut parts = fen.split_whitespace();
        let board = parts.next().ok_or("empty FEN")?;
        let mut p = Position {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [NONE; 64],
            stm: WHITE,
            castling: 0,
            ep: NO_EP,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
        };
        let ranks: Vec<&str> = board.split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("bad board: {board}"));
        }
        for (i, row) in ranks.iter().enumerate() {
            let (mut file, rank) = (0usize, 7 - i);
            for c in row.chars() {
                if let Some(d) = c.to_digit(10) {
                    file += d as usize;
                    continue;
                }
                let pt = match c.to_ascii_lowercase() {
                    'p' => PAWN,
                    'n' => KNIGHT,
                    'b' => BISHOP,
                    'r' => ROOK,
                    'q' => QUEEN,
                    'k' => KING,
                    _ => return Err(format!("bad piece '{c}'")),
                };
                if file > 7 {
                    return Err(format!("rank too long: {row}"));
                }
                p.put(if c.is_ascii_uppercase() { WHITE } else { BLACK }, pt, rank * 8 + file);
                file += 1;
            }
            if file != 8 {
                return Err(format!("rank wrong length: {row}"));
            }
        }
        for c in [WHITE, BLACK] {
            if (p.pieces[KING as usize] & p.colors[c]).count_ones() != 1 {
                return Err("each side needs exactly one king".into());
            }
            if p.colors[c].count_ones() > 16 {
                return Err("more than 16 pieces on one side".into()); // `MoveList` holds 256 moves, a crowd of queens has more
            }
        }
        if p.pieces[PAWN as usize] & 0xFF00_0000_0000_00FF != 0 {
            return Err("a pawn on the first or the last rank".into());
        }
        p.stm = match parts.next().unwrap_or("w") {
            "w" => WHITE,
            "b" => BLACK,
            s => return Err(format!("bad side '{s}'")),
        };
        for c in parts.next().unwrap_or("-").chars() {
            p.castling |= match c {
                'K' => WK,
                'Q' => WQ,
                'k' => BK,
                'q' => BQ,
                _ => 0,
            };
        }
        // A castling right only counts when king and rook are at home (a wrong one crashed the castling move).
        for (right, side, king, rook) in [(WK, WHITE, 4, 7), (WQ, WHITE, 4, 0), (BK, BLACK, 60, 63), (BQ, BLACK, 60, 56)] {
            let home = |piece: u8, sq: usize| p.mailbox[sq] == piece && p.colors[side] & (1u64 << sq) != 0;
            if !(home(KING, king) && home(ROOK, rook)) {
                p.castling &= !right;
            }
        }
        let ep = parts.next().unwrap_or("-");
        if ep != "-" {
            let b = ep.as_bytes();
            if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
                return Err(format!("bad ep '{ep}'"));
            }
            p.ep = (b[1] - b'1') * 8 + (b[0] - b'a');
        }
        // An en passant square only counts when the pawn that just advanced two is really there (a wrong one crashed the capture) and a pawn can take it.
        if p.ep != NO_EP {
            let (rank, pawn) = if p.stm == WHITE { (5, p.ep.wrapping_sub(8)) } else { (2, p.ep + 8) };
            let real = p.ep / 8 == rank
                && p.mailbox[p.ep as usize] == NONE
                && p.mailbox[pawn as usize] == PAWN
                && p.colors[p.stm ^ 1] & (1u64 << pawn) != 0
                && PAWN_ATT[p.stm ^ 1][p.ep as usize] & p.pieces[PAWN as usize] & p.colors[p.stm] != 0;
            if !real {
                p.ep = NO_EP;
            }
        }
        p.halfmove = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        p.fullmove = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1);
        p.hash = p.compute_hash();
        // The search assumes that the side to move cannot take the other king.
        if p.is_attacked(p.king_sq(p.stm ^ 1), p.stm) {
            return Err("the side not to move is in check".into());
        }
        Ok(p)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                let sq = rank * 8 + file;
                let pt = self.mailbox[sq];
                if pt == NONE {
                    empty += 1;
                    continue;
                }
                if empty > 0 {
                    s.push_str(&empty.to_string());
                    empty = 0;
                }
                let c = b"pnbrqk"[pt as usize] as char;
                s.push(if self.colors[WHITE] & (1u64 << sq) != 0 { c.to_ascii_uppercase() } else { c });
            }
            if empty > 0 {
                s.push_str(&empty.to_string());
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push_str(if self.stm == WHITE { " w " } else { " b " });
        if self.castling == 0 {
            s.push('-');
        } else {
            for (bit, c) in [(WK, 'K'), (WQ, 'Q'), (BK, 'k'), (BQ, 'q')] {
                if self.castling & bit != 0 {
                    s.push(c);
                }
            }
        }
        if self.ep == NO_EP {
            s.push_str(" - ");
        } else {
            s.push_str(&format!(" {}{} ", (b'a' + self.ep % 8) as char, self.ep / 8 + 1));
        }
        s.push_str(&format!("{} {}", self.halfmove, self.fullmove));
        s
    }

    /// Hash contribution of side to move, castling rights and en passant.
    fn state_hash(&self) -> u64 {
        let mut h = zobrist::CASTLING[self.castling as usize];
        if self.ep != NO_EP {
            h ^= zobrist::EP_FILE[(self.ep % 8) as usize];
        }
        if self.stm == BLACK {
            h ^= zobrist::SIDE;
        }
        h
    }

    /// The hash from scratch: for a new position, and for the tests of `hash_after`.
    pub fn compute_hash(&self) -> u64 {
        let mut h = self.state_hash();
        for color in [WHITE, BLACK] {
            for pt in 0..6 {
                let mut bb = self.pieces[pt] & self.colors[color];
                while bb != 0 {
                    h ^= zobrist::PIECE[color * 6 + pt][bb.trailing_zeros() as usize];
                    bb &= bb - 1;
                }
            }
        }
        h
    }

    /// Puts a piece on an empty square. The hash is left to the caller, like in `take_away`.
    #[inline(always)]
    fn put(&mut self, color: usize, pt: u8, sq: usize) {
        let b = 1u64 << sq;
        self.pieces[pt as usize] |= b;
        self.colors[color] |= b;
        self.mailbox[sq] = pt;
    }

    #[inline(always)]
    fn take_away(&mut self, color: usize, pt: u8, sq: usize) {
        let b = 1u64 << sq;
        self.pieces[pt as usize] &= !b;
        self.colors[color] &= !b;
        self.mailbox[sq] = NONE;
    }

    #[inline]
    pub fn occupied(&self) -> Bb {
        self.colors[0] | self.colors[1]
    }

    #[inline]
    pub fn king_sq(&self, color: usize) -> usize {
        (self.pieces[KING as usize] & self.colors[color]).trailing_zeros() as usize
    }

    /// Is `sq` attacked by any piece of color `by`?
    pub fn is_attacked(&self, sq: usize, by: usize) -> bool {
        let occ = self.occupied();
        let theirs = self.colors[by];
        let pc = |pt: u8| self.pieces[pt as usize] & theirs;
        PAWN_ATT[by ^ 1][sq] & pc(PAWN) != 0
            || KNIGHT_ATT[sq] & pc(KNIGHT) != 0
            || KING_ATT[sq] & pc(KING) != 0
            || bishop_attacks(sq, occ) & (pc(BISHOP) | pc(QUEEN)) != 0
            || rook_attacks(sq, occ) & (pc(ROOK) | pc(QUEEN)) != 0
    }

    /// Every square attacked by the pieces of color `by`.
    pub fn attacks_of(&self, by: usize) -> Bb {
        let (occ, own) = (self.occupied(), self.colors[by]);
        let pawns = self.pieces[PAWN as usize] & own;
        let (left, right) = (pawns & !0x0101_0101_0101_0101, pawns & !0x8080_8080_8080_8080);
        let mut att = if by == WHITE { left << 7 | right << 9 } else { left >> 9 | right >> 7 } | KING_ATT[self.king_sq(by)];
        let mut each = |mut bb: Bb, f: &dyn Fn(usize) -> Bb| {
            while bb != 0 {
                att |= f(bb.trailing_zeros() as usize);
                bb &= bb - 1;
            }
        };
        let queens = self.pieces[QUEEN as usize];
        each(self.pieces[KNIGHT as usize] & own, &|sq| KNIGHT_ATT[sq]);
        each((self.pieces[BISHOP as usize] | queens) & own, &|sq| bishop_attacks(sq, occ));
        each((self.pieces[ROOK as usize] | queens) & own, &|sq| rook_attacks(sq, occ));
        att
    }

    /// By type of a piece of the side to move: the squares where a less valuable enemy piece attacks it.
    pub fn lesser_attacks(&self) -> [Bb; 8] {
        let (occ, by) = (self.occupied(), self.stm ^ 1);
        let own = |piece: u8| self.pieces[piece as usize] & self.colors[by];
        let all = |mut bb: Bb, f: &dyn Fn(usize) -> Bb| {
            let mut att = 0;
            while bb != 0 {
                att |= f(bb.trailing_zeros() as usize);
                bb &= bb - 1;
            }
            att
        };
        let (left, right) = (own(PAWN) & !0x0101_0101_0101_0101, own(PAWN) & !0x8080_8080_8080_8080);
        let pawns = if by == WHITE { left << 7 | right << 9 } else { left >> 9 | right >> 7 };
        let minors = pawns | all(own(KNIGHT), &|sq| KNIGHT_ATT[sq]) | all(own(BISHOP), &|sq| bishop_attacks(sq, occ));
        let rooks = minors | all(own(ROOK), &|sq| rook_attacks(sq, occ));
        [0, pawns, pawns, minors, rooks, 0, 0, 0]
    }

    /// All pieces of both colors attacking `sq` given occupancy `occ`.
    fn attackers_to(&self, sq: usize, occ: Bb) -> Bb {
        let pc = |pt: u8| self.pieces[pt as usize];
        (PAWN_ATT[BLACK][sq] & pc(PAWN) & self.colors[WHITE])
            | (PAWN_ATT[WHITE][sq] & pc(PAWN) & self.colors[BLACK])
            | (KNIGHT_ATT[sq] & pc(KNIGHT))
            | (KING_ATT[sq] & pc(KING))
            | (bishop_attacks(sq, occ) & (pc(BISHOP) | pc(QUEEN)))
            | (rook_attacks(sq, occ) & (pc(ROOK) | pc(QUEEN)))
    }

    /// Does the exchange started by `m` on its target square win at least `threshold` centipawns for the mover? A piece pinned to its king takes no part as
    /// long as the pieces that pin are there; castling, en passant and promotions count as an even exchange. `threats`: squares the enemy attacks (at
    /// least): when it attacks neither end of the move, it has nothing to take back with, not even through the square left.
    pub fn see(&self, m: Move, threshold: i32, threats: Bb) -> bool {
        if m.flag() == F_EP || m.is_promo() || m.flag() == F_KCASTLE || m.flag() == F_QCASTLE {
            return threshold <= 0;
        }
        let (from, to) = (m.from(), m.to());
        let victim = SEE_VAL[self.mailbox[to] as usize];
        // The result is at most the captured piece and at least the captured piece minus the piece that took it.
        if victim < threshold {
            return false;
        }
        if victim - SEE_VAL[self.mailbox[from] as usize] >= threshold || threats & (1 << from | 1 << to) == 0 {
            return true;
        }
        self.exchange_reaches(from, to, threshold)
    }

    /// The pieces of a side that are pinned to its king, and the enemy pieces that pin them.
    fn pins(&self, side: usize) -> (Bb, Bb) {
        let (king, occ, own) = (self.king_sq(side), self.occupied(), self.colors[side]);
        let (mut pinned, mut by) = (0, 0);
        for (attacks, slider) in [(bishop_attacks as fn(usize, Bb) -> Bb, BISHOP), (rook_attacks, ROOK)] {
            let seen = attacks(king, occ);
            let enemy = (self.pieces[slider as usize] | self.pieces[QUEEN as usize]) & self.colors[side ^ 1] & !seen;
            if attacks(king, occ & !(seen & own)) & enemy == 0 {
                continue;
            }
            let mut near = seen & own;
            while near != 0 {
                let piece = near & near.wrapping_neg();
                near ^= piece;
                let behind = attacks(king, occ & !piece) & enemy;
                if behind != 0 {
                    pinned |= piece;
                    by |= behind;
                }
            }
        }
        (pinned, by)
    }

    /// The "swap list" of static exchange evaluation, written from its public description (chessprogramming wiki):
    /// play every capture on `to` with the cheapest attacker first, note the running balance, then go back through
    /// the list letting each side stop when going on would lose. The list starts at minus the threshold, so only its
    /// sign matters, and it is cut as soon as neither taking nor stopping can change that sign (same description).
    fn exchange_reaches(&self, from: usize, to: usize, threshold: i32) -> bool {
        let mut held = [None; 2]; // the pins of a side cost several lookups: only once it has a piece to take with
        let mut gain = [0i32; 33];
        let mut len = 0;
        gain[0] = SEE_VAL[self.mailbox[to] as usize] - threshold;
        let mut on_square = SEE_VAL[self.mailbox[from] as usize];
        let mut occ = self.occupied() & !(1u64 << from);
        let mut side = self.stm ^ 1;
        let diagonal_movers = self.pieces[BISHOP as usize] | self.pieces[QUEEN as usize];
        let straight_movers = self.pieces[ROOK as usize] | self.pieces[QUEEN as usize];
        let mut attackers = self.attackers_to(to, occ);
        loop {
            attackers &= occ;
            let mut own = attackers & self.colors[side];
            if own != 0 {
                let (pinned, by) = *held[side].get_or_insert_with(|| self.pins(side));
                if by & occ != 0 {
                    own &= !pinned;
                }
            }
            if own == 0 {
                break;
            }
            let (kind, bb) = (PAWN..=KING).map(|k| (k, own & self.pieces[k as usize])).find(|x| x.1 != 0).unwrap();
            // the king may only take last
            if kind == KING && attackers & self.colors[side ^ 1] != 0 {
                break;
            }
            len += 1;
            gain[len] = on_square - gain[len - 1];
            if gain[len].max(-gain[len - 1]) < 0 {
                break;
            }
            on_square = SEE_VAL[kind as usize];
            // The king's capture ends the exchange. shortcut: a slider uncovered behind the king is not seen, so that capture is
            // counted although it would be illegal; changing it changes play and needs its own SPRT.
            if kind == KING {
                break;
            }
            let gone = bb & bb.wrapping_neg();
            occ &= !gone;
            // only the line the piece stood on can uncover another attacker (a knight stands on neither)
            let sq = gone.trailing_zeros() as usize;
            let (files, ranks) = ((sq % 8).abs_diff(to % 8), (sq / 8).abs_diff(to / 8));
            if files == ranks {
                attackers |= bishop_attacks(to, occ) & diagonal_movers;
            } else if files == 0 || ranks == 0 {
                attackers |= rook_attacks(to, occ) & straight_movers;
            }
            side ^= 1;
        }
        while len > 0 {
            gain[len - 1] = gain[len - 1].min(-gain[len]);
            len -= 1;
        }
        gain[0] >= 0
    }

    pub fn in_check(&self) -> bool {
        self.is_attacked(self.king_sq(self.stm), self.stm ^ 1)
    }

    /// What `gives_check_with` needs about the enemy king, worth computing once when many moves of the position are tested.
    pub fn check_map(&self) -> CheckMap {
        let (us, occ) = (self.stm, self.occupied());
        let king = self.king_sq(us ^ 1);
        let (own, queens) = (self.colors[us], self.pieces[QUEEN as usize]);
        let (diag, line) = (bishop_attacks(king, occ), rook_attacks(king, occ));
        // our sliders that would see the king if our own pieces next to it on their lines were not there
        let behind_diag = bishop_attacks(king, occ & !(diag & own)) & (self.pieces[BISHOP as usize] | queens) & own;
        let behind_line = rook_attacks(king, occ & !(line & own)) & (self.pieces[ROOK as usize] | queens) & own;
        let screen = if behind_diag != 0 { diag & own } else { 0 } | if behind_line != 0 { line & own } else { 0 };
        CheckMap { from: [PAWN_ATT[us ^ 1][king], KNIGHT_ATT[king], diag, line, diag | line, 0], screen }
    }

    /// Same answer as `gives_check`, from the map of the position.
    #[inline]
    pub fn gives_check_with(&self, m: Move, map: &CheckMap) -> bool {
        if map.screen & (1u64 << m.from()) != 0 || !matches!(m.flag(), F_QUIET | F_DOUBLE | F_CAPTURE) {
            return self.gives_check(m);
        }
        map.from[self.mailbox[m.from()] as usize] & (1u64 << m.to()) != 0
    }

    /// Does the pseudo-legal move `m` give check? Same answer as `make(m).in_check()` for every legal move, without playing the move.
    pub fn gives_check(&self, m: Move) -> bool {
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        if !matches!(flag, F_QUIET | F_DOUBLE | F_CAPTURE) {
            return self.make(m).in_check(); // castling, en passant, promotion: rare
        }
        let us = self.stm;
        let king = self.king_sq(us ^ 1);
        let (gone, new) = (1u64 << from, 1u64 << to);
        let pt = self.mailbox[from];
        if pt == PAWN && PAWN_ATT[us][to] & (1u64 << king) != 0 || pt == KNIGHT && KNIGHT_ATT[to] & (1u64 << king) != 0 {
            return true;
        }
        // sliders after the move: the piece that moved, and the ones it may have uncovered
        let occ = self.occupied() & !gone | new;
        let sliders = |pt2: u8| (self.pieces[pt2 as usize] | self.pieces[QUEEN as usize]) & self.colors[us] & !gone | if pt == pt2 || pt == QUEEN { new } else { 0 };
        bishop_attacks(king, occ) & sliders(BISHOP) != 0 || rook_attacks(king, occ) & sliders(ROOK) != 0
    }

    /// Passes the move (used by null-move pruning).
    pub fn make_null(&self) -> Position {
        let mut p = *self;
        if p.ep != NO_EP {
            p.hash ^= zobrist::EP_FILE[(p.ep % 8) as usize];
            p.ep = NO_EP;
        }
        p.hash ^= zobrist::SIDE;
        p.stm ^= 1;
        p.halfmove = p.halfmove.saturating_add(1);
        p
    }

    /// The hash after the pseudo-legal move `m`: known before the move is played, it lets the table's line travel in the meantime.
    #[inline(always)]
    pub fn hash_after(&self, m: Move) -> u64 {
        let (us, from, to, flag) = (self.stm, m.from(), m.to(), m.flag());
        let pt = self.mailbox[from];
        let mut h = self.hash ^ zobrist::SIDE ^ zobrist::PIECE[us * 6 + pt as usize][from];
        if self.ep != NO_EP {
            h ^= zobrist::EP_FILE[(self.ep % 8) as usize];
        }
        let new_pt = if m.is_promo() { (flag & 3) as u8 + KNIGHT } else { pt };
        h ^= zobrist::PIECE[us * 6 + new_pt as usize][to];
        let victim = self.mailbox[to];
        if victim != NONE {
            h ^= zobrist::PIECE[(us ^ 1) * 6 + victim as usize][to];
        }
        match flag {
            // only when a pawn can take, like in `play_to`
            F_DOUBLE if PAWN_ATT[us][(from + to) / 2] & self.pieces[PAWN as usize] & self.colors[us ^ 1] != 0 => h ^= zobrist::EP_FILE[from % 8],
            F_EP => h ^= zobrist::PIECE[(us ^ 1) * 6][if us == WHITE { to - 8 } else { to + 8 }],
            F_KCASTLE => h ^= zobrist::PIECE[us * 6 + ROOK as usize][to + 1] ^ zobrist::PIECE[us * 6 + ROOK as usize][to - 1],
            F_QCASTLE => h ^= zobrist::PIECE[us * 6 + ROOK as usize][to - 2] ^ zobrist::PIECE[us * 6 + ROOK as usize][to + 1],
            _ => {}
        }
        h ^ zobrist::CASTLING[self.castling as usize] ^ zobrist::CASTLING[(self.castling & CASTLE_MASK[from] & CASTLE_MASK[to]) as usize]
    }

    /// The position after `m`.
    pub fn make(&self, m: Move) -> Position {
        let mut p = *self;
        p.play(m);
        p
    }

    /// Plays `m` (assumed pseudo-legal). The search copies the position, then calls this: `make` copies the result once more.
    pub fn play(&mut self, m: Move) {
        let hash = self.hash_after(m);
        self.play_to(m, hash);
    }

    /// `play`, when the hash of the result is already known.
    #[inline]
    pub fn play_to(&mut self, m: Move, hash: u64) {
        let (us, them) = (self.stm, self.stm ^ 1);
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        let pt = self.mailbox[from];
        self.ep = NO_EP;
        self.halfmove = self.halfmove.saturating_add(1);

        if flag & F_CAPTURE != 0 {
            let csq = if flag == F_EP { if us == WHITE { to - 8 } else { to + 8 } } else { to };
            self.take_away(them, self.mailbox[csq], csq);
            self.halfmove = 0;
        }
        self.take_away(us, pt, from);
        let new_pt = if m.is_promo() { (flag & 3) as u8 + KNIGHT } else { pt };
        self.put(us, new_pt, to);

        if pt == PAWN {
            self.halfmove = 0;
            // Without a pawn that can take, the position is the same as without the square: same key, so that repetitions are seen.
            // shortcut: a pawn that is pinned still counts, as finding out would cost every move; for the rules it does not.
            if flag == F_DOUBLE && PAWN_ATT[us][(from + to) / 2] & self.pieces[PAWN as usize] & self.colors[them] != 0 {
                self.ep = ((from + to) / 2) as u8;
            }
        }
        if flag == F_KCASTLE {
            self.take_away(us, ROOK, to + 1);
            self.put(us, ROOK, to - 1);
        } else if flag == F_QCASTLE {
            self.take_away(us, ROOK, to - 2);
            self.put(us, ROOK, to + 1);
        }
        self.castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
        self.stm = them;
        self.hash = hash;
        if us == BLACK {
            self.fullmove = self.fullmove.saturating_add(1);
        }
    }

    /// May the pseudo-legal move `m` leave its king attacked, when it is not in check now? Only a king move, an en passant capture and a piece that leaves
    /// a line of the king can.
    #[inline(always)]
    pub fn may_expose(&self, m: Move) -> bool {
        let king = self.king_sq(self.stm);
        m.from() == king || m.flag() == F_EP || LINES[king] & (1u64 << m.from()) != 0
    }
}

/// Squares on the ranks, files and diagonals of each square.
const LINES: [Bb; 64] = {
    let mut t = [0u64; 64];
    let mut a = 0;
    while a < 64 {
        let mut b = 0;
        while b < 64 {
            let (f, r) = ((a % 8) as i32 - (b % 8) as i32, (a / 8) as i32 - (b / 8) as i32);
            if a != b && (f == 0 || r == 0 || f == r || f == -r) {
                t[a] |= 1 << b;
            }
            b += 1;
        }
        a += 1;
    }
    t
};

#[cfg(test)]
mod check_detection {
    use super::*;
    #[test]
    fn gives_check_equals_playing_the_move() {
        crate::bitboard::init();
        let mut r = 0x1234_5678_9ABC_DEF1u64;
        let mut checks = 0;
        for _ in 0..400 {
            let mut p = Position::startpos();
            for _ in 0..200 {
                let l = p.legal_moves();
                if l.len() == 0 {
                    break;
                }
                let map = p.check_map();
                for by in 0..2 {
                    assert_eq!(p.attacks_of(by), (0..64).filter(|&sq| p.is_attacked(sq, by)).fold(0, |b, sq| b | 1u64 << sq), "{}", p.to_fen());
                }
                for &m in l.as_slice() {
                    let played = p.make(m).in_check();
                    assert_eq!(p.gives_check(m), played, "{} {}", p.to_fen(), m.to_uci());
                    assert_eq!(p.gives_check_with(m, &map), played, "{} {}", p.to_fen(), m.to_uci());
                    checks += played as u32;
                }
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                p = p.make(l.as_slice()[(r % l.len() as u64) as usize]);
            }
        }
        assert!(checks > 1000);
    }
}

#[cfg(test)]
mod fen {
    use super::*;
    #[test]
    fn positions_the_search_cannot_handle_are_refused() {
        // no black king, two white kings, a king that can be taken, pawns that cannot be there, a crowd of queens with 261 moves
        for board in ["8/8/8/8/8/8/8/K7", "k7/8/8/8/8/8/8/K6K", "k6R/8/8/8/8/8/8/K7", "k6P/8/8/8/8/8/8/K7", "k7/8/8/8/8/8/8/K6p", "QQQQQQQQ/Q6Q/Q6Q/Q6Q/Q6Q/Q6Q/Q4QNB/KQQQQQNk"] {
            assert!(Position::from_fen(&format!("{board} w - - 0 1")).is_err(), "{board}");
        }
        assert!(Position::from_fen("kn1Q1Q1n/pR5Q/2Q5/Q6Q/6Q1/2Q1Q3/Q6Q/1Q1Q1QK1 w - - 0 1").unwrap().legal_moves().len() > 218);
    }

    #[test]
    fn a_castling_right_needs_king_and_rook_at_home() {
        for (fen, rights) in [("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", WK | WQ | BK | BQ), ("8/8/K4k2/8/8/8/8/8 b KQkq - 0 1", 0), ("4k2r/8/8/8/8/8/8/R3K2r w KQkq - 0 1", WQ | BK), ("r3k3/8/8/8/8/8/8/4K2R b -k - 0 1", 0)] {
            assert_eq!(Position::from_fen(fen).unwrap().castling, rights, "{fen}");
        }
    }

    #[test]
    fn en_passant_counts_only_when_a_pawn_can_take() {
        crate::bitboard::init();
        let fen = |f: &str| Position::from_fen(f).unwrap();
        let start = fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        let play = |moves: &str| moves.split(' ').fold(start, |p, name| p.make(*p.legal_moves().as_slice().iter().find(|m| m.to_uci() == name).unwrap()));
        assert_eq!(play("e2e4 e7e6 d2d4").hash, play("d2d4 e7e6 e2e4").hash);
        assert_eq!(play("e2e4").hash, fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").hash);
        assert_eq!(play("e2e4").to_fen(), "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
        // not from the other edge of the board either
        assert_eq!(play("a2a4 h7h5 g1f3 h5h4 b1c3 a7a5").ep, NO_EP);
        // a possible capture still makes another position, for both colours
        for (moves, square) in [("e2e4 a7a6 e4e5 d7d5", "d6"), ("a2a3 d7d5 a3a4 d5d4 e2e4", "e3")] {
            let p = play(moves);
            assert!(p.to_fen().contains(&format!(" {square} ")), "{}", p.to_fen());
            assert_eq!(p.hash, fen(&p.to_fen()).hash);
            assert_ne!(p.hash, fen(&p.to_fen().replace(&format!(" {square} "), " - ")).hash);
        }
    }

    #[test]
    fn an_impossible_en_passant_square_is_ignored() {
        crate::bitboard::init();
        let real = Position::from_fen("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3").unwrap();
        assert_eq!(real.ep, 20);
        for (fen, ep) in [("4k3/8/8/3P4/8/8/8/4K3 w - e6 0 1", "e6"), ("4k3/8/8/8/8/8/8/4K3 w - a8 0 1", "a8"), ("4k3/8/8/8/8/8/8/4K3 b - h1 0 1", "h1")] {
            let p = Position::from_fen(fen).unwrap();
            assert_eq!(p.ep, NO_EP, "{ep}");
            for &m in p.legal_moves().as_slice() {
                p.make(m);
            }
        }
    }
}
