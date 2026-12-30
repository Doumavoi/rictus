//! The search: iterative deepening, principal variation search and quiescence search over a shared transposition table (Lazy SMP).
//! Every number is in `par.rs`; what each idea brought when it was tested is in `docs/lab.md`.
use crate::board::*;
use crate::eval::evaluate;
use crate::movegen::{MoveList, Scores};
use crate::nnue;
use crate::par::{self, Params};
use crate::tb;
use crate::tt::*;
use crate::zobrist;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

pub const MAX_PLY: usize = 128;
const INF: i32 = 32000;
const MATE: i32 = 31000;
pub const MATE_BOUND: i32 = MATE - MAX_PLY as i32;
/// From here on a score tells how far a mate or a win of the endgame tables is. No evaluation gets there (`nnue::MAX_ABS_EVAL`).
const DISTANCE: i32 = tb::TB_WIN - MAX_PLY as i32;
/// No history value goes beyond plus or minus this.
const HISTORY_MAX: i32 = 16384;

/// UCI `Move Overhead`: ms kept back on every move for the GUI, network and process latency (default 30, settable 0..=5000).
static OVERHEAD_MS: AtomicU64 = AtomicU64::new(30);

pub fn set_move_overhead(ms: u64) {
    OVERHEAD_MS.store(ms.min(5000), Ordering::Relaxed);
}

#[derive(Clone, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    /// Do not start a new iteration after this many ms.
    pub soft_ms: Option<u64>,
    /// Abort the search after this many ms.
    pub hard_ms: Option<u64>,
    /// Do not start a new iteration once this many nodes were searched (datagen: scores come from finished iterations).
    pub soft_nodes: Option<u64>,
    /// No `info`/`bestmove` output (used by `bench` and `datagen`).
    pub quiet: bool,
    /// The budget comes from a game clock (not movetime/depth/nodes): `time_scale` may shorten or stretch `soft_ms`.
    pub managed: bool,
    /// The clock counts nodes, this many per ms, instead of time (0: real time). Clock games that do not depend on the machine, for `rictus lab`.
    pub rate: u64,
}

pub struct SearchResult {
    pub best: Move,
    /// Score of the last finished iteration, from the side to move's point of view.
    pub score: i32,
    pub nodes: u64,
    /// Depth of the last finished iteration.
    pub depth: i32,
}

/// The tables of one search thread, kept by its owner so that a search allocates nothing.
pub struct Memory {
    /// How well quiet moves did, [side][which of the two squares the enemy attacks][from][to].
    history: [[[[i16; 64]; 64]; 4]; 2],
    /// The same after a given move: rows per side and move [piece * 64 + to], first for the opponent's last move, then for our own move before it (see
    /// `contexts`); one score per move [piece * 64 + to].
    replies: Vec<[i16; 512]>,
    /// How far search results end up from the network's evaluation, in 1/256 cp, among positions with the same pawns or the same pieces (see `drift_slots`).
    drift: Vec<i32>,
    /// How often each slot of `drift` has learned.
    seen: Vec<u8>,
    pv: [[Move; MAX_PLY]; MAX_PLY],
    /// NNUE accumulators per ply (only used while the UseNNUE option is on).
    pub nn: nnue::Stack,
}

impl Memory {
    pub fn new() -> Box<Memory> {
        Box::new(Memory { history: [[[[0; 64]; 64]; 4]; 2], replies: vec![[0; 512]; 2048], drift: vec![0; 8 * DRIFT_SIZE], seen: vec![0; 8 * DRIFT_SIZE], pv: [[Move(0); MAX_PLY]; MAX_PLY], nn: nnue::Stack::new(MAX_PLY + 2) })
    }

    pub fn clear(&mut self) {
        self.history = [[[[0; 64]; 64]; 4]; 2];
        self.replies.fill([0; 512]);
        self.drift.fill(0);
        self.seen.fill(0);
    }

    /// Ready for the next search: from nothing, or (`keep`) from part of what the previous one learned.
    fn prepare(&mut self, p: &Params, keep: bool) {
        if keep {
            let fade = |v: &mut i16, percent: i32| *v = (*v as i32 * percent / 100) as i16;
            self.history.as_flattened_mut().as_flattened_mut().as_flattened_mut().iter_mut().for_each(|v| fade(v, p.HKEEP()));
            self.replies.as_flattened_mut().iter_mut().for_each(|v| fade(v, p.CKEEP()));
            if p.COR_K() < 100 {
                self.drift.iter_mut().for_each(|v| *v = *v * p.COR_K() / 100);
            }
        } else {
            self.clear();
        }
        self.pv[0][0] = Move(0); // a search stopped before its first move is finished must not answer with an old one
    }
}

const DRIFT_SIZE: usize = 1 << 14;

/// Clock kept back when there is no increment (see `stop_rule_budget`).
const SUDDEN_DEATH_RESERVE_MS: u64 = 250;

/// (soft, hard) in ms: `avail` is the clock minus the move overhead, `mtg` the moves to go before the clock is refilled (`None`: never).
/// `soft` stops the search between two iterations, `hard` anywhere.
pub fn stop_rule_budget(avail: u64, inc: u64, mtg: Option<u64>, p: &Params) -> (u64, u64) {
    // no increment: the clock never grows back, and a 200+ move game at the 1/20 pace ends with a clock below the fixed cost of a move
    // (variant 20: 12 flags in 1000 games at 10+0; a slower pace or a shorter hard cap flagged less or not at all but lost 3-20 Elo).
    // So the last SUDDEN_DEATH_RESERVE_MS are never planned: under it the budget is 1 ms (depth 1) and the clock lasts a hundred more moves.
    let (avail, div) = if inc == 0 { (avail.saturating_sub(SUDDEN_DEATH_RESERVE_MS).max(1), p.TM_SD()) } else { (avail, p.TM_DIV()) };
    let moves = mtg.map_or(div as u64, |n| (n * p.TM_MTG() as u64 / 100).clamp(1, div as u64));
    let soft = (avail / moves + inc * p.TM_INC() as u64 / 100).min(avail * 3 / 10).max(1);
    (soft, (soft * p.TM_HARD() as u64 / 100).min(avail * 6 / 10).max(1))
}

/// Percent of the soft limit to use after an iteration, from how settled the search looks: `share` percent of the nodes went to the best move, which has
/// been best for `stable` iterations, and the score fell by `lost` cp in the last one.
fn time_scale(p: &Params, share: i32, stable: i32, lost: i32) -> u64 {
    let nodes = p.TM_NB() - p.TM_NS() * share / 100;
    let stability = p.TM_SB() - p.TM_SS() * stable.min(10);
    let score = (100 + p.TM_DP() * lost / 10).clamp(75, 175);
    nodes.max(10) as u64 * stability.max(10) as u64 * score as u64 / 10_000
}

impl Limits {
    pub fn from_go(t: &[&str], stm: usize) -> Limits {
        // a clock may be sent below zero when the time has run out: that is no time left, not no limit
        let get = |name: &str| t.iter().position(|&x| x == name).and_then(|i| t.get(i + 1)).and_then(|v| v.parse::<i64>().ok()).map(|v| v.max(0) as u64);
        let mut l = Limits { depth: get("depth").map(|d| d.min(MAX_PLY as u64) as i32), nodes: get("nodes"), ..Default::default() };
        if let Some(mt) = get("movetime") {
            // no soft limit: the whole time is to be used
            l.hard_ms = Some(mt.saturating_sub(OVERHEAD_MS.load(Ordering::Relaxed)).max(1));
        } else if let Some(time) = get(if stm == WHITE { "wtime" } else { "btime" }) {
            let inc = get(if stm == WHITE { "winc" } else { "binc" }).unwrap_or(0);
            let avail = time.saturating_sub(OVERHEAD_MS.load(Ordering::Relaxed)).max(1);
            let mtg = get("movestogo").map(|n| n.max(1));
            l.managed = true;
            let (soft, hard) = stop_rule_budget(avail, inc, mtg, &par::current());
            l.soft_ms = Some(soft);
            l.hard_ms = Some(hard);
        }
        l
    }
}

struct Searcher<'a> {
    tt: &'a Tt,
    stop: &'a AtomicBool,
    start: Instant,
    limits: Limits,
    nodes: u64,
    /// 0 for the main thread.
    id: usize,
    stopped: bool,
    /// Hashes of every position from the game start to the current node (current last).
    hist: Vec<u64>,
    /// Index of the root position in `hist`.
    root_idx: usize,
    /// Nodes spent under each root move, [from * 64 + to], see `time_scale`.
    root_nodes: Vec<u64>,
    /// Score of the last root move that beat alpha.
    root_score: i32,
    mem: &'a mut Memory,
    /// Reductions in hundredths of a ply, [depth][move number].
    lmr: LmrTable,
    p: Params,
    pv_len: [usize; MAX_PLY],
    /// Static evaluation per ply (-INF while in check).
    evals: [i32; MAX_PLY],
    /// Move that led to the node at each ply, `Move(0)` for a null move and at the root, and the type of its piece.
    played: [(Move, u8); MAX_PLY + 2],
    /// Squares attacked by the enemy at each ply.
    threats: [u64; MAX_PLY + 2],
    /// Move left out at a ply by a singular extension's verification search (`Move(0)`: none).
    excluded: [Move; MAX_PLY + 2],
    /// Occupied squares at each ply, for `can_repeat`.
    occupied: [u64; MAX_PLY + 2],
    /// Depth of the current iteration, and the ply where the last quiescence search began.
    root_depth: i32,
    quiescence_from: usize,
}

impl<'a> Searcher<'a> {
    fn new(tt: &'a Tt, stop: &'a AtomicBool, limits: Limits, hist: Vec<u64>, p: &Params, mem: &'a mut Memory, id: usize) -> Searcher<'a> {
        Searcher {
            tt,
            stop,
            start: Instant::now(),
            limits,
            nodes: 0,
            id,
            stopped: false,
            root_idx: hist.len().saturating_sub(1),
            hist,
            root_nodes: vec![0; 4096],
            root_score: 0,
            mem,
            lmr: lmr_table(p),
            p: *p,
            pv_len: [0; MAX_PLY],
            evals: [-INF; MAX_PLY],
            played: [(Move(0), 0); MAX_PLY + 2],
            threats: [0; MAX_PLY + 2],
            excluded: [Move(0); MAX_PLY + 2],
            occupied: [0; MAX_PLY + 2],
            root_depth: 0,
            quiescence_from: 0,
        }
    }

    /// Static evaluation of the node at `ply`: the network when enabled, else the hand-written evaluation.
    fn eval(&mut self, pos: &Position, ply: usize) -> i32 {
        if knights_vs_bare_king(pos) {
            return 0; // the net sees two extra knights as a large advantage; found in a lost drawn game on 2026-12-19
        }
        if nnue::enabled() { self.mem.nn.eval(ply, pos) } else { evaluate(pos) }
    }

    fn nn_push(&mut self, pos: &Position, child: &Position, m: Move, ply: usize) {
        if nnue::enabled() {
            self.mem.nn.push(ply, nnue::Delta::of_move(pos, m), child);
        }
    }
}

/// In the hash table a distance counts from the position itself, not from the root: it may be read again at another ply.
fn to_tt(score: i32, ply: usize) -> i32 {
    if score >= DISTANCE {
        score + ply as i32
    } else if score <= -DISTANCE {
        score - ply as i32
    } else {
        score
    }
}

fn from_tt(score: i32, ply: usize) -> i32 {
    if score >= DISTANCE {
        score - ply as i32
    } else if score <= -DISTANCE {
        score + ply as i32
    } else {
        score
    }
}

/// Index of the move to try next, from `from` on: the best score, and the last one generated when several are equal. With the feature `fixed-order` the
/// move itself settles them: `bench` then gives the same nodes for two versions whose only difference is the order in which they make their moves.
#[inline(always)]
fn next_best(moves: &MoveList, scores: &Scores, from: usize) -> usize {
    if cfg!(feature = "fixed-order") {
        return (from..moves.len()).max_by_key(|&j| (scores[j], moves.as_slice()[j].0)).unwrap();
    }
    scores.best(from, moves.len())
}

/// Promotion to a knight, a bishop or a rook.
fn less_than_queen(m: Move) -> bool {
    m.is_promo() && m.flag() & 3 != 3
}

fn is_quiet(m: Move) -> bool {
    m.flag() & F_CAPTURE == 0 && !m.is_promo()
}

/// Ordering score of a capture or promotion: the most valuable victim first, then the least valuable attacker.
#[inline(always)]
fn capture_score(pos: &Position, m: Move) -> i32 {
    CAPTURE_BASE[m.flag() as usize & 15] + VICTIM[pos.mailbox[m.to()] as usize & 7] - pos.mailbox[m.from()] as i32
}

/// Sixteen points per pawn of value, by mailbox piece; an empty square gives nothing.
const VICTIM: [i32; 8] = [16, 48, 48, 80, 144, 0, 0, 0];
/// By move flag: 1,000,000 plus the piece gained by promoting, plus the pawn of an en passant capture (its target square is empty).
const CAPTURE_BASE: [i32; 16] = {
    let mut b = [1_000_000; 16];
    let mut f = F_PROMO as usize;
    while f < 16 {
        b[f] += [48, 48, 80, 144][f & 3];
        f += 1;
    }
    b[F_EP as usize] += VICTIM[PAWN as usize];
    b
};

pub fn insufficient_material(p: &Position) -> bool {
    p.pieces[PAWN as usize] | p.pieces[ROOK as usize] | p.pieces[QUEEN as usize] == 0
        && (p.pieces[KNIGHT as usize] | p.pieces[BISHOP as usize]).count_ones() <= 1
}

/// King and two knights against a bare king: no mate can be forced against correct defence, so it is a draw whatever the material says.
/// (`insufficient_material` stays false for it: the rules do not end the game by themselves, and a blunder can still be mated.)
pub fn knights_vs_bare_king(p: &Position) -> bool {
    let others = p.pieces[PAWN as usize] | p.pieces[BISHOP as usize] | p.pieces[ROOK as usize] | p.pieces[QUEEN as usize];
    let n = p.pieces[KNIGHT as usize];
    others == 0 && n.count_ones() == 2 && (n & p.colors[WHITE] == n || n & p.colors[BLACK] == n)
}

impl Searcher<'_> {
    #[inline]
    fn elapsed_ms(&self) -> u64 {
        if self.limits.rate > 0 { self.nodes / self.limits.rate } else { self.start.elapsed().as_millis() as u64 }
    }

    #[inline]
    fn check_stop(&mut self) {
        if self.nodes & 2047 != 0 {
            return;
        }
        if self.id != 0 {
            self.tt.helper_nodes.0.fetch_add(2048, Ordering::Relaxed);
        }
        if self.stop.load(Ordering::Relaxed) || self.limits.hard_ms.is_some_and(|h| self.elapsed_ms() >= h) || self.limits.nodes.is_some_and(|n| self.nodes >= n) {
            self.stopped = true;
        }
    }

    /// Can the side to move go back to a position of this search? Then it has at least a draw.
    fn can_repeat(&self, pos: &Position, ply: usize) -> bool {
        (3..=ply.min(pos.halfmove as usize)).step_by(2).any(|back| {
            // the two positions differ by one of its pieces, and nothing stands in the way
            let (now, then) = (pos.occupied(), self.occupied[ply - back]);
            let (from, to) = (now & !then, then & !now);
            from & pos.colors[pos.stm] != 0 && from.is_power_of_two() && to.is_power_of_two() && {
                let m = Move::new(from.trailing_zeros() as usize, to.trailing_zeros() as usize, F_QUIET);
                let key = &zobrist::PIECE[pos.stm * 6 + pos.mailbox[m.from()] as usize];
                self.hist[self.hist.len() - 1 - back] == pos.hash ^ key[m.from()] ^ key[m.to()] ^ zobrist::SIDE && pos.is_pseudo_legal(m)
            }
        })
    }

    fn is_draw(&self, pos: &Position) -> bool {
        // 50-move draw, except that being checkmated on that very move still loses.
        if (pos.halfmove >= 100 && !(pos.in_check() && pos.legal_moves().len() == 0)) || insufficient_material(pos) {
            return true;
        }
        // Inside the reversible window, one earlier occurrence since the root counts as a draw; before the root it takes two, as in the rules.
        let n = self.hist.len();
        let (mut i, mut back) = (n as isize - 3, 2usize);
        let mut before_root = 0;
        while i >= 0 && back <= pos.halfmove as usize {
            if self.hist[i as usize] == pos.hash {
                before_root += 1;
                if i as usize >= self.root_idx || before_root == 2 {
                    return true;
                }
            }
            i -= 2;
            back += 2;
        }
        false
    }

    /// Adds the next stage to a node's list: 1 = captures and promotions, 2 = quiet moves with their histories. The table's move was tried before.
    /// `block`: where a piece other than the king may go (see `Position::pseudo_useful`). `checks_only`: of the quiet moves, those that give check.
    /// `hit`: the square where a null move was punished (64: none).
    #[allow(clippy::too_many_arguments)]
    fn more_moves(&self, stage: u8, pos: &Position, tt_move: Move, ply: usize, hit: usize, moves: &mut MoveList, scores: &mut Scores, block: u64, checks_only: Option<&CheckMap>) {
        let from = moves.len();
        match checks_only {
            Some(map) => pos.quiet_checks(moves, map),
            None => pos.pseudo_useful(moves, stage == 1, block, self.threats[ply]),
        }
        if let Some(again) = moves.as_slice()[from..].iter().position(|&m| m == tt_move) {
            moves.swap_remove(from + again);
        }
        let history = &self.mem.history[pos.stm];
        let [last, own] = self.contexts(pos, ply).map(|row| &self.mem.replies[row]);
        let threats = self.threats[ply];
        let lesser = if stage == 2 { pos.lesser_attacks() } else { [0; 8] };
        for (i, &m) in moves.as_slice().iter().enumerate().skip(from) {
            scores[i] = if stage == 1 {
                capture_score(pos, m)
            } else {
                let slot = piece_to(pos, m);
                let mut s = history[threat_slot(threats, m)][m.from()][m.to()] as i32 + last[slot] as i32 * self.p.CONT1() / 100 + own[slot] as i32 * self.p.CONT2() / 100;
                let by = lesser[slot >> 6];
                s += SEE_VAL[pos.mailbox[m.from()] as usize] * self.p.THR() / 5 * ((by >> m.from() & 1) as i32 - (by >> m.to() & 1) as i32);
                if m.from() == hit {
                    s += self.p.NTH();
                }
                s
            };
        }
        scores.close(moves.len());
    }

    /// Rows of `replies` for the node at `ply`: after the move that led here, and after the side to move's own move before it.
    #[inline(always)]
    fn contexts(&self, pos: &Position, ply: usize) -> [usize; 2] {
        let row = |(m, piece): (Move, u8)| pos.stm << 9 | (piece as usize & 7) << 6 | m.to();
        [row(self.played[ply]), 1024 | row(if ply > 0 { self.played[ply - 1] } else { (Move(0), 0) })]
    }

    /// Everything the histories know about a quiet move.
    #[inline]
    fn quiet_history(&self, pos: &Position, m: Move, ply: usize) -> i32 {
        let [last, own] = self.contexts(pos, ply).map(|row| self.mem.replies[row][piece_to(pos, m)] as i32);
        self.mem.history[pos.stm][threat_slot(self.threats[ply], m)][m.from()][m.to()] as i32 + last * self.p.CONT1() / 100 + own * self.p.CONT2() / 100
    }

    /// Reward of a quiet move that fails high at this depth.
    fn bonus(&self, depth: i32) -> i32 {
        ((self.p.HB_L() * depth - self.p.HB_O()) / 100).clamp(0, self.p.HB_MAX())
    }

    fn update_history(&mut self, pos: &Position, ply: usize, m: Move, bonus: i32) {
        reward(&mut self.mem.history[pos.stm][threat_slot(self.threats[ply], m)][m.from()][m.to()], bonus);
        for row in self.contexts(pos, ply) {
            reward(&mut self.mem.replies[row][piece_to(pos, m)], bonus);
        }
    }

    /// History of the quiet move that led to this node, seen from the node.
    fn update_parent(&mut self, pos: &Position, ply: usize, bonus: i32) {
        let m = self.played[ply].0;
        if m != Move(0) && is_quiet(m) {
            reward(&mut self.mem.history[pos.stm ^ 1][threat_slot(self.threats[ply - 1], m)][m.from()][m.to()], bonus);
        }
    }

    /// The network's evaluation, moved by the usual error in positions with the same pawns, the same White pieces and the same Black pieces.
    fn corrected(&self, raw: i32, slots: &[usize; 4]) -> i32 {
        let error: i32 = slots.iter().zip(self.weights()).map(|(&i, w)| if w > 0 { w * self.mem.drift[i] } else { 0 }).sum();
        (raw + error / 25_600).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    /// Percent of each table of `Memory::drift` that goes into the evaluation. A table at 0 is neither read nor taught.
    #[inline(always)]
    fn weights(&self) -> [i32; 4] {
        [self.p.COR_P(), self.p.COR_N(), self.p.COR_N(), self.p.COR_C()]
    }

    /// The network's evaluation, smaller as the pieces go.
    fn scaled(&self, pos: &Position, raw: i32) -> i32 {
        let n = |piece: u8| pos.pieces[piece as usize].count_ones() as i32;
        let gone = 62 - (3 * (n(KNIGHT) + n(BISHOP)) + 5 * n(ROOK) + 9 * n(QUEEN)).min(62);
        raw * (6200 - self.p.MAT() * gone) / 6200
    }

    /// Slots of `Memory::drift` for the node at `ply`: those of the position, and one for the last two moves.
    fn slots(&self, pos: &Position, ply: usize) -> [usize; 4] {
        let [a, b, c] = drift_slots(pos);
        let [last, own] = self.contexts(pos, ply).map(|row| (row & 511) as u64);
        [a, b, c, (6 + pos.stm) * DRIFT_SIZE + ((last << 9 | own).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 50) as usize]
    }

    /// The tables learn together: each takes an equal part of what their sum still misses of the error. When each learned the whole of it, the correction
    /// fed on itself in long searches (27 +/- 9 Elo at 4.5 million nodes a move). A slot that has learned little learns faster.
    fn learn_drift(&mut self, slots: &[usize; 4], error: i32, depth: i32) {
        let weights = self.weights();
        let used = || slots.iter().zip(weights).filter(|(_, w)| *w > 0).map(|(&i, _)| i);
        let missing = error.clamp(-DRIFT_MAX, DRIFT_MAX) * 256 - used().map(|i| self.mem.drift[i]).sum::<i32>();
        let step = missing * (depth + 1).min(16) * self.p.DR_W() / (used().count() as i32 * 100 * 256);
        for i in used() {
            let n = self.mem.seen[i] as i32;
            self.mem.drift[i] += step * (4 + n + 4 * self.p.COR_A()) / (4 + n);
            self.mem.seen[i] = self.mem.seen[i].saturating_add(1);
        }
    }

    /// The depth a quiet move is judged by: what is left once it is reduced for coming after `legal` others.
    #[inline(always)]
    fn late_depth(&self, depth: i32, legal: usize) -> i32 {
        (depth - self.lmr[depth.min(63) as usize][legal.min(63)] / 100).max(1)
    }

    /// Is the evaluation too far below alpha (by `gap`) for a quiet move that would be searched to depth `d`?
    #[inline(always)]
    fn futile(&self, d: i32, gap: i32) -> bool {
        d <= self.p.FUT_D() && self.p.FUT_B() + self.p.FUT_M() * d <= gap
    }

    /// Were enough moves (`legal`) searched before to leave out the quiet ones at this depth?
    #[inline(always)]
    fn late(&self, depth: i32, legal: usize, improving: bool) -> bool {
        depth <= self.p.LMP_D() && legal as i32 * 100 >= (self.p.LMP_B() + self.p.LMP_M() * depth * depth) * (1 + improving as i32)
    }

    /// Is every quiet move pruned from now on, unless it gives check?
    #[inline(always)]
    fn quiets_done(&self, depth: i32, legal: usize, gap: i32, improving: bool) -> bool {
        self.futile(self.late_depth(depth, legal), gap) || self.late(depth, legal, improving)
    }

    fn qsearch(&mut self, pos: &Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.pv_len[ply] = ply;
        self.nodes += 1;
        self.check_stop();
        if self.stopped {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return self.eval(pos, ply);
        }
        // After the captures nobody can win any more. Not left to `eval`: the corrections would be added to its 0.
        if insufficient_material(pos) || knights_vs_bare_king(pos) {
            return 0;
        }
        // Any stored entry (even a deeper one) bounds this position; only nodes off the main line may cut.
        let orig_alpha = alpha;
        let mut tt_move = Move(0);
        let mut main_line = beta - alpha > 1; // now or in an earlier search
        let mut known = None;
        // What nearly every node needs is computed while the table's line travels from memory.
        let slots = self.slots(pos, ply);
        // The first ply also tries the quiet checks. Their answer has no standing pat: every capture and one quiet way out are tried.
        let quiet_checks = ply == self.quiescence_from;
        let in_check = ply == self.quiescence_from + 1 && pos.in_check();
        let raw = if in_check { -INF } else { self.eval(pos, ply) };
        if let Some(e) = self.tt.probe(pos.hash) {
            tt_move = Move(e.mv);
            main_line |= e.pv;
            let s = from_tt(e.score as i32, ply);
            known = Some((s, e.bound));
            if beta - alpha == 1 && (e.bound == EXACT || (e.bound == LOWER && s >= beta) || (e.bound == UPPER && s <= alpha)) {
                return s;
            }
        }
        let mut best = if in_check { -MATE + ply as i32 } else { self.corrected(self.scaled(pos, raw), &slots) };
        // the table's score is a better evaluation when its bound allows
        if let Some((s, bound)) = known.filter(|k| !in_check && k.0.abs() < MATE_BOUND) {
            if bound == EXACT || (bound == LOWER && s > best) || (bound == UPPER && s < best) {
                best = s;
            }
        }
        if best >= beta {
            return best;
        }
        let gain = (!in_check && best + self.p.QSW() <= alpha) as i32; // what a capture must win at least
        alpha = alpha.max(best);
        let mut best_move = Move(0);

        let (mut moves, mut scores) = (MoveList::new(), Scores::new());
        pos.pseudo_captures(&mut moves);
        for (i, &m) in moves.as_slice().iter().enumerate() {
            scores[i] = if m == tt_move { 1 << 30 } else { capture_score(pos, m) };
        }
        scores.close(moves.len());
        if in_check {
            self.threats[ply] = pos.attacks_of(pos.stm ^ 1);
            self.more_moves(2, pos, Move(0), ply, 64, &mut moves, &mut scores, pos.evasion_squares(), None);
        }
        let mut i = 0;
        loop {
            if i == moves.len() {
                // after the captures, once: the quiet checks that lose nothing
                let from = moves.len();
                if quiet_checks && moves.as_slice().iter().all(|&m| !is_quiet(m)) {
                    pos.quiet_checks(&mut moves, &pos.check_map());
                    let mut n = from;
                    for k in from..moves.len() {
                        let m = moves.as_slice()[k];
                        if pos.see(m, 0, !0) {
                            moves.as_mut_slice()[n] = m;
                            scores[n] = 0;
                            n += 1;
                        }
                    }
                    moves.truncate(n);
                    scores.close(n);
                }
                if moves.len() == from {
                    break;
                }
            }
            let j = next_best(&moves, &scores, i);
            moves.as_mut_slice().swap(i, j);
            scores[j] = scores[i];
            let m = moves.as_slice()[i];
            i += 1;
            if less_than_queen(m) {
                continue;
            }
            let hash = pos.hash_after(m);
            self.tt.prefetch(hash);
            // captures that lose material are left out; the exchange is only computed when the move's turn comes
            if in_check {
                if is_quiet(m) && best > -MATE_BOUND {
                    continue;
                }
            } else if !is_quiet(m) && !m.is_promo() && !pos.see(m, gain, !0) {
                continue;
            }
            let mut child = *pos;
            child.play_to(m, hash);
            if child.is_attacked(child.king_sq(pos.stm), pos.stm ^ 1) {
                continue;
            }
            self.played[ply + 1] = (m, pos.mailbox[m.from()]);
            self.nn_push(pos, &child, m, ply + 1);
            let score = -self.qsearch(&child, -beta, -alpha, ply + 1);
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                best_move = m;
                alpha = alpha.max(score);
                if alpha >= beta {
                    break;
                }
            }
        }
        let bound = if best >= beta { LOWER } else if best > orig_alpha { EXACT } else { UPPER };
        self.tt.store(pos.hash, best_move, to_tt(best, ply), 0, bound, main_line);
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax(&mut self, pos: &Position, mut depth: i32, mut alpha: i32, mut beta: i32, ply: usize, null_ok: bool, cut_node: bool) -> i32 {
        self.pv_len[ply] = ply;
        if ply > 0 && self.is_draw(pos) {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return self.eval(pos, ply);
        }
        if ply > 0 {
            // Mate distance: a node cannot do better than mating at once or worse than being mated at once.
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }
        self.occupied[ply] = pos.occupied();
        if alpha < 0 && self.can_repeat(pos, ply) {
            alpha = 0;
            if alpha >= beta {
                return 0;
            }
        }
        let in_check = pos.in_check();
        if in_check {
            depth = depth.max(1);
        }
        if depth <= 0 {
            self.quiescence_from = ply;
            return self.qsearch(pos, alpha, beta, ply);
        }
        self.nodes += 1;
        self.check_stop();
        if self.stopped {
            return 0;
        }

        let pv_node = beta - alpha > 1;
        let cut_node = cut_node && !pv_node; // a PV node is never a cut node, whatever its parent passed
        let excluded = self.excluded[ply];
        // What nearly every node needs is computed while the table's line travels from memory.
        let drift = self.slots(pos, ply);
        let raw = if in_check { -INF } else { self.eval(pos, ply) }; // the network's evaluation
        let mut tt_move = Move(0);
        let (mut tt_score, mut tt_depth, mut tt_bound) = (0, 0, 0);
        let mut main_line = pv_node; // now or in an earlier search
        if let Some(e) = self.tt.probe(pos.hash) {
            main_line |= e.pv;
            tt_move = Move(e.mv);
            tt_score = from_tt(e.score as i32, ply);
            tt_depth = e.depth as i32;
            tt_bound = e.bound;
            if !pv_node && excluded == Move(0) && tt_depth >= depth && (tt_bound == EXACT || (tt_bound == LOWER && tt_score >= beta) || (tt_bound == UPPER && tt_score <= alpha)) {
                if tt_score >= beta && tt_move != Move(0) && is_quiet(tt_move) && pos.is_pseudo_legal(tt_move) {
                    self.threats[ply] = pos.attacks_of(pos.stm ^ 1);
                    self.update_history(pos, ply, tt_move, self.bonus(depth) * self.p.TTH() / 100);
                }
                return tt_score;
            }
        }

        // Tablebase result, only right after a capture or pawn move (the tables ignore the moves already counted).
        if ply > 0 && excluded == Move(0) && pos.halfmove == 0 && tb::covered(pos) {
            if let Some(w) = tb::wdl(pos) {
                let score = w * (tb::TB_WIN - ply as i32);
                // Kept for this iteration and the next few, so that the files are read once. Not for ever: 16 bits of the key may be those of another position.
                self.tt.store(pos.hash, Move(0), to_tt(score, ply), depth + 5, EXACT, main_line);
                return score;
            }
        }

        // Internal iterative reduction: without a move from the table the ordering is poor, and a shallower search fills the table for the next time.
        // Only where a score or a fail high is expected.
        if depth >= self.p.IIR_D() && tt_move == Move(0) && !in_check && (pv_node || cut_node) {
            depth -= 1;
        }

        let eval = if in_check { -INF } else { self.corrected(self.scaled(pos, raw), &drift) };
        self.evals[ply] = eval;
        // The quiet move that led here is rewarded or punished by the change of evaluation it brought.
        if !in_check && ply > 0 && excluded == Move(0) && self.evals[ply - 1] > -INF {
            let gain = -eval - self.evals[ply - 1];
            self.update_parent(pos, ply, (gain * 8 * self.p.EVH() / 100).clamp(-1200, 1200));
        }
        // Better than two plies ago, the side to move's previous turn: prune more on a fail high, less on a fail low.
        let before = if ply >= 2 { self.evals[ply - 2] } else { -INF };
        let improving = !in_check && before > -INF && eval > before;

        // For the pruning below, the table's score is a better evaluation when its bound allows.
        let known = !in_check && excluded == Move(0) && tt_score.abs() < MATE_BOUND;
        let better = known && (tt_bound == EXACT || (tt_bound == LOWER && tt_score > eval) || (tt_bound == UPPER && tt_score < eval));
        let static_eval = if better { tt_score } else { eval };

        // Reverse futility pruning: far above beta at low depth, the node will fail high. Not where the main line ever went,
        // and by a larger margin when a lesser piece attacks one of ours.
        let margin = self.p.RFP_M() * depth - self.p.RFP_I() * improving as i32;
        if !in_check && depth <= self.p.RFP_D() && beta.abs() < MATE_BOUND && static_eval - margin >= beta && !main_line
            && (static_eval - margin - self.p.RFP_H() >= beta || !hanging(pos))
        {
            return static_eval - margin;
        }

        // A search nearly as deep already beat beta by far, says the table: the node will fail high.
        let sure = beta + self.p.SPC();
        if !pv_node && excluded == Move(0) && tt_depth > 0 && tt_depth >= depth - self.p.SPC_D() && tt_bound != UPPER && tt_score >= sure && beta.abs() < MATE_BOUND && tt_score.abs() < MATE_BOUND {
            return sure;
        }

        // read by the histories and the move generator only: the cuts above do without it
        self.threats[ply] = pos.attacks_of(pos.stm ^ 1);
        let mut hit = 64; // the square where a null move was punished
        // Null move pruning: if passing still fails high, a real move will too. Not with pawns alone (zugzwang), nor twice in a row.
        let has_pieces = (pos.pieces[KNIGHT as usize] | pos.pieces[BISHOP as usize] | pos.pieces[ROOK as usize] | pos.pieces[QUEEN as usize]) & pos.colors[pos.stm] != 0;
        if null_ok && !pv_node && !in_check && depth >= self.p.NMP_D() && has_pieces && static_eval >= beta + self.p.NMP_M() && excluded == Move(0) {
            let r = (self.p.NMP_B() + depth * self.p.NMP_S() + ((static_eval - beta) * self.p.NMP_E() / 100).min(self.p.NMP_EM())) / 100;
            let child = pos.make_null();
            self.tt.prefetch(child.hash);
            self.played[ply + 1] = (Move(0), 0);
            self.hist.push(child.hash);
            if nnue::enabled() {
                self.mem.nn.push_null(ply + 1, &child);
            }
            let score = -self.negamax(&child, depth - 1 - r, -beta, -beta + 1, ply + 1, false, !cut_node);
            self.hist.pop();
            if self.stopped {
                return 0;
            }
            if score >= beta {
                return if score >= MATE_BOUND { beta } else { score };
            }
            let answer = self.tt.probe(child.hash).map_or(Move(0), |e| Move(e.mv));
            if answer.flag() & F_CAPTURE != 0 {
                hit = answer.to();
            }
        }

        // The moves come in stages, so that a cutoff saves making and scoring the others: the table's move, captures and promotions, quiet moves.
        let (mut moves, mut scores, mut stage) = (MoveList::new(), Scores::new(), 0);
        if tt_move != Move(0) && pos.is_pseudo_legal(tt_move) {
            moves.push(tt_move);
            scores[0] = 1 << 30;
            scores.close(1);
        }

        let orig_alpha = alpha;
        let mut best = -INF;
        let mut best_move = Move(0);
        let mut legal = 0;
        let mut quiets = [Move(0); 64];
        let mut nq = 0;
        let (mut checks, mut dropped) = (None, false);
        let roomy = (ply as i32) < 2 * self.root_depth; // extensions of more than one ply must end somewhere
        let block = if in_check { pos.evasion_squares() } else { !0 };
        // Pruning at low depth is never done at the root, never to the only move so far (so mates and stalemates stay right, and a node whose moves so far
        // all lose by force looks at the others), never to a check.
        let may_prune = |legal: usize, alpha: i32, best: i32| ply > 0 && !in_check && legal > 0 && alpha.abs() < MATE_BOUND && best > -MATE_BOUND;
        let mut i = 0;
        loop {
            let mut j = i;
            loop {
                if i < moves.len() {
                    j = next_best(&moves, &scores, i);
                    // A losing capture is tried after all quiet moves. Its exchange is only computed when its turn comes.
                    if moves.as_slice()[j].flag() & F_CAPTURE != 0 && (950_000..1 << 30).contains(&scores[j]) && !pos.see(moves.as_slice()[j], 0, self.threats[ply]) {
                        scores[j] -= 2_000_000;
                        continue;
                    }
                }
                if stage == 2 || (i < moves.len() && scores[j] > 0) {
                    break;
                }
                stage += 1;
                // When every quiet move would be pruned below, only those that give check are made.
                if stage == 2 && may_prune(legal, alpha, best) && self.quiets_done(depth, legal, alpha - static_eval, improving) {
                    dropped = true;
                    checks.get_or_insert_with(|| pos.check_map());
                }
                self.more_moves(stage, pos, tt_move, ply, hit, &mut moves, &mut scores, block, if dropped { checks.as_ref() } else { None });
            }
            if i == moves.len() {
                break;
            }
            moves.as_mut_slice().swap(i, j);
            let rank = scores[j]; // of a quiet move: what the histories know about it
            let losing_capture = rank < -900_000;
            scores[j] = scores[i];
            let m = moves.as_slice()[i];
            i += 1;
            if m == excluded {
                continue;
            }
            let quiet = is_quiet(m);
            if ply > 0 && legal > 0 && depth <= 8 && less_than_queen(m) && m != tt_move && !pos.gives_check(m) {
                continue;
            }
            // decided before the move is played
            if may_prune(legal, alpha, best) {
                let d = if quiet { self.late_depth(depth, legal) } else { depth };
                // too far below alpha, too late in the list, too bad a history, or losing too much material
                let done = quiet && (self.futile(d, alpha - static_eval) || self.late(depth, legal, improving) || (d <= 5 && rank < -self.p.HPR() * d));
                let losing = |margin: i32| d <= self.p.SEE_D() && !m.is_promo() && !pos.see(m, -margin, self.threats[ply]);
                if done && !dropped {
                    // the same holds for every quiet move to come: only those that give check stay in the list
                    dropped = true;
                    let map = checks.get_or_insert_with(|| pos.check_map());
                    let mut n = i;
                    for k in i..moves.len() {
                        let q = moves.as_slice()[k];
                        if !is_quiet(q) || pos.gives_check_with(q, map) {
                            moves.as_mut_slice()[n] = q;
                            scores[n] = scores[k];
                            n += 1;
                        }
                    }
                    moves.truncate(n);
                    scores.close(n);
                }
                if done || losing(if quiet { self.p.SEQ_M() * d * d } else { self.p.SEC_M() * d }) {
                    let checks = checks.get_or_insert_with(|| pos.check_map());
                    if !pos.gives_check_with(m, checks) || losing(self.p.SECK() * d) {
                        continue;
                    }
                }
            }
            let hash = pos.hash_after(m);
            self.tt.prefetch(hash);
            let mut child = *pos;
            child.play_to(m, hash);
            if (in_check || pos.may_expose(m)) && child.is_attacked(child.king_sq(pos.stm), pos.stm ^ 1) {
                continue;
            }
            legal += 1;

            // Singular extension: when every other move falls well short of the table's move, that move is searched one ply deeper. When even the others
            // beat beta the node is cut, and a table move that merely fails high is searched one ply shallower.
            let mut new_depth = depth - 1;
            if m == tt_move
                && excluded == Move(0)
                && depth >= self.p.SE_D()
                && ply > 0
                && !in_check
                && tt_depth >= depth - self.p.SE_TD()
                && tt_bound != UPPER
                && tt_score.abs() < MATE_BOUND
            {
                let sing_beta = tt_score - self.p.SE_M() * depth / 100;
                self.excluded[ply] = m;
                let v = self.negamax(pos, (depth - 1) * self.p.SE_R() / 100, sing_beta - 1, sing_beta, ply, false, cut_node);
                self.excluded[ply] = Move(0);
                if self.stopped {
                    return 0;
                }
                if v < sing_beta {
                    new_depth += 1 + (!pv_node && roomy && v < sing_beta - self.p.SE_DBL()) as i32;
                } else if sing_beta >= beta {
                    return sing_beta;
                } else if tt_score >= beta {
                    new_depth -= self.p.SE_NEG();
                }
            }
            self.played[ply + 1] = (m, pos.mailbox[m.from()]);
            self.hist.push(hash);
            self.nn_push(pos, &child, m, ply + 1);
            let nodes_before = self.nodes;
            // The first move with the full window, the others with a zero window and again on a surprise.
            let score = if legal == 1 {
                -self.negamax(&child, new_depth, -beta, -alpha, ply + 1, true, !cut_node)
            } else {
                // Late quiet moves and losing captures are searched shallower first, the more so the later they come and the worse their history.
                let mut r = 0;
                if depth >= 3 && legal >= 3 && (quiet || losing_capture) && m != tt_move {
                    r = self.lmr[depth.min(63) as usize][legal.min(63)] - self.p.LMR_PV() * pv_node as i32
                        + self.p.LMR_IMP() * (!improving && !in_check) as i32
                        + self.p.LMR_CUT() * cut_node as i32
                        - self.p.LMR_CK() * child.in_check() as i32
                        - self.p.LMR_ML() * main_line as i32
                        - if quiet { self.quiet_history(pos, m, ply) * self.p.LMR_H() / HISTORY_MAX } else { 0 };
                    if !quiet {
                        r = r * self.p.LMR_BC() / 100;
                    }
                    r = r.div_euclid(100).clamp(0, depth - 2);
                }
                let mut s = -self.negamax(&child, new_depth - r, -alpha - 1, -alpha, ply + 1, true, !cut_node);
                if r > 0 && s > alpha && !self.stopped {
                    s = -self.negamax(&child, new_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
                }
                if !self.stopped && s > alpha && s < beta {
                    s = -self.negamax(&child, new_depth, -beta, -alpha, ply + 1, true, false);
                }
                s
            };
            self.hist.pop();
            if ply == 0 {
                self.root_nodes[m.from() * 64 + m.to()] += self.nodes - nodes_before;
            }
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    self.mem.pv[ply][ply] = m;
                    let n = self.pv_len[ply + 1];
                    for k in ply + 1..n {
                        self.mem.pv[ply][k] = self.mem.pv[ply + 1][k];
                    }
                    self.pv_len[ply] = n.max(ply + 1);
                    if ply == 0 {
                        self.root_score = score;
                    }
                    if alpha >= beta {
                        if quiet {
                            let bonus = self.bonus(depth);
                            self.update_history(pos, ply, m, bonus);
                            for &q in &quiets[..nq] {
                                self.update_history(pos, ply, q, -bonus * self.p.HM_P() / 100);
                            }
                        }
                        break;
                    }
                }
            }
            if quiet && nq < quiets.len() {
                quiets[nq] = m;
                nq += 1;
            }
        }

        if legal == 0 {
            return if excluded != Move(0) {
                alpha
            } else if in_check {
                -MATE + ply as i32
            } else {
                0
            };
        }
        if excluded == Move(0) {
            let bound = if best >= beta { LOWER } else if best > orig_alpha { EXACT } else { UPPER };
            if bound == UPPER && ply > 0 {
                self.update_parent(pos, ply, self.bonus(depth) * self.p.PCB() / 100); // nothing answers the parent's move
            }
            // The evaluation learns from the score of a quiet position, when that score is known on the side of the error. A mate or a tablebase result is
            // no measure of the network's error, even brought down by a pruning margin on the way (hence the half).
            let quiet = !in_check && best.abs() < tb::TB_WIN / 2 && (best_move == Move(0) || is_quiet(best_move));
            if quiet && !(bound == LOWER && best <= eval) && !(bound == UPPER && best >= eval) {
                self.learn_drift(&drift, best - self.scaled(pos, raw), depth);
            }
            // a move that raised nothing says little: the table keeps the one it had
            let keep = if bound == UPPER { Move(0) } else { best_move };
            self.tt.store(pos.hash, keep, to_tt(best, ply), depth, bound, main_line);
        }
        best
    }

    fn print_info(&self, depth: i32, score: i32) {
        if self.limits.quiet {
            return;
        }
        let ms = self.elapsed_ms();
        let nodes = self.nodes + self.tt.helper_nodes.0.load(Ordering::Relaxed);
        let sc = if score.abs() >= MATE_BOUND {
            let plies = MATE - score.abs();
            format!("mate {}", if score > 0 { (plies + 1) / 2 } else { -(plies / 2) })
        } else {
            format!("cp {score}")
        };
        let pv: Vec<String> = self.mem.pv[0][..self.pv_len[0]].iter().map(|m| m.to_uci()).collect();
        println!("info depth {depth} score {sc} nodes {nodes} nps {} time {ms} pv {}", nodes * 1000 / ms.max(1), pv.join(" "));
    }
}

/// Does a lesser piece attack one of the side to move's?
fn hanging(pos: &Position) -> bool {
    let by = pos.lesser_attacks();
    (KNIGHT as usize..=QUEEN as usize).any(|piece| by[piece] & pos.pieces[piece] & pos.colors[pos.stm] != 0)
}

/// Largest error the correction learns from, in cp.
const DRIFT_MAX: i32 = 96;

/// Slots of `Memory::drift` for a position: side to move with the pawns, with White's other pieces, with Black's.
fn drift_slots(pos: &Position) -> [usize; 3] {
    const A: u64 = 0x9E37_79B9_7F4A_7C15;
    const B: u64 = 0xC2B2_AE3D_27D4_EB4F;
    let of = |piece: usize, side: usize| pos.pieces[piece] & pos.colors[side];
    let pieces = |side: usize| (1..6).fold(0u64, |k, piece| (k ^ of(piece, side)).wrapping_mul(A).rotate_left(29)).wrapping_mul(B);
    let keys = [of(0, WHITE).wrapping_mul(A) ^ of(0, BLACK).wrapping_mul(B).rotate_left(31), pieces(WHITE), pieces(BLACK)];
    std::array::from_fn(|table| (2 * table + pos.stm) * DRIFT_SIZE + (keys[table] >> 50) as usize)
}

/// Moves a history value towards plus or minus `HISTORY_MAX`, the slower the closer it is.
#[inline(always)]
fn reward(h: &mut i16, bonus: i32) {
    *h += (bonus - *h as i32 * bonus.abs() / HISTORY_MAX) as i16;
}

/// Which of the move's two squares the enemy attacks.
#[inline(always)]
fn threat_slot(threats: u64, m: Move) -> usize {
    ((threats >> m.from() & 1) * 2 + (threats >> m.to() & 1)) as usize
}

#[inline(always)]
fn piece_to(pos: &Position, m: Move) -> usize {
    (pos.mailbox[m.from()] as usize & 7) << 6 | m.to()
}

/// Searches `pos` (whose hash is the last element of `hist`) with one thread per entry of `mems`, prints `bestmove` and returns it with the node count.
pub fn search(pos: &Position, hist: Vec<u64>, limits: Limits, tt: &mut Tt, stop: &AtomicBool, mems: &mut [Box<Memory>]) -> SearchResult {
    tt.new_search();
    let p = par::current();
    tt.p = p;
    let tt: &Tt = tt;
    let quiet = limits.quiet;
    let (main, helpers) = mems.split_first_mut().expect("a search needs one memory");
    // A game on the clock with a tablebase position: play the tables' move at once.
    let tb_move = if limits.managed && tb::covered(pos) { tb::root_move(pos) } else { None };
    let result = if let Some((best, score)) = tb_move {
        if !quiet {
            println!("info depth 1 score cp {score} nodes 0 time 0 pv {}", best.to_uci());
        }
        SearchResult { best, score, nodes: 0, depth: 0 }
    } else if helpers.is_empty() {
        search_thread(pos, hist, limits, tt, stop, 0, &p, main)
    } else {
        // Lazy SMP: helpers search the same root with the same shared table and never print or watch the clock;
        // the main thread (id 0) owns the limits, the output and the final answer, and stops the helpers when done.
        let done = AtomicBool::new(false);
        std::thread::scope(|sc| {
            let helpers: Vec<_> = helpers
                .iter_mut()
                .enumerate()
                .map(|(i, mem)| {
                    let (hist, done) = (hist.clone(), &done);
                    let helper_limits = Limits { depth: limits.depth, quiet: true, managed: limits.managed, ..Default::default() };
                    std::thread::Builder::new()
                        .stack_size(16 << 20)
                        .spawn_scoped(sc, move || search_thread(pos, hist, helper_limits, tt, done, i + 1, &p, mem))
                        .expect("cannot spawn search thread")
                })
                .collect();
            let mut result = search_thread(pos, hist, limits, tt, stop, 0, &p, main);
            done.store(true, Ordering::Relaxed);
            let mut all = vec![];
            for r in helpers.into_iter().filter_map(|h| h.join().ok()) {
                result.nodes += r.nodes;
                all.push((r.best, r.score, r.depth));
            }
            if p.VOTE() > 0 {
                (result.best, result.score) = elected(&result, &all);
            }
            result
        })
    };
    // `bestmove` goes out only once every helper has stopped: none may keep running on the opponent's time.
    if !quiet {
        println!("bestmove {}", if result.best == Move(0) { "0000".into() } else { result.best.to_uci() });
    }
    result
}

/// Each thread votes for its move, the louder the deeper it went and the better its score; a tie goes to the main thread.
fn elected(main: &SearchResult, helpers: &[(Move, i32, i32)]) -> (Move, i32) {
    let own = (main.best, main.score, main.depth);
    let all = || helpers.iter().filter(|h| h.2 > 0).chain(std::iter::once(&own)); // the last one wins a tie
    let low = all().map(|t| t.1).min().unwrap();
    let votes = |m: Move| all().filter(|t| t.0 == m).map(|t| (t.1 - low + 15) as i64 * t.2 as i64).sum::<i64>();
    let winner = all().max_by_key(|t| votes(t.0)).unwrap();
    (winner.0, winner.1)
}

/// Late move reductions by depth and move number, computed once (it needs 4k `ln` calls, too much to repeat at every `go` in datagen).
#[cfg(not(feature = "lab"))]
type LmrTable = &'static [[i32; 64]; 64];
#[cfg(not(feature = "lab"))]
fn lmr_table(p: &Params) -> LmrTable {
    static TABLE: std::sync::OnceLock<[[i32; 64]; 64]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| lmr_values(p))
}
#[cfg(feature = "lab")]
type LmrTable = Box<[[i32; 64]; 64]>;
#[cfg(feature = "lab")]
fn lmr_table(p: &Params) -> LmrTable {
    Box::new(lmr_values(p))
}

/// Hundredths of a ply, [depth][move number].
fn lmr_values(p: &Params) -> [[i32; 64]; 64] {
    let ln: [f64; 64] = std::array::from_fn(|i| (i.max(1) as f64).ln());
    let (b, dv) = (p.LMR_B() as f64, p.LMR_DV() as f64);
    std::array::from_fn(|d| std::array::from_fn(|m| if d == 0 || m == 0 { 0 } else { (b + ln[d] * ln[m] * 10_000.0 / dv + 1e-9) as i32 }))
}

/// Best root move once the clock aborted iteration `depth`: the move found by that very iteration when a root move completed its search and raised alpha
/// (`pv_len[0] > 0`: `negamax` clears it on entry and updates it only after a finished child search), otherwise the best one known before.
fn aborted_best(s: &Searcher, depth: i32, best: Move) -> Move {
    if depth > 1 && s.pv_len[0] > 0 { s.mem.pv[0][0] } else { best }
}

/// One search thread. `id` 0 is the main thread; odd helpers run one iteration deeper to spread the work.
#[allow(clippy::too_many_arguments)]
pub fn search_thread(pos: &Position, hist: Vec<u64>, limits: Limits, tt: &Tt, stop: &AtomicBool, id: usize, p: &Params, mem: &mut Memory) -> SearchResult {
    let max_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 1);
    // In a game (on the clock, or in datagen) a search starts from what the previous one learned; elsewhere it starts from nothing.
    mem.prepare(p, limits.managed || limits.soft_nodes.is_some());
    if nnue::enabled() {
        mem.nn.set_root(pos);
    }
    let one_legal_move = limits.managed && pos.legal_moves().len() == 1;
    let mut s = Searcher::new(tt, stop, limits, hist, p, mem, id);
    let mut best = Move(0);
    let mut prev_score: i32 = 0;
    let mut stable_iters = 0;
    let mut finished = 0;
    for depth in 1..=max_depth {
        let (iter_start, before) = (s.elapsed_ms(), best);
        // Aspiration window around the previous score, wider after each failure.
        let mut delta = p.ASP();
        let (mut alpha, mut beta) = if depth >= 5 && prev_score.abs() < MATE_BOUND { ((prev_score - delta).max(-INF), (prev_score + delta).min(INF)) } else { (-INF, INF) };
        let mut less = 0; // plies taken off after a fail high: its move is likely to stay
        let score = loop {
            s.root_depth = depth;
            let score = s.negamax(pos, (depth + (id & 1) as i32 - less).clamp(1, MAX_PLY as i32 - 1), alpha, beta, 0, true, false);
            if s.stopped {
                break score;
            }
            // A mate score fails the window for good: open that side completely.
            if score <= alpha && alpha > -INF {
                beta = (alpha + beta) / 2;
                alpha = if score <= -MATE_BOUND { -INF } else { (score - delta).max(-INF) };
                less = 0;
            } else if score >= beta && beta < INF {
                beta = if score >= MATE_BOUND { INF } else { (score + delta).min(INF) };
                best = s.mem.pv[0][0]; // better than expected: the answer, should the time run out before its score is known
                less = (less + 1).min(p.ASP_R());
            } else {
                break score;
            }
            delta += delta * p.ASP_G() / 100;
        };
        if s.stopped {
            best = aborted_best(&s, depth, best);
            if best != before {
                (s.mem.pv[0][0], s.pv_len[0]) = (best, s.pv_len[0].max(1));
                s.print_info(depth, s.root_score);
            }
            break;
        }
        stable_iters = if depth > 1 && s.mem.pv[0][0] != before { 0 } else { stable_iters + 1 };
        let lost = prev_score - score;
        prev_score = score;
        best = s.mem.pv[0][0];
        finished = depth + (id & 1) as i32;
        s.print_info(depth, score);
        if one_legal_move {
            break;
        }
        // A mate we give ends a timed or node-limited search early; `go depth` and `go infinite` keep going (UCI: infinite waits for `stop`).
        if score >= MATE_BOUND && depth >= 4 && (s.limits.soft_ms.is_some() || s.limits.soft_nodes.is_some()) {
            break;
        }
        let scale = if s.limits.managed && depth >= 6 {
            let share = s.root_nodes[best.from() * 64 + best.to()] * 100 / s.nodes.max(1);
            time_scale(p, share as i32, stable_iters, lost)
        } else {
            100
        };
        // No new iteration unless it should end close to the limit: it costs `TM_PRED` percent of the last one.
        let next = s.elapsed_ms() + (s.elapsed_ms() - iter_start) * p.TM_PRED() as u64 / 100;
        if s.limits.soft_ms.is_some_and(|soft| next > soft * scale / 100) || s.limits.soft_nodes.is_some_and(|n| s.nodes >= n) {
            break;
        }
    }
    if best == Move(0) {
        // stopped before depth 1 finished (or no legal move): fall back to any legal move
        best = pos.legal_moves().as_slice().first().copied().unwrap_or(Move(0));
    }
    SearchResult { best, score: prev_score, nodes: s.nodes, depth: finished }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_coming_repetition_is_seen() {
        crate::bitboard::init();
        // At random in real games: the answer must be that of trying every move.
        let mut r = 0x9876_5432_1ABC_DEF1u64;
        let (mut yes, mut no) = (0, 0);
        for _ in 0..300 {
            let (tt, stop, mut mem) = (Tt::new(1), AtomicBool::new(false), Memory::new());
            let mut p = Position::startpos();
            let (mut hist, mut occupied) = (vec![p.hash], vec![p.occupied()]);
            for ply in 1..=80 {
                let moves = p.legal_moves();
                if moves.len() == 0 {
                    break;
                }
                // mostly pieces going to and fro
                let quiet: Vec<Move> = moves.as_slice().iter().copied().filter(|&m| is_quiet(m) && p.mailbox[m.from()] != PAWN).collect();
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                let m = if quiet.is_empty() || r >> 60 == 0 { moves.as_slice()[(r >> 8) as usize % moves.len()] } else { quiet[(r >> 8) as usize % quiet.len().min(3)] };
                p = p.make(m);
                hist.push(p.hash);
                occupied.push(p.occupied());
                let mut s = Searcher::new(&tt, &stop, Limits::default(), hist.clone(), &par::DEFAULT, &mut mem, 0);
                s.occupied[..occupied.len()].copy_from_slice(&occupied);
                let slow = p.legal_moves().as_slice().iter().any(|&m| {
                    let c = p.make(m);
                    c.halfmove > 0 && hist.iter().rev().take(c.halfmove as usize + 1).any(|&h| h == c.hash)
                });
                assert_eq!(s.can_repeat(&p, ply), slow, "{}", p.to_fen());
                if slow { yes += 1 } else { no += 1 }
            }
        }
        assert!(yes > 300 && no > 300, "{yes} {no}");
    }

    #[test]
    fn the_correction_settles_at_the_error() {
        let (tt, stop, mut mem) = (Tt::new(1), AtomicBool::new(false), Memory::new());
        let mut s = Searcher::new(&tt, &stop, Limits::default(), Vec::new(), &par::DEFAULT, &mut mem, 0);
        let slots = [1, 2 * DRIFT_SIZE, 4 * DRIFT_SIZE, 6 * DRIFT_SIZE];
        let used: Vec<i32> = s.weights().into_iter().filter(|&w| w > 0).collect();
        for error in [40, -70, 1000] {
            (0..5000).for_each(|_| s.learn_drift(&slots, error, 15));
            // the sum of the tables, not each of them, each for its percent
            let (got, want) = (s.corrected(0, &slots), error.clamp(-DRIFT_MAX, DRIFT_MAX) * used.iter().sum::<i32>() / (100 * used.len() as i32));
            assert!((got - want).abs() <= 1, "{got} for {want}");
        }
    }

    #[cfg(feature = "lab")]
    #[test]
    fn tables_that_learn_together_give_their_share_of_the_error() {
        for (share, expected) in [(100, 39..=40), (75, 29..=30), (50, 19..=20)] {
            let (tt, stop, mut mem, mut p) = (Tt::new(1), AtomicBool::new(false), Memory::new(), par::DEFAULT);
            assert!(p.set("COR_P", share) && p.set("COR_N", share));
            for moves in [0, share] {
                mem.clear();
                assert!(p.set("COR_C", moves));
                let mut s = Searcher::new(&tt, &stop, Limits::default(), Vec::new(), &p, &mut mem, 0);
                let slots = [1, 2 * DRIFT_SIZE, 4 * DRIFT_SIZE, 6 * DRIFT_SIZE];
                (0..5000).for_each(|_| s.learn_drift(&slots, 40, 15));
                assert!(expected.contains(&s.corrected(0, &slots)), "{share} {moves}: {}", s.corrected(0, &slots));
            }
        }
    }

    #[test]
    #[cfg(feature = "lab")]
    fn the_evaluation_shrinks_with_the_pieces() {
        crate::bitboard::init();
        let (tt, stop, mut p, mut mem) = (Tt::new(1), AtomicBool::new(false), par::DEFAULT, Memory::new());
        assert!(p.set("MAT", 25));
        let s = Searcher::new(&tt, &stop, Limits::default(), Vec::new(), &p, &mut mem, 0);
        let at = |fen: &str| s.scaled(&Position::from_fen(fen).unwrap(), 1000);
        assert_eq!(at("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), 1000);
        assert_eq!(at("4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1"), 750); // every piece gone
    }

    fn vec_of(n: usize) -> Vec<Box<Memory>> {
        (0..n).map(|_| Memory::new()).collect()
    }

    #[test]
    fn move_overhead_is_subtracted_from_the_time_budget() {
        // the only test that touches the global overhead, so it cannot race with another one
        let go = ["go", "movetime", "1000"];
        set_move_overhead(200);
        assert_eq!(Limits::from_go(&go, WHITE).hard_ms, Some(800));
        set_move_overhead(0);
        assert_eq!(Limits::from_go(&go, WHITE).hard_ms, Some(1000));
        set_move_overhead(9999); // clamped
        assert_eq!(Limits::from_go(&go, WHITE).hard_ms, Some(1));
        assert_eq!(Limits::from_go(&["wtime", "-50", "btime", "-50"], WHITE).hard_ms, Some(1));
        set_move_overhead(30);
    }

    fn best(fen: &str, depth: i32) -> Move {
        crate::bitboard::init();
        let pos = Position::from_fen(fen).unwrap();
        let mut tt = Tt::new(4);
        let stop = AtomicBool::new(false);
        search(&pos, vec![pos.hash], Limits { depth: Some(depth), ..Default::default() }, &mut tt, &stop, &mut vec_of(1)).best
    }

    #[test]
    fn threads_elect_the_move() {
        let (a, b) = (Move(1), Move(2));
        let main = SearchResult { best: a, score: 20, nodes: 0, depth: 15 };
        assert_eq!(elected(&main, &[]), (a, 20));
        assert_eq!(elected(&main, &[(b, 20, 15)]), (a, 20)); // a tie: the main thread's move
        assert_eq!(elected(&main, &[(b, 20, 15), (b, 20, 15)]), (b, 20)); // two against one
        assert_eq!(elected(&main, &[(b, 200, 14)]), (b, 200)); // one that sees much more
        assert_eq!(elected(&main, &[(b, -30000, 0)]), (a, 20)); // one that finished nothing has no vote
    }

    #[test]
    fn finds_back_rank_mate() {
        assert_eq!(best("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", 4).to_uci(), "a1a8");
    }

    #[test]
    fn stop_rule_budget_spends_less_than_the_increment_when_short_of_time() {
        let p = par::DEFAULT;
        // 5+3 at move 1: about 16.5 s; the hard cap is three times that
        assert_eq!(stop_rule_budget(300_000, 3_000, None, &p), (16_500, 49_500));
        // near the equilibrium (avail = 10 x inc = 30 s) the soft budget equals the increment
        assert_eq!(stop_rule_budget(30_000, 3_000, None, &p).0, 3_000);
        // below it the clock grows again, and the caps (30 % / 60 % of the clock) always hold
        let (soft, hard) = stop_rule_budget(10_000, 3_000, None, &p);
        assert!(soft < 3_000 + 1 && hard <= 6_000);
        assert_eq!(stop_rule_budget(1, 0, None, &p), (1, 1));
        // sudden death: the last 250 ms are reserved, below it the budget is 1 ms
        assert_eq!(stop_rule_budget(10_250, 0, None, &p), (10_000 / 30, 999));
        assert_eq!(stop_rule_budget(250, 0, None, &p), (1, 1));
        assert_eq!(stop_rule_budget(1_250, 0, None, &p), (33, 99));
    }

    #[test]
    fn a_settled_search_gets_less_time_than_an_unsettled_one() {
        let of = |share, stable, lost| time_scale(&par::DEFAULT, share, stable, lost);
        assert!(of(90, 10, 0) < 100 && of(20, 0, 60) > 100);
        assert!(of(90, 5, 0) < of(50, 5, 0) && of(50, 9, 0) < of(50, 1, 0) && of(50, 5, 0) < of(50, 5, 40));
        assert!(of(100, 1000, -5000) > 0); // never nothing
    }

    #[test]
    fn checkmate_beats_the_fifty_move_rule() {
        crate::bitboard::init();
        // Black to move is mated (back rank) with the halfmove clock at 100: still a loss for Black, not a draw.
        let pos = Position::from_fen("R5k1/5ppp/8/8/8/8/8/6K1 b - - 100 80").unwrap();
        let tt = Tt::new(1);
        let stop = AtomicBool::new(false);
        let mut mem = Memory::new();
        let s = Searcher::new(&tt, &stop, Limits::default(), vec![pos.hash], &par::DEFAULT, &mut mem, 0);
        assert!(pos.in_check() && pos.legal_moves().len() == 0);
        assert!(!s.is_draw(&pos));
        let quiet = Position::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 100 80").unwrap();
        assert!(s.is_draw(&quiet));
    }

    #[test]
    fn an_aborted_iteration_only_replaces_the_move_when_a_root_move_finished() {
        crate::bitboard::init();
        let pos = Position::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3").unwrap();
        let (tt, stop) = (Tt::new(1), AtomicBool::new(false));
        let mut mem = Memory::new();
        let mut s = Searcher::new(&tt, &stop, Limits::default(), vec![pos.hash], &par::DEFAULT, &mut mem, 0);
        let (previous, found) = (pos.legal_moves().as_slice()[0], pos.legal_moves().as_slice()[1]);
        s.mem.pv[0][0] = found;
        // no root move finished and raised alpha in the aborted iteration (the first move was cut off or failed low): keep the previous move
        s.pv_len[0] = 0;
        assert_eq!(aborted_best(&s, 9, previous), previous);
        // a root move finished and raised alpha: it is played
        s.pv_len[0] = 1;
        assert_eq!(aborted_best(&s, 9, previous), found);
        // the very first iteration has no previous move to compare with and is never taken from a partial result
        assert_eq!(aborted_best(&s, 1, previous), previous);
    }

    #[test]
    fn node_limited_searches_answer_with_a_legal_move_wherever_they_are_cut() {
        crate::bitboard::init();
        let pos = Position::from_fen("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7").unwrap();
        for nodes in (700..40_000).step_by(1499) {
            let mut tt = Tt::new(1);
            let stop = AtomicBool::new(false);
            let limits = Limits { nodes: Some(nodes), quiet: true, ..Default::default() };
            let r = search(&pos, vec![pos.hash], limits, &mut tt, &stop, &mut vec_of(1));
            assert!(pos.legal_moves().as_slice().contains(&r.best), "node limit {nodes}");
        }
    }

    #[test]
    fn a_forced_move_is_answered_at_once() {
        crate::bitboard::init();
        let pos = Position::from_fen("8/8/8/8/8/8/8/K1kq4 w - - 0 1").unwrap();
        assert_eq!(pos.legal_moves().len(), 1);
        let mut tt = Tt::new(1);
        let stop = AtomicBool::new(false);
        let limits = Limits { soft_ms: Some(1000), hard_ms: Some(3000), managed: true, quiet: true, ..Default::default() };
        let t0 = Instant::now();
        let r = search(&pos, vec![pos.hash], limits, &mut tt, &stop, &mut vec_of(1));
        assert_eq!(r.best.to_uci(), "a1a2");
        assert!(r.nodes < 100 && t0.elapsed().as_millis() < 500, "{} nodes", r.nodes);
    }

    #[test]
    fn smp_search_returns_a_legal_move() {
        crate::bitboard::init();
        let pos = Position::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3").unwrap();
        let mut tt = Tt::new(4);
        let stop = AtomicBool::new(false);
        let limits = Limits { depth: Some(8), quiet: true, ..Default::default() };
        let r = search(&pos, vec![pos.hash], limits, &mut tt, &stop, &mut vec_of(4));
        assert!(pos.legal_moves().as_slice().contains(&r.best));
        assert!(r.nodes > 0);
    }

    #[test]
    fn two_knights_against_a_bare_king_is_a_draw() {
        crate::bitboard::init();
        let knn = Position::from_fen("8/8/8/4n3/8/3nK2k/8/8 w - - 0 106").unwrap();
        assert!(knights_vs_bare_king(&knn));
        assert!(!insufficient_material(&knn));
        for fen in ["8/8/8/4n3/8/3nK2k/7p/8 w - - 0 106", "8/8/8/4n3/8/4K2k/3N4/8 w - - 0 106", "8/8/8/4n3/8/3bK2k/8/8 w - - 0 106"] {
            assert!(!knights_vs_bare_king(&Position::from_fen(fen).unwrap()), "{fen}");
        }
        let mut tt = Tt::new(4);
        let stop = AtomicBool::new(false);
        let limits = Limits { depth: Some(8), quiet: true, ..Default::default() };
        assert_eq!(search(&knn, vec![knn.hash], limits, &mut tt, &stop, &mut vec_of(1)).score, 0);
    }

    #[test]
    fn a_dead_draw_is_worth_nothing_in_quiescence() {
        crate::bitboard::init();
        let (tt, stop, mut mem) = (Tt::new(1), AtomicBool::new(false), Memory::new());
        mem.drift.fill(50 * 256); // what other endings taught must not be added
        for fen in ["8/8/4k3/8/8/3BK3/8/8 w - - 0 1", "8/8/4k3/8/8/3NK3/8/8 b - - 0 1", "8/8/4k3/8/8/2NNK3/8/8 w - - 0 1"] {
            let p = Position::from_fen(fen).unwrap();
            mem.nn.set_root(&p);
            let mut s = Searcher::new(&tt, &stop, Limits::default(), vec![p.hash], &par::DEFAULT, &mut mem, 0);
            assert_eq!(s.qsearch(&p, -INF, INF, 0), 0, "{fen}");
        }
    }

    #[test]
    fn the_correction_does_not_learn_from_the_tablebases() {
        crate::bitboard::init();
        let p = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
        for (score, learns) in [(tb::TB_WIN - 5, false), (tb::TB_WIN - 500, false), (6000, true)] {
            let (tt, stop, mut mem) = (Tt::new(1), AtomicBool::new(false), Memory::new());
            mem.nn.set_root(&p);
            for &m in p.legal_moves().as_slice() {
                tt.store(p.make(m).hash, Move(0), to_tt(-score, 1), 20, EXACT, false);
            }
            let mut s = Searcher::new(&tt, &stop, Limits::default(), vec![p.hash], &par::DEFAULT, &mut mem, 0);
            assert_eq!(s.negamax(&p, 2, 5000, 5001, 0, true, true), score);
            assert_eq!(mem.drift.iter().any(|&v| v != 0), learns, "{score}");
        }
    }

    /// Read at another ply, a win of the endgame tables is as far as if it had been found there; an evaluation does not move.
    #[test]
    fn the_hash_table_keeps_distances() {
        for win in [tb::TB_WIN, MATE] {
            assert_eq!(from_tt(to_tt(win - 5, 5), 9), win - 9);
            assert_eq!(from_tt(to_tt(5 - win, 5), 9), 9 - win);
        }
        assert_eq!(from_tt(to_tt(6000, 5), 9), 6000);
    }

    /// The answer of the endgame tables is kept in the hash table: without their files a second visit still gets it (needs `RICTUS_TB`).
    #[cfg(feature = "syzygy")]
    #[test]
    fn the_tables_are_read_once() {
        let Ok(dir) = std::env::var("RICTUS_TB") else { return };
        let _one = tb::ONE.lock();
        crate::bitboard::init();
        for (fen, w) in [("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", 1), ("4k3/8/8/8/8/8/8/3QK3 b - - 0 1", -1), ("4k3/8/8/8/8/8/8/3BK3 w - - 0 1", 0)] {
            let p = Position::from_fen(fen).unwrap();
            let (tt, stop, mut mem) = (Tt::new(1), AtomicBool::new(false), Memory::new());
            mem.nn.set_root(&p);
            let mut s = Searcher::new(&tt, &stop, Limits::default(), vec![p.hash], &par::DEFAULT, &mut mem, 0);
            tb::set_path(&dir).unwrap();
            assert_eq!(s.negamax(&p, 3, -1, 0, 5, true, true), w * (tb::TB_WIN - 5), "{fen}");
            tb::set_path("").unwrap();
            assert_eq!(s.negamax(&p, 7, -1, 0, 9, true, true), w * (tb::TB_WIN - 9), "{fen}");
        }
    }

    #[test]
    fn takes_free_queen() {
        assert_eq!(best("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", 3).to_uci(), "d1d5");
    }
}
