//! Syzygy tablebase probing through the `pyrrhic-rs` library (cargo feature `syzygy`, off by default).
//! Without the feature, or before `SyzygyPath` is set, `max_pieces()` is 0 and nothing is probed.

use crate::board::*;

/// Score of a tablebase win at the root of the tree: below every mate score, so it is never printed as a mate.
pub const TB_WIN: i32 = 20_000;

#[cfg(feature = "syzygy")]
mod imp {
    use super::*;
    use crate::bitboard::*;
    use pyrrhic_rs::{Color, DtzProbeValue, EngineAdapter, Piece, TableBases, WdlProbeResult};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::RwLock;

    #[derive(Clone)]
    struct Adapter;

    impl EngineAdapter for Adapter {
        fn pawn_attacks(color: Color, sq: u64) -> u64 {
            PAWN_ATT[if color == Color::White { WHITE } else { BLACK }][sq as usize]
        }
        fn knight_attacks(sq: u64) -> u64 {
            KNIGHT_ATT[sq as usize]
        }
        fn bishop_attacks(sq: u64, occ: u64) -> u64 {
            bishop_attacks(sq as usize, occ)
        }
        fn rook_attacks(sq: u64, occ: u64) -> u64 {
            rook_attacks(sq as usize, occ)
        }
        fn king_attacks(sq: u64) -> u64 {
            KING_ATT[sq as usize]
        }
        fn queen_attacks(sq: u64, occ: u64) -> u64 {
            bishop_attacks(sq as usize, occ) | rook_attacks(sq as usize, occ)
        }
    }

    static TB: RwLock<Option<TableBases<Adapter>>> = RwLock::new(None);
    static MAX: AtomicU32 = AtomicU32::new(0);

    pub fn set_path(path: &str) -> Result<u32, String> {
        let mut tb = TB.write().unwrap();
        MAX.store(0, Ordering::Relaxed);
        *tb = None; // the library allows one instance: free the old one first
        if path.is_empty() || path == "<empty>" {
            return Ok(0);
        }
        let path = &for_library(path);
        let max = largest_on_disk(path);
        if max == 0 {
            return Err("no .rtbw file in that directory".into());
        }
        let new = TableBases::<Adapter>::new(path).map_err(|e| format!("{e:?}"))?;
        *tb = Some(new);
        MAX.store(max, Ordering::Relaxed);
        Ok(max)
    }

    /// The library separates the directories by colons, even on Windows: it gets them without their drive letter and reads them on the current drive, so
    /// the engine moves to the drive of the first one.
    // shortcut: tables on two drives are not all found (`largest_on_disk` tells what is), until the library accepts semicolons.
    pub(super) fn for_library(path: &str) -> String {
        if !cfg!(windows) {
            return path.into();
        }
        let after_drive = |d: &str| if d.get(1..2) == Some(":") { 2 } else { 0 };
        let drive = format!("{}\\", &path[..after_drive(path)]);
        if drive.len() > 1 && !std::env::current_dir().is_ok_and(|here| here.starts_with(&drive)) {
            let _ = std::env::set_current_dir(&drive);
        }
        path.split(';').map(|d| &d[after_drive(d)..]).collect::<Vec<_>>().join(":")
    }

    /// Piece count of the largest WDL table present. The library's own `max_pieces` says 7 even for an empty directory.
    fn largest_on_disk(path: &str) -> u32 {
        path.split(':')
            .filter_map(|d| std::fs::read_dir(d).ok())
            .flatten()
            .filter_map(|e| e.ok()?.file_name().to_str()?.strip_suffix(".rtbw").map(|s| s.len() as u32 - s.contains('v') as u32))
            .max()
            .unwrap_or(0)
    }

    pub fn max_pieces() -> u32 {
        MAX.load(Ordering::Relaxed)
    }

    fn ep(p: &Position) -> u32 {
        if p.ep == NO_EP { 0 } else { p.ep as u32 }
    }

    /// Win / draw / loss for the side to move as +1 / 0 / -1. Only valid with a zero halfmove clock and no castling rights.
    pub fn wdl(p: &Position) -> Option<i32> {
        let tb = TB.read().unwrap();
        let [pawns, knights, bishops, rooks, queens, kings] = p.pieces;
        let r = tb.as_ref()?.probe_wdl(p.colors[WHITE], p.colors[BLACK], kings, queens, rooks, bishops, knights, pawns, ep(p), p.stm == WHITE);
        match r.ok()? {
            WdlProbeResult::Win => Some(1),
            WdlProbeResult::Loss => Some(-1),
            // cursed wins and blessed losses are draws under the fifty-move rule
            _ => Some(0),
        }
    }

    /// DTZ-optimal root move and its score. Not thread safe: call before the helper threads start.
    pub fn root_move(p: &Position) -> Option<(Move, i32)> {
        let tb = TB.read().unwrap();
        let [pawns, knights, bishops, rooks, queens, kings] = p.pieces;
        let r = tb
            .as_ref()?
            .probe_root(p.colors[WHITE], p.colors[BLACK], kings, queens, rooks, bishops, knights, pawns, p.halfmove as u32, ep(p), p.stm == WHITE)
            .ok()?;
        let DtzProbeValue::DtzResult(d) = r.root else { return None };
        let promo = match d.promotion {
            Piece::Queen => "q",
            Piece::Rook => "r",
            Piece::Bishop => "b",
            Piece::Knight => "n",
            _ => "",
        };
        let sq = |s: u8| format!("{}{}", (b'a' + s % 8) as char, s / 8 + 1);
        let uci = format!("{}{}{promo}", sq(d.from_square), sq(d.to_square));
        let m = p.legal_moves().as_slice().iter().copied().find(|m| m.to_uci() == uci)?;
        let score = match d.wdl {
            WdlProbeResult::Win => TB_WIN,
            WdlProbeResult::Loss => -TB_WIN,
            _ => 0,
        };
        Some((m, score))
    }
}

#[cfg(not(feature = "syzygy"))]
mod imp {
    use super::*;
    pub fn max_pieces() -> u32 {
        0
    }
    pub fn wdl(_: &Position) -> Option<i32> {
        None
    }
    pub fn root_move(_: &Position) -> Option<(Move, i32)> {
        None
    }
}

pub use imp::*;

/// Position that the tablebases can answer: few enough pieces and no castling rights.
pub fn covered(p: &Position) -> bool {
    let max = max_pieces();
    max > 0 && p.castling == 0 && p.occupied().count_ones() <= max
}

/// The library has one global instance: one test at a time.
#[cfg(all(test, feature = "syzygy"))]
pub static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(all(test, feature = "syzygy"))]
mod tests {
    use super::*;

    /// Needs the 3-4-5 piece files: `RICTUS_TB=<dir> cargo test --features syzygy -- --test-threads=1`.
    #[test]
    #[cfg(windows)]
    fn the_library_gets_windows_directories_without_their_drive() {
        use super::imp::for_library;
        let here = std::env::current_dir().unwrap();
        let drive = &here.to_str().unwrap()[..2];
        assert_eq!(for_library(&format!(r"{drive}\a b;{drive}\c;d")), r"\a b:\c:d");
        assert_eq!(for_library("tables"), "tables");
        assert_eq!(std::env::current_dir().unwrap(), here);
    }

    #[test]
    fn known_results() {
        let Ok(dir) = std::env::var("RICTUS_TB") else { return };
        let _one = ONE.lock();
        crate::bitboard::init();
        assert!(set_path("no-such-directory").is_err() && max_pieces() == 0);
        assert!(set_path(&dir).unwrap() >= 5);
        let fen = |f| Position::from_fen(f).unwrap();
        assert_eq!(wdl(&fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")), Some(1)); // KQ v K
        assert_eq!(wdl(&fen("4k3/8/8/8/8/8/8/3QK3 b - - 0 1")), Some(-1));
        assert_eq!(wdl(&fen("4k3/8/8/8/8/8/8/3BK3 w - - 0 1")), Some(0)); // KB v K
        let p = fen("7k/4P3/8/8/8/8/8/4K3 w - - 0 1"); // promotion
        let (m, score) = root_move(&p).unwrap();
        assert_eq!(score, TB_WIN);
        assert_eq!(wdl(&p.make(m)), Some(-1), "the root move keeps the win");
    }

    /// `rictus pack --tb`: a won ending that was drawn counts as won, before the tables' first position too, and its run of high scores is kept.
    #[test]
    fn tables_correct_the_results_of_games() {
        let Ok(dir) = std::env::var("RICTUS_TB") else { return };
        let _one = ONE.lock();
        crate::bitboard::init();
        let line = "0.5;4k3/8/8/8/8/2p5/3P1P2/4K2R w - - 0 1;h1h2:700 e8e7:-700 d2c3:700 e7e6:-700 h2h3:700 e6e7:-700";
        let options = crate::pack::Options { every: 0, drop_streaks: Some((600, 4)), td: None };
        let results = |out: &mut Vec<crate::pack::Kept>| {
            crate::pack::game(line, &options, out).unwrap();
            out.iter().map(|k| k.2).collect::<Vec<_>>()
        };
        let mut out = Vec::new();
        set_path("").unwrap();
        assert!(results(&mut out).is_empty(), "without the tables: a drawn game with a long run of high scores");
        set_path(&dir).unwrap();
        assert_eq!(results(&mut out), [2, 0, 0, 2, 0], "won by white, seen from the side to move (the capture is not kept)");
        set_path("").unwrap();
    }

    /// Two different files answer here: the result tables (`wdl`, used inside the search) and the distance tables (`root_move`).
    #[test]
    fn results_agree_with_the_distance_tables() {
        let Ok(dir) = std::env::var("RICTUS_TB") else { return };
        let _one = ONE.lock();
        set_path(&dir).unwrap();
        let mut r = 0x0F1E_2D3C_4B5A_6978u64;
        let mut next = |n: usize| {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            (r >> 20) as usize % n
        };
        let mut seen = [0; 3];
        while seen.iter().sum::<i32>() < 20_000 {
            let mut board = [b'.'; 64];
            let mut put = |c: u8, next: &mut dyn FnMut(usize) -> usize| loop {
                let sq = next(64);
                if board[sq] == b'.' && !(c.eq_ignore_ascii_case(&b'p') && (sq < 8 || sq > 55)) {
                    board[sq] = c;
                    break;
                }
            };
            put(b'K', &mut next);
            put(b'k', &mut next);
            for _ in 0..1 + next(3) {
                put(b"PNBRQpnbrq"[next(10)], &mut next);
            }
            let rows: Vec<String> = board.chunks(8).map(|r| r.iter().map(|&c| if c == b'.' { '1' } else { c as char }).collect()).collect();
            let Ok(p) = Position::from_fen(&format!("{} {} - - 0 1", rows.join("/"), ["w", "b"][next(2)])) else { continue };
            let Some((m, score)) = root_move(&p) else { continue }; // mate, stalemate or kings side by side
            let result = wdl(&p).unwrap();
            assert_eq!(score.signum(), result, "{}", p.to_fen());
            assert_eq!(wdl(&p.make(m)).unwrap(), -result, "{} {}", p.to_fen(), m.to_uci());
            seen[(result + 1) as usize] += 1;
        }
        assert!(seen.iter().all(|&n| n > 1000), "{seen:?}");
    }
}
