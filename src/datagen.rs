//! Self-play data generation (`rictus datagen`) and conversion of game records to bullet's text format (`rictus convert`).
//!
//! A game record is one line: `result;start_fen;move:score move:score ...`
//! - `result` is White-relative (1.0 / 0.5 / 0.0), `start_fen` is the position after the random opening plies,
//! - `score` is the search score in centipawns from the side to move's point of view, at the soft node budget.
//! Keeping whole games (not 32-byte records) lets filters and labels be changed later without regenerating.
use crate::board::*;
use crate::search::{insufficient_material, search, Limits, Memory, MATE_BOUND};
use crate::tt::Tt;
use std::io::{BufRead, BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

const MAX_GAME_PLIES: usize = 600;
/// A game is over once the same side is this far ahead (cp) for so many plies in a row. Beyond 1500 the label is 0 or 1 whatever the position, so little
/// is learned there. On 118,742 stored G3 games: 58.5 % of them end earlier, 8.9 % fewer moves, 5.6 % less time; 8 games had not been won by that side,
/// all drawn, and a deep search finds 5 of the 8 really won (three were stalemate tricks).
const DECIDED: (i32, u32) = (1500, 4);

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        // splitmix64 scramble so nearby seeds give unrelated streams
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Rng((z ^ (z >> 31)) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[derive(Clone, Copy)]
pub struct Config {
    pub soft_nodes: u64,
    /// Opening plies are rejected when the score after them is outside +/- this many centipawns.
    pub opening_bound: i32,
    /// Transposition table size per worker, in MB.
    pub hash_mb: usize,
}

fn limits(cfg: &Config, pos: &Position) -> Limits {
    // A position in check is never trained on: only its move matters, and a quarter of the nodes finds one (6 % less time per game).
    let soft = if pos.in_check() { cfg.soft_nodes / 4 } else { cfg.soft_nodes };
    // hard cap at 8x the soft budget guards against search blow-ups
    Limits { soft_nodes: Some(soft), nodes: Some(soft * 8), quiet: true, ..Default::default() }
}

/// Plays one game; `None` when the random opening is unusable.
fn play_game(rng: &mut Rng, tt: &mut Tt, mem: &mut [Box<Memory>], cfg: &Config, stop: &AtomicBool) -> Option<String> {
    tt.clear();
    mem.iter_mut().for_each(|m| m.clear()); // a game depends on its seed only
    // alternate 8 and 9 random plies so the side to move at the start is not always White
    let plies = 8 + (rng.next() & 1) as usize;
    let mut pos = Position::startpos();
    for _ in 0..plies {
        let moves = pos.legal_moves();
        if moves.len() == 0 {
            return None;
        }
        pos = pos.make(moves.as_slice()[rng.below(moves.len())]);
    }
    if pos.legal_moves().len() == 0 {
        return None;
    }
    let opening = search(&pos, vec![pos.hash], limits(cfg, &pos), tt, stop, mem);
    if opening.score.abs() > cfg.opening_bound {
        return None;
    }

    let start_fen = pos.to_fen();
    let mut first = Some(opening); // the opening check already searched the first position
    let mut hist = vec![pos.hash];
    let mut moves = String::new();
    let (mut ahead, mut plies_ahead) = (0, 0);
    let result = loop {
        if pos.legal_moves().len() == 0 {
            break if !pos.in_check() { 0.5 } else if pos.stm == WHITE { 0.0 } else { 1.0 };
        }
        let repeats = hist.iter().filter(|&&h| h == pos.hash).count();
        if pos.halfmove >= 100 || insufficient_material(&pos) || repeats >= 3 || hist.len() > MAX_GAME_PLIES {
            break 0.5;
        }
        let r = first.take().unwrap_or_else(|| search(&pos, hist.clone(), limits(cfg, &pos), tt, stop, mem));
        if stop.load(Ordering::Relaxed) || r.best == Move(0) {
            return None; // aborted or broken search: drop the unfinished game
        }
        if !moves.is_empty() {
            moves.push(' ');
        }
        moves.push_str(&format!("{}:{}", r.best.to_uci(), r.score));
        let white = if pos.stm == WHITE { r.score } else { -r.score };
        let side = if white.abs() < DECIDED.0 { 0 } else { white.signum() };
        plies_ahead = if side != 0 && side == ahead { plies_ahead + 1 } else { (side != 0) as u32 };
        ahead = side;
        if plies_ahead >= DECIDED.1 {
            break if side > 0 { 1.0 } else { 0.0 };
        }
        pos = pos.make(r.best);
        hist.push(pos.hash);
    };
    Some(format!("{result:.1};{start_fen};{moves}"))
}

/// Counts the games already stored under `prefix` (`<prefix>.<n>.rec`), after cutting off a half-written last line (power cut).
fn existing_games(prefix: &str) -> std::io::Result<u64> {
    let path = std::path::Path::new(prefix);
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let stem = format!("{}.", path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default());
    let mut games = 0;
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        let name = p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        if !(name.starts_with(&stem) && name.ends_with(".rec")) {
            continue;
        }
        let mut bytes = std::fs::read(&p)?;
        let keep = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        if keep < bytes.len() {
            bytes.truncate(keep); // a game without its newline was cut mid-write: drop it
            // shorten the file in place: rewriting it would lose every game if the machine stopped again during the write
            std::fs::OpenOptions::new().write(true).open(&p)?.set_len(keep as u64)?;
        }
        games += bytes.iter().filter(|&&b| b == b'\n').count() as u64;
    }
    Ok(games)
}

/// `rictus datagen <games> <threads> <out_prefix> [soft_nodes] [seed] [hash_mb] [--resume] [--minutes M]`
/// `games` is the total wanted. Without `--resume` the run refuses to touch an existing output; with it, games already stored are
/// counted, a torn last line is cut off, new games are appended with a fresh random stream, and only the missing games are played.
pub fn run(args: &[String]) {
    let resume = args.iter().any(|a| a == "--resume");
    // `--minutes M`: stop starting new games after M minutes (games in progress finish), for nightly runs; combine with --resume.
    let minutes: Option<f64> = args.iter().position(|a| a == "--minutes").and_then(|i| args.get(i + 1)).and_then(|m| m.parse().ok());
    let deadline = minutes.map(|m| std::time::Instant::now() + std::time::Duration::from_secs_f64(m * 60.0));
    let mut skip_next = false;
    let args: Vec<String> = args
        .iter()
        .filter(|a| {
            let drop = *a == "--resume" || *a == "--minutes" || skip_next;
            skip_next = *a == "--minutes";
            !drop
        })
        .cloned()
        .collect();
    let games: u64 = args.first().and_then(|a| a.parse().ok()).unwrap_or(100);
    let threads: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(1);
    let prefix = args.get(2).cloned().unwrap_or_else(|| "datagen".to_string());
    let cfg = Config { soft_nodes: args.get(3).and_then(|a| a.parse().ok()).unwrap_or(5000), opening_bound: 300,
        hash_mb: args.get(5).and_then(|a| a.parse().ok()).unwrap_or(16),
    };
    let mut seed: u64 = args.get(4).and_then(|a| a.parse().ok()).unwrap_or(1);

    let existing = existing_games(&prefix).unwrap_or(0);
    if existing > 0 && !resume {
        eprintln!("{existing} games already stored under {prefix}.*.rec: pass --resume to continue them, or use another prefix");
        std::process::exit(1);
    }
    if resume && existing > 0 {
        seed ^= existing.wrapping_mul(0x9E37_79B9_7F4A_7C15); // a resumed run must not replay the games already stored
        eprintln!("resuming: {existing} games stored, {} to play", games.saturating_sub(existing));
    }

    let done = Arc::new(AtomicU64::new(existing));
    let stop = Arc::new(AtomicBool::new(false));
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let (done, stop, prefix) = (done.clone(), stop.clone(), prefix.clone());
            // same 16 MiB stack as the search threads: a game's search recursion must never depend on the 2 MiB default
            std::thread::Builder::new().stack_size(16 << 20).spawn(move || {
                let thread_seed = seed.wrapping_mul(1_000_003).wrapping_add(t as u64);
                let mut rng = Rng::new(thread_seed);
                let mut tt = Tt::new(cfg.hash_mb);
                let mut mem = [Memory::new()];
                let file = std::fs::OpenOptions::new().create(true).append(true).open(format!("{prefix}.{t}.rec")).expect("cannot create output");
                let mut out = BufWriter::new(file);
                while done.load(Ordering::Relaxed) < games && deadline.is_none_or(|d| std::time::Instant::now() < d) {
                    if let Some(line) = play_game(&mut rng, &mut tt, &mut mem, &cfg, &stop) {
                        writeln!(out, "{line}").unwrap();
                        out.flush().unwrap();
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if n % 1000 == 0 {
                            eprintln!("{n} games");
                        }
                    }
                }
            }).expect("cannot start datagen worker")
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    eprintln!("done: {} games, seed {seed}, soft nodes {}", done.load(Ordering::Relaxed), cfg.soft_nodes);
}

/// Replays one record and appends bullet text lines (`FEN | white_score_cp | white_result`) for the kept positions.
/// `drop_streaks = Some((cp, plies))` drops, in drawn games, every position inside a run of at least `plies` consecutive scores with
/// |score| >= `cp`: such labels (0.5 at +670) come from endings the engine could not convert, so they are noise. Positions are
/// dropped, never relabelled, so genuine fortresses cannot be turned into "wins".
fn convert_record(line: &str, out: &mut impl Write, drop_streaks: Option<(i32, usize)>) -> Result<usize, String> {
    let mut parts = line.splitn(3, ';');
    let (result, fen, moves) = (parts.next().ok_or("no result")?, parts.next().ok_or("no fen")?, parts.next().unwrap_or(""));
    let mut pos = Position::from_fen(fen)?;
    let mut kept = 0;
    let toks: Vec<&str> = moves.split_whitespace().collect();
    let mut dropped = vec![false; toks.len()];
    if let (Some((cp, min_len)), true) = (drop_streaks, result == "0.5") {
        let big: Vec<bool> = toks
            .iter()
            .map(|t| t.rsplit_once(':').and_then(|(_, s)| s.parse::<i32>().ok()).is_some_and(|s| s.abs() >= cp && s.abs() < MATE_BOUND))
            .collect();
        let mut i = 0;
        while i < big.len() {
            if !big[i] {
                i += 1;
                continue;
            }
            let start = i;
            while i < big.len() && big[i] {
                i += 1;
            }
            if i - start >= min_len {
                dropped[start..i].fill(true);
            }
        }
    }
    for (ply, tok) in toks.iter().copied().enumerate() {
        let (uci, score) = tok.rsplit_once(':').ok_or_else(|| format!("bad token {tok}"))?;
        let score: i32 = score.parse().map_err(|_| format!("bad score {tok}"))?;
        let m = pos.legal_moves().as_slice().iter().copied().find(|m| m.to_uci() == uci).ok_or_else(|| format!("illegal {uci}"))?;
        let quiet = m.flag() & F_CAPTURE == 0 && !m.is_promo();
        if quiet && !dropped[ply] && !pos.in_check() && score.abs() < MATE_BOUND {
            let white_score = if pos.stm == WHITE { score } else { -score };
            writeln!(out, "{} | {white_score} | {result}", pos.to_fen()).map_err(|e| e.to_string())?;
            kept += 1;
        }
        pos = pos.make(m);
    }
    Ok(kept)
}

/// `rictus convert <records.rec>... -- <train.txt> [<holdout.txt> <every>]`: filters positions and writes bullet's
/// text format. With a holdout file, every `every`-th game goes there instead (split by game, never by position).
pub fn convert(args: &[String]) {
    let split = args.iter().position(|a| a == "--").expect("usage: convert <records...> -- <out.txt> [<holdout.txt> <every>]");
    let create = |p: &str| BufWriter::new(std::fs::File::create(p).expect("cannot create output"));
    let mut train = create(&args[split + 1]);
    let mut holdout = args.get(split + 2).map(|p| create(p));
    let every: u64 = args.get(split + 3).and_then(|a| a.parse().ok()).unwrap_or(100).max(1);
    // RICTUS_DROP_DRAWN_STREAK="600:20": drop positions in runs of >= 20 plies at |score| >= 600 inside drawn games (training file only)
    let drop_streaks = std::env::var("RICTUS_DROP_DRAWN_STREAK").ok().and_then(|v| {
        let (cp, n) = v.split_once(':')?;
        Some((cp.parse().ok()?, n.parse().ok()?))
    });
    let (mut games, mut positions, mut held) = (0u64, 0u64, 0u64);
    for path in &args[..split] {
        for line in std::io::BufReader::new(std::fs::File::open(path).expect("cannot open input")).lines() {
            let line = line.unwrap();
            if line.is_empty() {
                continue;
            }
            let to_holdout = holdout.is_some() && games % every == 0;
            let result = match holdout.as_mut() {
                Some(h) if to_holdout => convert_record(&line, h, None),
                _ => convert_record(&line, &mut train, drop_streaks),
            };
            match result {
                Ok(n) if to_holdout => held += n as u64,
                Ok(n) => positions += n as u64,
                Err(e) => eprintln!("skipped a record: {e}"),
            }
            games += 1;
        }
    }
    train.flush().unwrap();
    if let Some(h) = holdout.as_mut() {
        h.flush().unwrap();
    }
    eprintln!("{games} games, {positions} training positions, {held} held-out positions");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fen_round_trip() {
        crate::bitboard::init();
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",
        ] {
            assert_eq!(Position::from_fen(fen).unwrap().to_fen(), fen);
        }
    }

    #[test]
    fn convert_flips_black_scores_and_filters() {
        crate::bitboard::init();
        // White plays e2e4 (+30), Black replies c7c5 (-20 from Black's view), White captures nothing special,
        // then a capture (not kept) and a mate-score move (not kept).
        let line = "1.0;rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1;e2e4:30 c7c5:-20 g1f3:25 c5c4:-18";
        let mut out = Vec::new();
        assert_eq!(convert_record(line, &mut out, None).unwrap(), 4);
        let text = String::from_utf8(out).unwrap();
        let scores: Vec<&str> = text.lines().map(|l| l.split(" | ").nth(1).unwrap()).collect();
        assert_eq!(scores, ["30", "20", "25", "18"]); // Black-to-move scores are negated to White's side
        assert!(text.lines().all(|l| l.ends_with(" | 1.0")));

        let filtered = "0.5;rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1;e2e4:30 d7d5:-10 e4d5:20 d8d5:-31000";
        let mut out = Vec::new();
        // e4d5 is a capture (skipped), d8d5 is a capture with a mate score (skipped)
        assert_eq!(convert_record(filtered, &mut out, None).unwrap(), 2);
    }

    #[test]
    fn drawn_streaks_are_dropped_not_relabelled() {
        crate::bitboard::init();
        // Four quiet moves, all scored +700 for the mover: a streak of 4 >= 3 in a drawn game is dropped, in a won game it is kept.
        let moves = "e2e4:700 e7e5:-700 g1f3:700 b8c6:-700";
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
        assert_eq!(convert_record(&format!("0.5;{start};{moves}"), &mut a, Some((600, 3))).unwrap(), 0);
        assert_eq!(convert_record(&format!("1.0;{start};{moves}"), &mut b, Some((600, 3))).unwrap(), 4);
        assert_eq!(convert_record(&format!("0.5;{start};{moves}"), &mut c, Some((600, 5))).unwrap(), 4); // streak shorter than the minimum
    }

    #[test]
    fn resume_continues_a_stored_run_and_repairs_a_torn_line() {
        crate::bitboard::init();
        let dir = std::env::temp_dir().join(format!("rictus-resume-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("t").to_string_lossy().into_owned();
        let args = |games: &str| -> Vec<String> { [games, "2", &prefix, "100", "5", "1"].iter().map(|s| s.to_string()).collect() };
        run(&args("6"));
        let count = || existing_games(&prefix).unwrap();
        let first = count();
        assert!(first >= 6);
        // simulate a power cut in the middle of a game: a record without its newline
        let f0 = format!("{prefix}.0.rec");
        let before = std::fs::read(&f0).unwrap();
        let mut torn = before.clone();
        torn.extend_from_slice(b"1.0;rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1;e2e4:3");
        std::fs::write(&f0, &torn).unwrap();
        assert_eq!(count(), first); // the torn tail is cut off and not counted
        assert_eq!(std::fs::read(&f0).unwrap(), before);
        let mut resumed = args("10");
        resumed.push("--resume".to_string());
        run(&resumed);
        assert!(count() >= 10);
        assert!(std::fs::read(&f0).unwrap().starts_with(&before)); // earlier games are kept untouched
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn minutes_limit_stops_a_long_run() {
        crate::bitboard::init();
        let dir = std::env::temp_dir().join(format!("rictus-minutes-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("m").to_string_lossy().into_owned();
        // 1,000,000 games wanted but only 0.03 minutes (1.8 s) allowed
        let args: Vec<String> = ["1000000", "2", &prefix, "100", "9", "1", "--minutes", "0.03"].iter().map(|s| s.to_string()).collect();
        run(&args);
        let n = existing_games(&prefix).unwrap();
        assert!(n >= 1 && n < 1_000_000, "{n} games");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_game_depends_on_its_seed_only() {
        crate::bitboard::init();
        let cfg = Config { soft_nodes: 500, opening_bound: 10_000, hash_mb: 1 };
        let (mut tt, mut mem) = (Tt::new(1), [Memory::new()]);
        let mut play = |seed: u64| play_game(&mut Rng::new(seed), &mut tt, &mut mem, &cfg, &AtomicBool::new(false));
        let first = (1..9).find(|&seed| play(seed).is_some()).unwrap();
        let game = play(first);
        play(first + 10);
        assert_eq!(play(first), game);
    }

    #[test]
    fn a_decided_game_stops_with_the_right_winner() {
        crate::bitboard::init();
        let cfg = Config { soft_nodes: 200, opening_bound: 10_000, hash_mb: 1 };
        let (mut tt, mut mem, mut rng) = (Tt::new(1), [Memory::new()], Rng::new(11));
        let mut stopped = 0;
        for _ in 0..40 {
            let Some(line) = play_game(&mut rng, &mut tt, &mut mem, &cfg, &AtomicBool::new(false)) else { continue };
            let f: Vec<&str> = line.split(';').collect();
            let first = if f[1].contains(" w ") { 1 } else { -1 };
            let white: Vec<i32> = f[2].split(' ').enumerate().map(|(i, t)| t.rsplit_once(':').unwrap().1.parse::<i32>().unwrap() * if i % 2 == 0 { first } else { -first }).collect();
            let run = |s: &[i32]| s.iter().all(|&v| v >= 1500) || s.iter().all(|&v| v <= -1500);
            assert!(!white.windows(4).rev().skip(1).any(run), "the game went on: {line}");
            if white.len() >= 4 && run(&white[white.len() - 4..]) {
                assert_eq!(f[0], if white[white.len() - 1] > 0 { "1.0" } else { "0.0" });
                stopped += 1;
            }
        }
        assert!(stopped > 5);
    }

    #[test]
    fn datagen_plays_a_valid_game() {
        crate::bitboard::init();
        let cfg = Config { soft_nodes: 200, opening_bound: 10_000, hash_mb: 1 };
        let mut tt = Tt::new(1);
        let stop = AtomicBool::new(false);
        let mut rng = Rng::new(7);
        let line = loop {
            if let Some(l) = play_game(&mut rng, &mut tt, &mut [Memory::new()], &cfg, &stop) {
                break l;
            }
        };
        let mut out = Vec::new();
        let kept = convert_record(&line, &mut out, None).unwrap(); // replays every move: all must be legal
        assert!(kept > 0);
    }
}
