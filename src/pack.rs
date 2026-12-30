//! `rictus pack`: game records straight to one shuffled training file, without any text in between.
//!
//! Pass 1 replays every game and drops each kept position into one of K chunk files at random. Pass 2 loads the chunks one after the other, shuffles
//! each in memory and appends it to the output. A chunk is a random sample of the whole, so the output is fully shuffled with one chunk in memory.
//! A game is held out according to the hash of its first position: always the same games, whatever the files, their order or the day.
use crate::board::*;
use crate::datagen::Rng;
use crate::movegen::MoveList;
use crate::search::MATE_BOUND;
use crate::tb;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

const RECORD: usize = 32;
/// Record files are cut into pieces of this size, shared out between the threads.
const PIECE: u64 = 32 << 20;

pub struct Options {
    /// One game in `every` is held out (0: none).
    pub every: u64,
    /// Drops the runs of at least `.1` plies at |score| >= `.0` in drawn games (endings the engine could not convert).
    pub drop_streaks: Option<(i32, usize)>,
    /// `(lambda, k)`: the label is not the position's own score but the average of the scores to come, `lambda` per ply, down to the result.
    pub td: Option<(f64, f64)>,
}

/// bullet's 32-byte record: the board seen from the side to move (flipped vertically for black), one nibble per piece in square order.
/// `score` and `result` (0, 1, 2 half points) are the side to move's.
fn encode(pos: &Position, score: i16, result: u8) -> [u8; RECORD] {
    let flip = if pos.stm == WHITE { 0 } else { 56 };
    let view = |b: u64| if pos.stm == WHITE { b } else { b.swap_bytes() };
    let (occ, ours) = (view(pos.occupied()), view(pos.colors[pos.stm]));
    let mut r = [0u8; RECORD];
    r[..8].copy_from_slice(&occ.to_le_bytes());
    let (mut left, mut n) = (occ, 0);
    while left != 0 {
        let sq = left.trailing_zeros() as usize;
        left &= left - 1;
        let piece = pos.mailbox[sq ^ flip] | if ours >> sq & 1 == 0 { 8 } else { 0 };
        r[8 + n / 2] |= piece << (4 * (n & 1));
        n += 1;
    }
    r[24..26].copy_from_slice(&score.to_le_bytes());
    r[26] = result;
    r[27] = (pos.king_sq(pos.stm) ^ flip) as u8;
    r[28] = (pos.king_sq(pos.stm ^ 1) ^ flip ^ 56) as u8;
    r
}

fn find_move(pos: &Position, uci: &str) -> Option<Move> {
    let b = uci.as_bytes();
    if b.len() < 4 || !b[..4].chunks(2).all(|s| (b'a'..=b'h').contains(&s[0]) && (b'1'..=b'8').contains(&s[1])) {
        return None;
    }
    let sq = |i: usize| (b[i] - b'a') as usize + 8 * (b[i + 1] - b'1') as usize;
    let promo = b.get(4).and_then(|c| b"nbrq".iter().position(|p| p == c));
    let mut list = MoveList::new();
    pos.pseudo_moves(&mut list);
    list.as_slice().iter().copied().find(|m| m.from() == sq(0) && m.to() == sq(2) && if m.is_promo() { promo == Some((m.flag() & 3) as usize) } else { b.len() == 4 })
}

/// A position kept for training: the board, the side to move's score, the side to move's result in half points.
pub type Kept = (Position, i16, u8);

/// Replays one record. Kept positions: the move played is quiet, the side to move is not in check, the score is not a mate.
/// With the endgame tables loaded (`--tb`), they correct the result: every position they cover gets its own, and those before get that of the first one covered.
pub fn game(line: &str, o: &Options, out: &mut Vec<Kept>) -> Result<(), String> {
    out.clear();
    let mut f = line.splitn(3, ';');
    let (result, fen, moves) = (f.next().ok_or("no result")?, f.next().ok_or("no position")?, f.next().unwrap_or(""));
    let white: u8 = match result {
        "1.0" => 2,
        "0.5" => 1,
        "0.0" => 0,
        _ => return Err(format!("bad result {result}")),
    };
    let mut plies = Vec::with_capacity(moves.len() / 8);
    for t in moves.split_whitespace() {
        let (uci, s) = t.rsplit_once(':').ok_or_else(|| format!("bad move {t}"))?;
        plies.push((uci, s.parse::<i16>().map_err(|_| format!("bad score {t}"))? as i32));
    }
    let mut pos = Position::from_fen(fen)?;
    let mut game = Vec::with_capacity(plies.len()); // position, move, white's result in half points
    let mut exact = false;
    let mut result = white;
    for &(uci, _) in &plies {
        let m = find_move(&pos, uci).ok_or_else(|| format!("illegal {uci}"))?;
        if let Some(w) = tb::covered(&pos).then(|| tb::wdl(&pos)).flatten() {
            result = (1 + if pos.stm == WHITE { w } else { -w }) as u8;
            if !std::mem::replace(&mut exact, true) {
                game.iter_mut().for_each(|g: &mut (Position, Move, u8)| g.2 = result);
            }
        }
        game.push((pos, m, result));
        pos = pos.make(m);
    }
    let mut keep = vec![true; plies.len()];
    if let (Some((cp, run)), 1) = (o.drop_streaks, white) {
        let big = |i: usize| (cp..MATE_BOUND).contains(&plies[i].1.abs());
        let mut i = 0;
        while i < plies.len() {
            let start = i;
            while i < plies.len() && big(i) {
                i += 1;
            }
            if i - start >= run {
                (start..i).for_each(|k| keep[k] = game[k].2 != 1); // still a draw according to the tables
            }
            i += 1;
        }
    }
    let labels = o.td.map(|(lambda, k)| {
        let mut g = white as f64 / 2.0; // white's expected points, from the end of the game backwards
        let mut l = vec![0i16; plies.len()];
        for i in (0..plies.len()).rev() {
            let sign = if game[i].0.stm == WHITE { 1.0 } else { -1.0 };
            g = lambda * g + (1.0 - lambda) / (1.0 + (-sign * plies[i].1 as f64 / k).exp());
            let p = g.clamp(1e-4, 1.0 - 1e-4);
            l[i] = (sign * k * (p / (1.0 - p)).ln()).round() as i16;
        }
        l
    });
    for (i, (&(_, score), (pos, m, white))) in plies.iter().zip(game).enumerate() {
        if keep[i] && m.flag() & F_CAPTURE == 0 && !m.is_promo() && score.abs() < MATE_BOUND && !pos.in_check() {
            out.push((pos, labels.as_ref().map_or(score as i16, |l| l[i]), if pos.stm == WHITE { white } else { 2 - white }));
        }
    }
    Ok(())
}

fn held_out(line: &str, every: u64) -> bool {
    let fen = line.split(';').nth(1).unwrap_or("");
    let h = fen.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3)); // FNV-1a
    every > 0 && (h ^ (h >> 29)) % every == 0
}

/// `rictus pack <out.data> <holdout.txt> <inputs>... [--every 1000] [--threads 8] [--mem-gb 4] [--drop-streak 600:20] [--td 0.95:180] [--tb <Syzygy folder>]`
/// Inputs: `.rec` game records (a last line still being written is ignored), any other file is taken as 32-byte records to mix in.
pub fn run(args: &[String]) {
    let (mut files, mut every, mut threads, mut mem_gb) = (Vec::new(), 1000u64, 8usize, 4.0f64);
    let mut o = Options { every: 0, drop_streaks: None, td: None };
    let pair = |v: &str| v.split_once(':').map(|(a, b)| (a.parse::<f64>().expect("number"), b.parse::<f64>().expect("number"))).expect("a:b");
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().expect("missing value").as_str();
        match a.as_str() {
            "--every" => every = val().parse().expect("number"),
            "--threads" => threads = val().parse().expect("number"),
            "--mem-gb" => mem_gb = val().parse().expect("number"),
            "--drop-streak" => o.drop_streaks = Some(pair(val())).map(|(a, b)| (a as i32, b as usize)),
            "--td" => o.td = Some(pair(val())),
            #[cfg(feature = "syzygy")]
            "--tb" => println!("endgame tables up to {} pieces", tb::set_path(val()).expect("--tb")),
            _ => files.push(a.clone()),
        }
    }
    o.every = every;
    assert!(files.len() >= 3, "usage: rictus pack <out.data> <holdout.txt> <inputs>... [options]");
    let (out_path, holdout_path, inputs) = (&files[0], &files[1], &files[2..]);
    let t0 = std::time::Instant::now();
    let size = |p: &String| std::fs::metadata(p).unwrap_or_else(|e| panic!("{p}: {e}")).len();
    // a game record of 1 byte gives about 3 bytes of positions
    let expected: u64 = inputs.iter().map(|p| if p.ends_with(".rec") { 4 * size(p) } else { size(p) }).sum();
    let chunks = (expected as f64 / (mem_gb * (1u64 << 30) as f64)).ceil().max(1.0) as usize;
    let chunk_path = |i: usize| format!("{out_path}.chunk{i}");
    let writers: Vec<Mutex<File>> = (0..chunks).map(|i| Mutex::new(File::create(chunk_path(i)).expect("cannot create a chunk"))).collect();
    let holdout = Mutex::new(BufWriter::new(File::create(holdout_path).expect("cannot create the holdout")));
    let pieces: Vec<(&String, u64)> = inputs.iter().flat_map(|p| (0..size(p).div_ceil(PIECE)).map(move |i| (p, i * PIECE))).collect();
    let next = AtomicUsize::new(0);
    let [games, held, kept, held_pos, bad] = [const { AtomicU64::new(0) }; 5];
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                let mut buf: Vec<Vec<u8>> = vec![Vec::with_capacity(1 << 16); chunks];
                let mut list = Vec::new();
                let mut text = String::new();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    let Some(&(path, start)) = pieces.get(i) else { break };
                    let mut rng = Rng::new(0x5EED + i as u64);
                    let mut put = |r: &[u8]| {
                        let c = rng.below(chunks);
                        buf[c].extend_from_slice(r);
                        if buf[c].len() >= 1 << 16 {
                            writers[c].lock().unwrap().write_all(&buf[c]).expect("disk full?");
                            buf[c].clear();
                        }
                    };
                    let mut f = File::open(path).expect("cannot open input");
                    f.seek(SeekFrom::Start(start)).expect("seek");
                    if !path.ends_with(".rec") {
                        let mut raw = Vec::new();
                        f.take(PIECE).read_to_end(&mut raw).expect("read");
                        raw.chunks_exact(RECORD).for_each(&mut put);
                        kept.fetch_add((raw.len() / RECORD) as u64, Relaxed);
                        continue;
                    }
                    let mut r = BufReader::with_capacity(1 << 20, f);
                    let mut at = start;
                    let mut line = String::new();
                    if start > 0 {
                        // the line that crosses the border belongs to the piece before: step back one byte in case a line starts exactly here
                        r.seek(SeekFrom::Start(start - 1)).expect("seek");
                        at = start - 1 + r.read_line(&mut line).expect("read") as u64;
                    }
                    while at < start + PIECE {
                        line.clear();
                        let n = r.read_line(&mut line).expect("read");
                        if n == 0 || !line.ends_with('\n') {
                            break; // the end, or a game still being written
                        }
                        at += n as u64;
                        let l = line.trim_end();
                        if l.is_empty() {
                            continue;
                        }
                        let out = held_out(l, o.every);
                        // the holdout keeps its own scores and every position: nets trained on other labels stay comparable
                        let opts = if out { &Options { every: 0, drop_streaks: None, td: None } } else { &o };
                        if let Err(e) = game(l, opts, &mut list) {
                            eprintln!("skipped a game of {path}: {e}");
                            bad.fetch_add(1, Relaxed);
                            continue;
                        }
                        if out {
                            text.clear();
                            for (p, s, r) in &list {
                                let (s, r) = if p.stm == WHITE { (*s, *r) } else { (-s, 2 - r) };
                                text += &format!("{} | {s} | {}\n", p.to_fen(), ["0.0", "0.5", "1.0"][r as usize]);
                            }
                            holdout.lock().unwrap().write_all(text.as_bytes()).expect("disk full?");
                            held.fetch_add(1, Relaxed);
                            held_pos.fetch_add(list.len() as u64, Relaxed);
                        } else {
                            list.iter().for_each(|(p, s, r)| put(&encode(p, *s, *r)));
                            games.fetch_add(1, Relaxed);
                            kept.fetch_add(list.len() as u64, Relaxed);
                        }
                    }
                }
                for (w, b) in writers.iter().zip(&buf) {
                    w.lock().unwrap().write_all(b).expect("disk full?");
                }
            });
        }
    });
    holdout.lock().unwrap().flush().expect("disk full?");
    drop(writers);
    println!("pass 1: {} games, {} positions, {chunks} chunks; held out {} games, {} positions; {} bad lines; {:.0} s", games.load(Relaxed), kept.load(Relaxed), held.load(Relaxed), held_pos.load(Relaxed), bad.load(Relaxed), t0.elapsed().as_secs_f64());
    let mut out = File::create(out_path).expect("cannot create the output");
    let (mut rng, mut written) = (Rng::new(0xD15C), 0);
    for i in 0..chunks {
        let raw = std::fs::read(chunk_path(i)).expect("cannot read a chunk");
        let mut recs: Vec<[u8; RECORD]> = raw.chunks_exact(RECORD).map(|c| c.try_into().unwrap()).collect();
        drop(raw);
        for j in (1..recs.len()).rev() {
            recs.swap(j, rng.below(j + 1));
        }
        out.write_all(recs.as_flattened()).expect("disk full?");
        written += recs.len() as u64;
        std::fs::remove_file(chunk_path(i)).expect("cannot remove a chunk");
    }
    out.sync_all().expect("disk full?");
    assert_eq!(written, kept.load(Relaxed), "positions lost between the passes");
    println!("done: {written} positions in {out_path}, {:.0} s", t0.elapsed().as_secs_f64());
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: Options = Options { every: 0, drop_streaks: None, td: None };

    const REFERENCE: [(&str, i16, u8, &str); 4] = [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 30, 2, "ffff00000000ffff1342253100000000888888889bcaadb91e00020404000000"),
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1", -120, 1, "917d731812a4ff91530300042201019880c98088aa88b8bd7800010404000000"),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1", 75, 2, "00040883a2005000008db350880000000000000000000000b5ff002720000000"),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", -33, 0, "005000a28308040000835db0880000000000000000000000dfff002027000000"),
    ];

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// Reference bytes written by bullet-utils (`convert --from text`) for the same positions.
    #[test]
    fn records_equal_the_official_converter() {
        crate::bitboard::init();
        for (fen, white_score, white_result, want) in REFERENCE {
            let p = Position::from_fen(fen).unwrap();
            let (s, r) = if p.stm == WHITE { (white_score, white_result) } else { (-white_score, 2 - white_result) };
            assert_eq!(hex(&encode(&p, s, r)), want, "{fen}");
        }
    }

    #[test]
    fn same_positions_as_the_text_converter() {
        crate::bitboard::init();
        let mut out = Vec::new();
        let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        // a capture and a mate score are not kept
        game(&format!("0.5;{fen};e2e4:30 d7d5:-10 e4d5:20 d8d5:-31000"), &PLAIN, &mut out).unwrap();
        assert_eq!(out.iter().map(|k| (k.1, k.2)).collect::<Vec<_>>(), [(30, 1), (-10, 1)]);
        // a promotion must be told from the others by its letter
        game("1.0;8/P6k/8/8/8/8/8/K7 w - - 0 1;a7a8r:500 h7g7:-500 a8a7:600", &PLAIN, &mut out).unwrap();
        assert_eq!(out.len(), 2, "the promotion itself is not kept, the two quiet moves after it are");
        assert_eq!(out[0].0.mailbox[56], ROOK);
        assert!(game(&format!("1.0;{fen};e2e5:30"), &PLAIN, &mut out).is_err());
        // a drawn streak is dropped
        let moves = "e2e4:700 e7e5:-700 g1f3:700 b8c6:-700";
        game(&format!("0.5;{fen};{moves}"), &Options { drop_streaks: Some((600, 3)), ..PLAIN }, &mut out).unwrap();
        assert!(out.is_empty());
        game(&format!("0.5;{fen};{moves}"), &Options { drop_streaks: Some((600, 5)), ..PLAIN }, &mut out).unwrap();
        assert_eq!(out.len(), 4);
    }

    #[test]
    fn td_labels_run_from_the_own_score_to_the_result() {
        crate::bitboard::init();
        let line = "1.0;rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1;e2e4:30 e7e5:-50 g1f3:80 b8c6:-100";
        let labels = |lambda: f64| {
            let mut out = Vec::new();
            game(line, &Options { td: Some((lambda, 180.0)), ..PLAIN }, &mut out).unwrap();
            out.iter().map(|k| k.1).collect::<Vec<_>>()
        };
        assert_eq!(labels(0.0), [30, -50, 80, -100]); // only the own score
        let all = labels(1.0); // only the result: white won, whatever the scores
        assert!(all[0] > 1000 && all[1] < -1000 && all[0] == -all[1]);
        let mid = labels(0.9);
        assert!(mid[0] > 30 && mid[1] < -50 && mid[0].abs() < mid[3].abs(), "{mid:?}"); // closer to the end, closer to the result
    }
}
