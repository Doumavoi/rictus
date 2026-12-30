mod analyze;
mod bitboard;
mod board;
mod datagen;
#[cfg(feature = "lab")]
mod lab;
mod par;
mod eval;
mod layers;
mod movegen;
mod nnue;
mod pack;
mod search;
mod tb;
mod tt;
mod zobrist;

use bitboard::init;
use board::*;
use movegen::perft;
use search::{search, Limits, Memory};
use std::io::BufRead;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;
use tt::Tt;

const DEFAULT_HASH_MB: usize = 16;

const BENCH_FENS: [&str; 8] = [
    START_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "2r2rk1/1bqnbppp/p2ppn2/1p6/3NP3/1BN1BP2/PPPQ2PP/2KR3R w - - 0 12",
];

fn find_move(p: &Position, s: &str) -> Option<Move> {
    p.legal_moves().as_slice().iter().copied().find(|m| m.to_uci() == s)
}

fn run_perft(p: &Position, depth: u32) {
    let start = Instant::now();
    let mut total = 0;
    for &m in p.legal_moves().as_slice() {
        let n = if depth <= 1 { 1 } else { perft(&p.make(m), depth - 1) };
        println!("{}: {n}", m.to_uci());
        total += n;
    }
    let ms = start.elapsed().as_millis().max(1) as u64;
    println!("\nNodes: {total}\nTime: {ms} ms\nNPS: {}", total * 1000 / ms);
}

/// Parses `startpos|fen <fen> [moves ...]`; returns the position and the hashes of the whole game so far.
fn set_position(tokens: &[&str]) -> Result<(Position, Vec<u64>), String> {
    let moves_at = tokens.iter().position(|&t| t == "moves");
    let spec = &tokens[..moves_at.unwrap_or(tokens.len())];
    let mut p = match spec.first() {
        Some(&"startpos") => Position::startpos(),
        Some(&"fen") => Position::from_fen(&spec[1..].join(" "))?,
        _ => return Err("expected startpos or fen".into()),
    };
    let mut hist = vec![p.hash];
    if let Some(i) = moves_at {
        for s in &tokens[i + 1..] {
            let m = find_move(&p, s).ok_or_else(|| format!("illegal move {s}"))?;
            p = p.make(m);
            hist.push(p.hash);
        }
    }
    Ok((p, hist))
}

struct Engine {
    pos: Position,
    hist: Vec<u64>,
    tt: Arc<Mutex<Tt>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    /// Tables of the search threads, one per thread; the first belongs to the main thread.
    mems: Arc<Mutex<Vec<Box<Memory>>>>,
}

impl Engine {
    fn stop_search(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }

    fn go(&mut self, t: &[&str]) {
        self.stop_search();
        self.stop.store(false, Ordering::Relaxed);
        let limits = Limits::from_go(t, self.pos.stm);
        let (pos, hist) = (self.pos, self.hist.clone());
        let (tt, stop, mems) = (self.tt.clone(), self.stop.clone(), self.mems.clone());
        // 16 MB like the helper threads: the default 2 MB leaves little room for deep recursion with large per-ply arrays.
        self.worker = Some(std::thread::Builder::new().stack_size(16 << 20).spawn(move || {
            let mut tt = tt.lock().unwrap();
            search(&pos, hist, limits, &mut tt, &stop, &mut mems.lock().unwrap());
        }).expect("cannot spawn search thread"));
    }
}

fn main() {
    init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    // `chess-engine perft <depth> [fen]` for quick checks from a shell.
    if args.first().map(String::as_str) == Some("perft") {
        let depth = args.get(1).and_then(|d| d.parse().ok()).unwrap_or(5);
        let pos = if args.len() > 2 { Position::from_fen(&args[2..].join(" ")).expect("bad FEN") } else { Position::startpos() };
        run_perft(&pos, depth);
        return;
    }
    match args.first().map(String::as_str) {
        Some("datagen") => return datagen::run(&args[1..]),
        #[cfg(feature = "lab")]
        Some("lab") => return lab::run(&args[1..]),
        Some("nneval") => {
            // `rictus nneval <fen>...`: raw network output from scratch, for cross-checks with the trainer
            // `nneval --net <file> <fen>...` uses that net file instead of the embedded one
            let (file, fens) = if args.get(1).map(String::as_str) == Some("--net") { (args.get(2), &args[3..]) } else { (None, &args[1..]) };
            let loaded = file.map(|f| nnue::Net::from_bytes(&std::fs::read(f).expect("cannot read net")).expect("invalid net"));
            for fen in fens {
                let pos = Position::from_fen(fen).expect("bad FEN");
                let v = match &loaded {
                    Some(n) => n.evaluate(&nnue::Acc::refresh(n, &pos), pos.stm, pos.occupied().count_ones()),
                    None => nnue::evaluate_position(&pos),
                };
                println!("{fen} => {v}");
            }
            return;
        }
        Some("fitk") => return analyze::fitk(&args[1..]),
        Some("nnloss") => return analyze::nnloss(&args[1..]),
        Some("convert") => return datagen::convert(&args[1..]),
        Some("pack") => return pack::run(&args[1..]),
        _ => {}
    }
    // `rictus bench [depth] [hce]`: fixed-depth search of a few positions. The node count is deterministic,
    // so a speed-only change must leave it identical; NPS shows the speed difference.
    if args.first().map(String::as_str) == Some("bench") {
        let depth = args.get(1).and_then(|d| d.parse().ok()).unwrap_or(10);
        nnue::set_enabled(args.get(2).is_none_or(|a| a != "hce")); // NNUE like the UCI default; `bench 13 hce` measures the old evaluation
        let (mut total, mut mems, t0) = (0u64, [Memory::new()], Instant::now());
        for fen in BENCH_FENS {
            let p = Position::from_fen(fen).unwrap();
            let mut tt = Tt::new(DEFAULT_HASH_MB);
            let limits = Limits { depth: Some(depth), quiet: true, ..Default::default() };
            total += search(&p, vec![p.hash], limits, &mut tt, &AtomicBool::new(false), &mut mems).nodes;
        }
        let ms = t0.elapsed().as_millis().max(1) as u64;
        println!("Nodes: {total}\nTime: {ms} ms\nNPS: {}", total * 1000 / ms);
        return;
    }
    let start = Position::startpos();
    let mut e = Engine {
        pos: start,
        hist: vec![start.hash],
        tt: Arc::new(Mutex::new(Tt::new(DEFAULT_HASH_MB))),
        stop: Arc::new(AtomicBool::new(false)),
        worker: None,
        mems: Arc::new(Mutex::new(vec![Memory::new()])),
    };
    for line in std::io::stdin().lock().split(b'\n') {
        let Ok(line) = line else { break };
        let line = String::from_utf8_lossy(&line); // a path may come in the encoding of an old Windows program
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            Some("uci") => {
                println!("id name Rictus {}\nid author Doumavoi", env!("CARGO_PKG_VERSION"));
                println!("option name Hash type spin default {DEFAULT_HASH_MB} min 1 max 262144\noption name Threads type spin default 1 min 1 max 512\noption name Move Overhead type spin default 30 min 0 max 5000\noption name UseNNUE type check default true\noption name EvalFile type string default <empty>");
                #[cfg(feature = "syzygy")]
                println!("option name SyzygyPath type string default <empty>");
                #[cfg(feature = "lab")]
                for n in par::NAMES {
                    println!("option name {n} type spin default {} min -100000 max 100000", par::DEFAULT.get(n));
                }
                println!("uciok");
            }
            Some("isready") => println!("readyok"),
            Some("setoption") => {
                // setoption name <words> [value <words>]: names and values may contain spaces
                let name_at = t.iter().position(|w| *w == "name");
                let value_at = t.iter().position(|w| *w == "value");
                if let Some(n) = name_at {
                    let end = value_at.filter(|&v| v > n).unwrap_or(t.len());
                    let name = t[n + 1..end].join(" ").to_lowercase();
                    let value = value_at.map(|v| t[v + 1..].join(" ")).unwrap_or_default();
                    match name.as_str() {
                        "hash" => {
                            if let Ok(mb) = value.parse::<usize>() {
                                e.stop_search();
                                e.tt.lock().unwrap().resize(mb.clamp(1, 262144));
                            }
                        }
                        "threads" => {
                            if let Ok(n) = value.parse::<usize>() {
                                e.stop_search();
                                e.mems.lock().unwrap().resize_with(n.clamp(1, 512), Memory::new);
                            }
                        }
                        "move overhead" => {
                            if let Ok(ms) = value.parse::<u64>() {
                                search::set_move_overhead(ms);
                            }
                        }
                        #[cfg(feature = "syzygy")]
                        "syzygypath" => {
                            e.stop_search();
                            // the value is a path: keep its case and spaces
                            match tb::set_path(&value) {
                                Ok(n) => println!("info string tablebases up to {n} pieces"),
                                Err(err) => println!("info string tablebases not loaded: {err}"),
                            }
                        }
                        "evalfile" => {
                            e.stop_search();
                            // the value is a path: keep its case and spaces
                            match nnue::load(&value) {
                                Ok(()) => {
                                    e.tt.lock().unwrap().clear(); // it holds the other net's evaluations
                                    e.mems.lock().unwrap().iter_mut().for_each(|m| m.clear()); // and these its errors
                                    println!("info string net loaded from {value}");
                                }
                                Err(err) => println!("info string net not loaded: {err}"),
                            }
                        }
                        "usennue" => {
                            e.stop_search();
                            nnue::set_enabled(value.eq_ignore_ascii_case("true"));
                            e.tt.lock().unwrap().clear(); // it holds the other evaluation's values
                            e.mems.lock().unwrap().iter_mut().for_each(|m| m.clear()); // and these its errors
                        }
                        #[cfg(feature = "lab")]
                        _ => {
                            if let Ok(v) = value.parse() {
                                e.stop_search();
                                par::UCI.lock().unwrap().set(&name, v);
                            }
                        }
                        #[cfg(not(feature = "lab"))]
                        _ => {}
                    }
                }
            }
            Some("ucinewgame") => {
                e.stop_search();
                e.mems.lock().unwrap().iter_mut().for_each(|m| m.clear());
                e.tt.lock().unwrap().clear();
                e.pos = start;
                e.hist = vec![start.hash];
            }
            Some("position") => {
                e.stop_search();
                match set_position(&t[1..]) {
                    Ok((p, h)) => {
                        e.pos = p;
                        e.hist = h;
                    }
                    Err(err) => eprintln!("info string {err}"),
                }
            }
            Some("go") => {
                if t.get(1) == Some(&"perft") {
                    run_perft(&e.pos, t.get(2).and_then(|d| d.parse().ok()).unwrap_or(1));
                } else {
                    e.go(&t[1..]);
                }
            }
            Some("stop") => e.stop_search(),
            Some("quit") => {
                e.stop_search();
                break;
            }
            _ => {}
        }
    }
    // stdin closed (piped input): let a running search finish and print its bestmove
    if let Some(h) = e.worker.take() {
        let _ = h.join();
    }
}
