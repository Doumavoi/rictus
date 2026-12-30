//! Lab build only: matches and SPSA between two settings inside one process, at a fixed number of nodes per move or with a clock that counts nodes.
use crate::board::*;
use crate::nnue::{self, Net};
use crate::par::{Params, DEFAULT};
use crate::search::{insufficient_material, search_thread, stop_rule_budget, Limits, Memory};
use crate::tt::Tt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

/// A setting: the search parameters, and the net when it is not the embedded one.
#[derive(Clone, Copy)]
struct Setting {
    p: Params,
    net: Option<&'static Net>,
}

/// What a player may spend: `20000` nodes per move, `8000+80@250` a clock of 8000 ms + 80 ms per move at 250 nodes per ms,
/// `40/9000@250` 9000 ms for every 40 moves.
#[derive(Clone, Copy)]
enum Tc {
    Nodes(u64),
    Clock { base: i64, inc: i64, moves: usize, rate: u64 },
}

impl Tc {
    fn parse(s: &str) -> Tc {
        let n = |v: &str| v.parse::<i64>().unwrap_or_else(|_| panic!("bad limit {s}"));
        let Some((clock, rate)) = s.split_once('@') else { return Tc::Nodes(n(s) as u64) };
        let (moves, clock) = clock.split_once('/').map_or((0, clock), |(m, c)| (n(m) as usize, c));
        let (base, inc) = clock.split_once("+").map_or_else(|| (n(clock), 0), |(b, i)| (n(b), n(i)));
        Tc::Clock { base, inc, moves, rate: n(rate) as u64 }
    }
    /// Table of each player, in MB: as full as at the CCRL, where a move takes about 19 million nodes and the table 256 MB. At least 1, less full than there in short games.
    fn table(self) -> usize {
        let nodes = match self {
            Tc::Nodes(n) => n,
            Tc::Clock { base, inc, moves, rate } => (base / if moves > 0 { moves as i64 } else { 40 } + inc) as u64 * rate,
        };
        (nodes / 75_000).max(1) as usize
    }
}

struct Player {
    tt: Tt,
    mem: Box<Memory>,
    p: Params,
}

impl Player {
    fn new(mb: usize) -> Player {
        Player { tt: Tt::new(mb), mem: Memory::new(), p: DEFAULT }
    }
    fn reset(&mut self, s: &Setting) {
        self.p = s.p;
        self.tt.clear();
        self.tt.p = s.p;
        self.mem.clear();
        self.mem.nn.own_net = s.net;
    }
    /// Best move and score; `clock` (ms left) is updated in a clock game, below zero is a loss. `n`: moves this player has already made.
    fn go(&mut self, pos: &Position, hist: &[u64], tc: Tc, clock: &mut i64, n: usize) -> (Move, i32) {
        static NEVER: AtomicBool = AtomicBool::new(false);
        self.tt.new_search();
        let mut l = Limits { quiet: true, ..Default::default() };
        match tc {
            Tc::Nodes(nodes) => l.nodes = Some(nodes),
            Tc::Clock { inc, moves, rate, .. } => {
                let to_go = (moves > 0).then(|| (moves - n % moves) as u64);
                // the same 30 ms of overhead as in a real game, so that the last 2048 nodes never lose on time
                let (soft, hard) = stop_rule_budget((*clock - 30).max(1) as u64, inc as u64, to_go, &self.p);
                (l.soft_ms, l.hard_ms, l.managed, l.rate) = (Some(soft), Some(hard), true, rate);
            }
        }
        let r = search_thread(pos, hist.to_vec(), l, &self.tt, &NEVER, 0, &self.p, &mut self.mem);
        if let Tc::Clock { base, inc, moves, rate } = tc {
            *clock -= r.nodes.div_ceil(rate) as i64;
            if *clock >= 0 {
                *clock += inc + if moves > 0 && (n + 1) % moves == 0 { base } else { 0 };
            }
        }
        (r.best, r.score)
    }
}

/// Games lost on time in the current run.
static FLAGS: AtomicU64 = AtomicU64::new(0);

/// Half points of `a` in one game (0, 1 or 2); same adjudication as the project's matches.
fn game(a: &mut Player, b: &mut Player, start: &Position, a_first: bool, tc: Tc) -> usize {
    let mut pos = *start;
    let mut hist = vec![pos.hash];
    let (mut low, mut flat) = ([0; 2], 0);
    let mut clocks = [if let Tc::Clock { base, .. } = tc { base } else { 0 }; 2];
    loop {
        let a_turn = a_first == (pos.stm == start.stm);
        let lost = if a_turn { 0 } else { 2 };
        if pos.legal_moves().len() == 0 {
            return if pos.in_check() { lost } else { 1 };
        }
        let repeats = hist.iter().filter(|&&h| h == pos.hash).count();
        if pos.halfmove >= 100 || insufficient_material(&pos) || repeats >= 3 || hist.len() > 500 {
            return 1;
        }
        let made = (hist.len() - 1) / 2; // moves already made by the side to move
        let (m, s) = if a_turn { a.go(&pos, &hist, tc, &mut clocks[0], made) } else { b.go(&pos, &hist, tc, &mut clocks[1], made) };
        if clocks[!a_turn as usize] < 0 {
            FLAGS.fetch_add(1, Relaxed);
            return lost;
        }
        low[pos.stm] = if s <= -600 { low[pos.stm] + 1 } else { 0 };
        if low[pos.stm] >= 3 {
            return lost;
        }
        flat = if s.abs() <= 10 { flat + 1 } else { 0 };
        if hist.len() >= 60 && flat >= 16 {
            return 1;
        }
        pos = pos.make(m);
        hist.push(pos.hash);
    }
}

/// Opening positions of the match scripts: `$RICTUS_TOOLS/books`, by default in the `chess-tools` folder next to the repository.
fn book() -> Vec<Position> {
    let file = format!("{}/books/UHO_4060_v4.epd", std::env::var("RICTUS_TOOLS").unwrap_or("../chess-tools".into()));
    std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{file}: {e} (set RICTUS_TOOLS)")).lines().filter_map(|l| Position::from_fen(l).ok()).collect()
}

/// Same scramble for every run with the same seed: pair `i` always gets the same opening.
fn pick(seed: u64, i: u64, n: usize) -> usize {
    let mut z = (seed << 40).wrapping_add(i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 31)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    ((z ^ (z >> 32)) % n as u64) as usize
}

/// `NAME=V,NAME=V,net=FILE`, or `-` for the defaults.
fn parse(s: &str) -> Setting {
    let mut x = Setting { p: DEFAULT, net: None };
    for kv in s.split(',').filter(|x| x.contains('=')) {
        let (k, v) = kv.split_once('=').unwrap();
        if k == "net" {
            x.net = Some(Box::leak(Box::new(nnue::read(v).unwrap_or_else(|e| panic!("{v}: {e}")))));
        } else {
            assert!(x.p.set(k, v.parse().expect("value")), "unknown setting {k}");
        }
    }
    x
}

/// Elo and its 95 % margin from the counts of pair results (0 to 4 half points).
fn elo(t: &[u64; 5]) -> (f64, f64) {
    let n = t.iter().sum::<u64>() as f64;
    let mean = t.iter().enumerate().map(|(i, &c)| i as f64 / 4.0 * c as f64).sum::<f64>() / n;
    let var = t.iter().enumerate().map(|(i, &c)| (i as f64 / 4.0 - mean).powi(2) * c as f64).sum::<f64>() / n;
    let m = mean.clamp(1e-6, 1.0 - 1e-6);
    (-400.0 * (1.0 / m - 1.0).log10(), 1.96 * (var / n).sqrt() * 400.0 / std::f64::consts::LN_10 / (m * (1.0 - m)))
}

fn workers(threads: usize, f: impl Fn() + Sync) {
    std::thread::scope(|s| {
        for _ in 0..threads {
            std::thread::Builder::new().stack_size(16 << 20).spawn_scoped(s, &f).expect("thread");
        }
    });
}

/// `rictus lab labels <records> <games> <threads> <deep nodes> <spec>`: how far the scores of the generator's quick searches are from those of a deep one, along
/// stored games, with the table kept from move to move as in the generator. One spec line per candidate, `<soft nodes> <settings>`; the deep search plays the
/// `base` line. Distances are in points of a game (0 to 1), on the positions a training would keep.
fn labels(records: &str, games: usize, threads: usize, deep: u64, spec: &str) {
    static NEVER: AtomicBool = AtomicBool::new(false);
    let text = std::fs::read_to_string(spec).expect("spec");
    let base = parse(text.lines().find_map(|l| l.strip_prefix("base ")).unwrap_or("-"));
    let lines: Vec<(u64, Setting, &str)> = text.lines().filter(|l| !l.is_empty() && !l.starts_with("base ")).map(|l| {
        let (n, s) = l.split_once(' ').expect("nodes and settings");
        (n.parse().expect("nodes"), parse(s), l)
    }).collect();
    use std::io::BufRead;
    let games: Vec<String> = std::io::BufReader::new(std::fs::File::open(records).expect("records")).lines().map_while(Result::ok).take(games).collect();
    let win = |s: i32| 1.0 / (1.0 + (-s as f64 / 140.0).exp());
    let (next, sums) = (AtomicU64::new(0), Mutex::new(vec![[0f64; 5]; lines.len()])); // searches, nodes, positions, distance, its square
    workers(threads, || {
        let mut quick: Vec<Player> = lines.iter().map(|_| Player::new(1)).collect();
        let mut judge = Player::new(32);
        while let Some(g) = games.get(next.fetch_add(1, Relaxed) as usize) {
            let f: Vec<&str> = g.split(';').collect();
            let mut pos = Position::from_fen(f[1]).expect("fen");
            let mut hist = vec![pos.hash];
            quick.iter_mut().zip(&lines).for_each(|(p, l)| p.reset(&l.1));
            judge.reset(&base);
            let mut mine = vec![[0f64; 5]; lines.len()];
            for (i, tok) in f[2].split(' ').enumerate() {
                let name = tok.split(':').next().unwrap();
                let legal = pos.legal_moves();
                let m = *legal.as_slice().iter().find(|m| m.to_uci() == name).expect("move");
                let kept = i % 8 == 3 && !pos.in_check() && m.flag() & F_CAPTURE == 0 && !m.is_promo();
                let truth = if kept { judge.go(&pos, &hist, Tc::Nodes(deep), &mut 0, 0).1 } else { 0 };
                let kept = kept && truth.abs() < 1500;
                for ((p, l), t) in quick.iter_mut().zip(&lines).zip(&mut mine) {
                    p.tt.new_search();
                    let limits = Limits { quiet: true, soft_nodes: Some(l.0), nodes: Some(8 * l.0), ..Default::default() };
                    let r = search_thread(&pos, hist.clone(), limits, &p.tt, &NEVER, 0, &p.p, &mut p.mem);
                    t[0] += 1.0;
                    t[1] += r.nodes as f64;
                    if kept {
                        let d = win(r.score) - win(truth);
                        (t[2], t[3], t[4]) = (t[2] + 1.0, t[3] + d.abs(), t[4] + d * d);
                    }
                }
                pos = pos.make(m);
                hist.push(pos.hash);
            }
            sums.lock().unwrap().iter_mut().zip(&mine).for_each(|(s, m)| s.iter_mut().zip(m).for_each(|(s, m)| *s += m));
        }
    });
    for (s, l) in sums.lock().unwrap().iter().zip(&lines) {
        println!("{:6.0} nodes  mean error {:.4}  rms {:.4}  ({:.0} positions)  {}", s[1] / s[0], s[3] / s[2], (s[4] / s[2]).sqrt(), s[2], l.2);
    }
}

/// `rictus lab match <A> <B> <pairs> <threads> <limit> [seed]` with A and B like `RFP_M=80,NMP_E=50` (`-`: defaults, `net=FILE`: another net); Elo of A against B.
/// `rictus lab factor <spec> <pairs> <threads> <limit> <out> [first pair]`: many changes measured at once, one per spec line, written like A and B (see `factor`).
/// `rictus lab cost <spec> [rounds]`: time per node of each line of the same kind of file, against the base.
/// `rictus lab spsa <spec> <pairs> <threads> <limit> <out> [rate]`, spec lines: NAME start min max step, and one `base NAME=V,...` for both sides
pub fn run(a: &[String]) {
    crate::bitboard::init();
    crate::nnue::set_enabled(true);
    let num = |i: usize, d: u64| a.get(i).and_then(|v| v.parse::<u64>().ok()).unwrap_or(d);
    let limit = |i: usize| Tc::parse(a.get(i).map_or("20000", |s| s));
    match a[0].as_str() {
        "match" => {
            let (pa, pb) = (parse(&a[1]), parse(&a[2]));
            let (pairs, threads, tc, seed) = (num(3, 500), num(4, 12) as usize, limit(5), num(6, 1));
            let (book, next, tally, t0) = (book(), AtomicU64::new(0), Mutex::new([0u64; 5]), Instant::now());
            workers(threads, || {
                let (mut x, mut y) = (Player::new(tc.table()), Player::new(tc.table()));
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= pairs {
                        break;
                    }
                    let start = &book[pick(seed, i, book.len())];
                    let mut pts = 0;
                    for first in [true, false] {
                        x.reset(&pa);
                        y.reset(&pb);
                        pts += game(&mut x, &mut y, start, first, tc);
                    }
                    tally.lock().unwrap()[pts] += 1;
                }
            });
            let t = *tally.lock().unwrap();
            let (e, m) = elo(&t);
            println!("{} vs {}: {e:+.1} +/- {m:.1} Elo, {} games, pairs {t:?}, limit {}, {} lost on time, {:.0} s", a[1], a[2], 2 * pairs, a.get(5).map_or("20000", |s| s), FLAGS.load(Relaxed), t0.elapsed().as_secs_f64());
        }
        "spsa" => spsa(&a[1], num(2, 1000), num(3, 12) as usize, limit(4), &a[5], a.get(6).and_then(|v| v.parse().ok()).unwrap_or(0.002)),
        "factor" => factor(&a[1], num(2, 1000), num(3, 12) as usize, limit(4), &a[5], num(6, 0)),
        "cost" => cost(&a[1], num(2, 20)),
        "labels" => labels(&a[1], num(2, 100) as usize, num(3, 12) as usize, num(4, 300_000), &a[5]),
        _ => panic!("lab match | spsa | factor | cost | labels"),
    }
}

/// The matches count nodes, not time: this tells what a change costs. Same positions for all, one after the other so that a busy machine slows all alike.
fn cost(spec: &str, rounds: u64) {
    let text = std::fs::read_to_string(spec).expect("spec");
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    let base = lines.iter().find_map(|l| l.strip_prefix("base ")).unwrap_or("-");
    let all: Vec<String> = std::iter::once(base.to_string()).chain(lines.iter().filter(|l| !l.starts_with("base ")).map(|c| format!("{base},{c}"))).collect();
    let (book, mut x, mut logs) = (book(), Player::new(16), vec![Vec::new(); all.len()]);
    for r in 0..rounds {
        let pos = book[pick(55, r, book.len())];
        let mut ns = vec![0.0; all.len()];
        for k in 0..all.len() {
            let k = if r % 2 == 0 { k } else { all.len() - 1 - k };
            x.reset(&parse(&all[k]));
            let t = Instant::now();
            let stop = AtomicBool::new(false);
            let limits = Limits { nodes: Some(150_000), quiet: true, ..Default::default() };
            let s = search_thread(&pos, vec![pos.hash], limits, &x.tt, &stop, 0, &x.p, &mut x.mem);
            ns[k] = t.elapsed().as_nanos() as f64 / s.nodes as f64;
        }
        logs.iter_mut().zip(&ns).for_each(|(l, v): (&mut Vec<f64>, _)| l.push((v / ns[0]).ln()));
    }
    for (c, l) in all.iter().zip(&mut logs).skip(1) {
        l.sort_by(f64::total_cmp);
        let mid = &l[l.len() / 4..l.len() - l.len() / 4]; // the middle half: a busy machine gives wild values
        println!("{:+6.1} % time per node  {c}", ((mid.iter().sum::<f64>() / mid.len() as f64).exp() - 1.0) * 100.0);
    }
}

/// A factorial experiment: in every pair of games each change goes to one side or the other at random, so each pair tells something about all of them.
/// The margin of every change is that of a match with all the games, where separate matches would have to share them. The effects are averages over
/// the other changes being there or not. Writes `<out>` every 500 pairs and `<out>.csv` (which changes the first player had, its half points).
/// A line `base NAME=V,...` applies to both sides. The games depend on the number of the pair only: `from` continues an experiment, in another `<out>`.
fn factor(spec: &str, pairs: u64, threads: usize, tc: Tc, out: &str, from: u64) {
    let text = std::fs::read_to_string(spec).expect("spec");
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
    let base = lines.iter().find_map(|l| l.strip_prefix("base ")).unwrap_or("-");
    let changes: Vec<&str> = lines.iter().copied().filter(|l| !l.starts_with("base ")).collect();
    assert!(changes.len() <= 96);
    parse(&changes.join(",")); // a wrong name stops here
    let (book, next, t0) = (book(), AtomicU64::new(from), Instant::now());
    let state = Mutex::new((0u64, vec![[0u64; 5]; changes.len()], String::new()));
    let report = |s: &(u64, Vec<[u64; 5]>, String)| {
        let mut rows: Vec<_> = changes.iter().zip(&s.1).map(|(c, t)| (elo(t), c)).collect();
        rows.sort_by(|a, b| b.0 .0.total_cmp(&a.0 .0));
        let rows: String = rows.iter().map(|((e, m), c)| format!("{e:+6.1} +/- {m:.1}  {c}\n")).collect();
        std::fs::write(out, format!("{} pairs, {} lost on time, {:.0} s, base {base}\n{rows}", s.0, FLAGS.load(Relaxed), t0.elapsed().as_secs_f64())).expect("out");
        std::fs::write(format!("{out}.csv"), &s.2).expect("out");
    };
    workers(threads, || {
        let (mut x, mut y) = (Player::new(tc.table()), Player::new(tc.table()));
        loop {
            let i = next.fetch_add(1, Relaxed);
            if i >= from + pairs {
                break;
            }
            let word = |seed| pick(seed, i, 1 << 32) as u128;
            let bits = word(103) << 64 | word(101) << 32 | word(102); // the third word came later: the first 64 places keep the bits they had
            let side = |mine: u128| parse(&changes.iter().enumerate().filter(|(k, _)| bits >> k & 1 == mine).fold(base.to_string(), |s, (_, c)| s + "," + c));
            let (pa, pb) = (side(1), side(0));
            let start = &book[pick(9, i, book.len())];
            let mut pts = 0;
            for first in [true, false] {
                x.reset(&pa);
                y.reset(&pb);
                pts += game(&mut x, &mut y, start, first, tc);
            }
            let mut s = state.lock().unwrap();
            s.0 += 1;
            for (k, t) in s.1.iter_mut().enumerate() {
                t[if bits >> k & 1 == 1 { pts } else { 4 - pts }] += 1;
            }
            s.2 += &format!("{bits:x},{pts}\n");
            if s.0 % 500 == 0 || s.0 == pairs {
                report(&s);
            }
        }
    });
}

struct Knob {
    name: String,
    v: f64,
    min: f64,
    max: f64,
    step: f64,
}

/// Spall's simultaneous perturbation: every knob moves by +-c at once, one pair of games tells which side was better,
/// and every knob takes a small step to that side. Steps and perturbations shrink with the usual powers 0.602 and 0.101.
/// If `<out>` is there already, the tuning goes on from it: a restart of the computer loses 500 pairs at most.
fn spsa(spec: &str, pairs: u64, threads: usize, tc: Tc, out: &str, rate: f64) {
    let text = std::fs::read_to_string(spec).expect("spec");
    let base = parse(text.lines().find_map(|l| l.strip_prefix("base ")).unwrap_or("-"));
    let mut knobs: Vec<Knob> = text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#') && !l.starts_with("base ")).map(|l| {
        let f: Vec<&str> = l.split_whitespace().collect();
        let n = |i: usize| f[i].parse::<f64>().expect("number");
        DEFAULT.get(f[0]);
        Knob { name: f[0].into(), v: n(1), min: n(2), max: n(3), step: n(4) }
    }).collect();
    let mut done = 0;
    if let Ok(t) = std::fs::read_to_string(out) {
        let (head, values) = t.split_once('\n').expect("a report");
        done = head.split(' ').next().and_then(|n| n.parse().ok()).expect("a report");
        for (q, v) in knobs.iter_mut().zip(values.trim().split(',')) {
            q.v = v.strip_prefix(&format!("{}=", q.name)).and_then(|v| v.parse().ok()).expect("the report of the same numbers");
        }
        println!("goes on after {done} pairs");
    }
    let (book, next, t0) = (book(), AtomicU64::new(done), Instant::now());
    let state = Mutex::new((knobs, done, [0u64; 5]));
    let big = 0.1 * pairs as f64;
    workers(threads, || {
        let (mut x, mut y) = (Player::new(tc.table()), Player::new(tc.table()));
        loop {
            let i = next.fetch_add(1, Relaxed);
            if i >= pairs {
                break;
            }
            let k = (i + 1) as f64;
            let shrink = (pairs as f64 / k).powf(0.101);
            let gain = rate * ((big + pairs as f64) / (big + k)).powf(0.602);
            let mut z = pick(77, i, usize::MAX) as u64 | 1;
            let mut rnd = || {
                z ^= z << 13;
                z ^= z >> 7;
                z ^= z << 17;
                z
            };
            let (mut pa, mut pb) = (base.p, base.p);
            let mut signs = Vec::new();
            for q in state.lock().unwrap().0.iter() {
                let sign = if rnd() >> 40 & 1 == 0 { 1.0 } else { -1.0 };
                let c = q.step * shrink * sign;
                // a whole number is needed: round up or down at random so that the mean is right
                let mut round = |v: f64| (v.clamp(q.min, q.max) + (rnd() >> 12) as f64 / (1u64 << 52) as f64).floor() as i32;
                pa.set(&q.name, round(q.v + c));
                pb.set(&q.name, round(q.v - c));
                signs.push(sign);
            }
            let start = &book[pick(5, i, book.len())];
            let mut pts = 0;
            for first in [true, false] {
                x.reset(&Setting { p: pa, net: base.net });
                y.reset(&Setting { p: pb, net: base.net });
                pts += game(&mut x, &mut y, start, first, tc);
            }
            let mut s = state.lock().unwrap();
            let r = pts as f64 - 2.0; // wins minus losses of the plus side over the pair
            for (q, sign) in s.0.iter_mut().zip(&signs) {
                q.v = (q.v + gain * q.step / shrink * r * sign).clamp(q.min, q.max);
            }
            s.1 += 1;
            s.2[pts] += 1;
            if s.1 % 500 == 0 || s.1 == pairs {
                let line: Vec<String> = s.0.iter().map(|q| format!("{}={:.2}", q.name, q.v)).collect();
                let text = format!("{} pairs {:.0} s {:?}\n{}\n", s.1, t0.elapsed().as_secs_f64(), s.2, line.join(","));
                std::fs::write(out, &text).expect("out");
                use std::io::Write;
                writeln!(std::fs::OpenOptions::new().create(true).append(true).open(format!("{out}.log")).expect("log"), "{}", text.replace('\n', " ")).expect("log");
            }
        }
    });
}
