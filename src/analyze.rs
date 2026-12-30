//! Offline analysis of bullet-text data (`FEN | white_score_cp | white_result`):
//! `fitk` finds the sigmoid scale that best predicts results, `nnloss` scores a net on held-out positions
//! (bullet has no validation at the pinned commit, so overfitting is measured here).
use crate::board::*;
use crate::nnue::{Acc, Net, SCALE};

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// (fen, white score, white result)
fn read_text(path: &str) -> Vec<(String, f64, f64)> {
    std::fs::read_to_string(path)
        .expect("cannot read data file")
        .lines()
        .filter_map(|l| {
            let mut p = l.split(" | ");
            Some((p.next()?.to_string(), p.next()?.parse().ok()?, p.next()?.parse().ok()?))
        })
        .collect()
}

/// `rictus fitk <data.txt>`
pub fn fitk(args: &[String]) {
    let data = read_text(&args[0]);
    let mut best = (f64::MAX, 0.0);
    for k in (100..=1000).step_by(10) {
        let err = data.iter().map(|(_, s, r)| (sigmoid(s / k as f64) - r).powi(2)).sum::<f64>() / data.len() as f64;
        if err < best.0 {
            best = (err, k as f64);
        }
    }
    println!("{} positions, best K = {} (mean squared error {:.5})", data.len(), best.1, best.0);
}

/// `rictus nnloss <net.bin> <data.txt> [wdl=0.75] [scale=160]`
pub fn nnloss(args: &[String]) {
    let net = Net::from_bytes(&std::fs::read(&args[0]).expect("cannot read net")).expect("invalid net");
    let data = read_text(&args[1]);
    let wdl: f64 = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(0.75);
    let scale: f64 = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(crate::nnue::SCALE as f64);
    assert!(scale == SCALE as f64, "scale {scale} differs from the engine's nnue::SCALE {SCALE}: set both to the training eval scale");
    let (mut blended, mut vs_result, mut vs_score) = (0.0, 0.0, 0.0);
    for (fen, s, r) in &data {
        let pos = Position::from_fen(fen).expect("bad FEN in data");
        let out = net.evaluate(&Acc::refresh(&net, &pos), pos.stm, pos.occupied().count_ones()) as f64;
        let white_out = if pos.stm == WHITE { out } else { -out };
        let (pred, target_score) = (sigmoid(white_out / scale), sigmoid(s / scale));
        blended += (pred - (wdl * r + (1.0 - wdl) * target_score)).powi(2);
        vs_result += (pred - r).powi(2);
        vs_score += (pred - target_score).powi(2);
    }
    let n = data.len() as f64;
    println!("{} positions: blended loss {:.5}, vs result {:.5}, vs search score {:.5}", data.len(), blended / n, vs_result / n, vs_score / n);
}
