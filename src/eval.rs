//! Hand-written tapered evaluation: material + simple piece-square shapes + bishop pair.
//! The numbers are first guesses of our own; Texel tuning (phase 4) replaces them.
use crate::board::*;

const VALUE: [i32; 6] = [100, 320, 330, 500, 900, 0];
const PHASE_W: [i32; 6] = [0, 1, 1, 2, 4, 0];
const TEMPO: i32 = 10;

const fn min(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}

/// (middlegame, endgame) piece-square tables from White's point of view, index = square.
const fn tables() -> ([[i32; 64]; 6], [[i32; 64]; 6]) {
    const ADV: [i32; 8] = [0, 0, 5, 10, 20, 35, 60, 0];
    let mut mg = [[0i32; 64]; 6];
    let mut eg = [[0i32; 64]; 6];
    let mut sq = 0;
    while sq < 64 {
        let (f, r) = ((sq % 8) as i32, (sq / 8) as i32);
        let fc = min(f, 7 - f);
        let c = fc + min(r, 7 - r); // 0 (corner) .. 6 (centre)
        mg[0][sq] = ADV[r as usize] + fc * 2;
        eg[0][sq] = ADV[r as usize] * 3 / 2;
        mg[1][sq] = (c - 3) * 10;
        eg[1][sq] = (c - 3) * 8;
        mg[2][sq] = (c - 3) * 5;
        eg[2][sq] = (c - 3) * 5;
        mg[3][sq] = if r == 6 { 15 } else { 0 } + fc;
        eg[3][sq] = if r == 6 { 10 } else { 0 };
        mg[4][sq] = (c - 3) * 2;
        eg[4][sq] = (c - 3) * 4;
        mg[5][sq] = -r * 15;
        eg[5][sq] = (c - 3) * 12;
        sq += 1;
    }
    (mg, eg)
}
const TABLES: ([[i32; 64]; 6], [[i32; 64]; 6]) = tables();

/// Score in centipawns from the side to move's point of view.
pub fn evaluate(p: &Position) -> i32 {
    let (mut mg, mut eg, mut phase) = (0, 0, 0);
    for color in [WHITE, BLACK] {
        let sign = if color == WHITE { 1 } else { -1 };
        for pt in 0..6 {
            let mut bb = p.pieces[pt] & p.colors[color];
            while bb != 0 {
                let sq = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                let i = if color == WHITE { sq } else { sq ^ 56 };
                mg += sign * (VALUE[pt] + TABLES.0[pt][i]);
                eg += sign * (VALUE[pt] + TABLES.1[pt][i]);
                phase += PHASE_W[pt];
            }
        }
        if (p.pieces[BISHOP as usize] & p.colors[color]).count_ones() >= 2 {
            mg += sign * 25;
            eg += sign * 40;
        }
    }
    let phase = phase.min(24);
    let s = (mg * phase + eg * (24 - phase)) / 24;
    (if p.stm == WHITE { s } else { -s }) + TEMPO
}
