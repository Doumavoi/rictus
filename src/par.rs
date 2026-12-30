//! Every search setting in one place. In a normal build they are constants, with `--features lab` they live in a
//! struct that each player carries, so that `rictus lab` can play two settings against each other and tune them (see `lab.rs`).
macro_rules! params {
    ($($n:ident = $d:expr;)*) => {
        #[cfg(not(feature = "lab"))]
        #[derive(Clone, Copy)]
        pub struct Params;
        #[cfg(not(feature = "lab"))]
        #[allow(non_snake_case)]
        impl Params { $(#[inline(always)] pub const fn $n(&self) -> i32 { $d })* }
        #[cfg(not(feature = "lab"))]
        pub const DEFAULT: Params = Params;

        #[cfg(feature = "lab")]
        #[derive(Clone, Copy)]
        #[allow(non_snake_case)]
        pub struct Params { $($n: i32,)* }
        #[cfg(feature = "lab")]
        pub const DEFAULT: Params = Params { $($n: $d,)* };
        #[cfg(feature = "lab")]
        pub const NAMES: &[&str] = &[$(stringify!($n)),*];
        #[cfg(feature = "lab")]
        #[allow(non_snake_case)]
        impl Params {
            $(#[inline(always)] pub fn $n(&self) -> i32 { self.$n })*
            pub fn set(&mut self, name: &str, v: i32) -> bool {
                $(if name.eq_ignore_ascii_case(stringify!($n)) { self.$n = v; return true; })*
                false
            }
            pub fn get(&self, name: &str) -> i32 {
                $(if name.eq_ignore_ascii_case(stringify!($n)) { return self.$n; })*
                panic!("unknown setting {name}")
            }
        }
    };
}
params! {
    // Reverse futility: margin per ply, part given back when improving, deepest depth, and H more when a lesser piece attacks one of ours.
    RFP_M = 98; RFP_I = 84; RFP_D = 6; RFP_H = 70;
    // Futility: base, margin per ply, deepest depth. Late move pruning after (B + M d^2) / 100 moves, twice that when improving.
    FUT_B = 56; FUT_M = 51; FUT_D = 5;
    LMP_B = 262; LMP_M = 28; LMP_D = 6;
    // Exchange pruning: quiet moves that lose SEQ_M d^2, captures that lose SEC_M d, and checks, spared by the other rules, that lose SECK d. Quiet moves
    // whose ordering score is below -HPR d are pruned too.
    SEQ_M = 7; SEC_M = 86; SECK = 132; SEE_D = 6;
    HPR = 4905;
    // Null move: evaluation needed above beta, lowest depth, reduction in hundredths of a ply: B + S d + min((eval - beta) E / 100, EM). NTH: ordering
    // points of a quiet move that leaves the square where the null move was punished.
    NMP_M = 37; NMP_D = 3; NMP_B = 321; NMP_S = 27; NMP_E = 41; NMP_EM = 300;
    NTH = 7122;
    // Late move reductions in hundredths of a ply: B + 10000 ln(d) ln(m) / DV, less H at full history, PV on the main line, CK for a check and ML where the
    // main line once went, plus CUT where a fail high is expected and IMP when not improving. BC: percent of it for a losing capture.
    LMR_B = 92; LMR_DV = 219; LMR_H = 188; LMR_PV = 109; LMR_CK = 100; LMR_ML = 85; LMR_CUT = 104; LMR_IMP = 89; LMR_BC = 52;
    // Internal iterative reduction from that depth on.
    IIR_D = 4;
    // History bonus (L d - O) / 100, at most MAX; the moves tried before lose P percent of it. In percent of it: TTH for a table move that cuts without a
    // search, PCB for the parent's move when nothing beats alpha. EVH: percent of 8 points per cp that a move changed the evaluation by.
    HB_L = 51670; HB_O = 6125; HB_MAX = 3302; HM_P = 128; TTH = 52; PCB = 161; EVH = 85;
    // Weight of the histories that depend on the last move (1) and on the move before it (2), in percent of the butterfly history. Percent of each kept from
    // one search of a game to the next. THR: percent of an ordering bonus for leaving a square that a lesser piece attacks, and malus for going there.
    CONT1 = 90; CONT2 = 85; HKEEP = 50; CKEEP = 100;
    THR = 126;
    // Correction of the evaluation by its usual error, in percent of it: P with the same pawns, N with the same other pieces of each side, C after the same
    // last two moves. The tables learn together: a result closes DR_W / 100 x (depth + 1) / 256 of the gap that their sum leaves, up to 1 + COR_A times that
    // in a slot that has learned little. COR_K percent is kept from one search to the next.
    COR_P = 58; COR_N = 85; COR_C = 98; DR_W = 810; COR_A = 2; COR_K = 100;
    // Percent taken off the evaluation once every piece is gone, less with some left.
    MAT = 25;
    // Quiescence: when it starts that many cp below alpha, only captures that win material.
    QSW = 154;
    // A table score that beats beta by SPC cp is enough to fail high, from a search up to SPC_D plies shallower.
    SPC = 318; SPC_D = 4;
    // Singular extensions: lowest depth, table depth allowed below it, window in hundredths of cp per ply, depth of the search without the move in percent.
    // Two plies, not one, when the others fall short by DBL cp more; NEG plies off a table move that merely fails high.
    SE_D = 5; SE_TD = 3; SE_M = 161; SE_R = 45; SE_DBL = 11; SE_NEG = 1;
    // Aspiration window: first half width in cp, growth in percent, plies taken off after fail highs at most.
    ASP = 14; ASP_G = 37; ASP_R = 2;
    // Table: depth an entry may lose when the same position is stored again, plies lost per search of age.
    TT_R = 4; TT_A = 7;
    // 1: several threads elect the move to play. Not for the lab, which has one.
    VOTE = 0;
    // Clock: soft limit = clock / min(MTG % of the moves to go, DIV) + INC % of the increment (SD: divisor without increment), hard limit = HARD % of it.
    // No new iteration once the time spent, plus PRED % of the last iteration, passes the soft limit x node factor x stability factor x score factor:
    // NB - NS x (share of the nodes on the best move), SB - SS x (iterations it has been best, 10 at most), 100 + DP per 10 cp lost since the last
    // iteration, all in percent.
    TM_DIV = 20; TM_SD = 30; TM_MTG = 65; TM_INC = 50; TM_HARD = 300; TM_PRED = 150;
    TM_NB = 190; TM_NS = 110; TM_SB = 140; TM_SS = 6; TM_DP = 10;
}
/// Settings of the UCI engine in a lab build (`setoption name RFP_M value 80`).
#[cfg(feature = "lab")]
pub static UCI: std::sync::Mutex<Params> = std::sync::Mutex::new(DEFAULT);

/// The settings the engine plays with.
#[inline(always)]
pub fn current() -> Params {
    #[cfg(feature = "lab")]
    return *UCI.lock().unwrap();
    #[cfg(not(feature = "lab"))]
    DEFAULT
}
