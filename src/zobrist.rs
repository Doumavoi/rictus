//! Zobrist keys, derived at compile time from a fixed seed (no runtime init, no RNG state).

const fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const SEED: u64 = 0x5EED_C0FF_EE15_600D;

const fn piece_keys() -> [[u64; 64]; 12] {
    let mut t = [[0u64; 64]; 12];
    let mut i = 0;
    while i < 12 {
        let mut sq = 0;
        while sq < 64 {
            t[i][sq] = mix(SEED ^ ((i * 64 + sq) as u64 + 1));
            sq += 1;
        }
        i += 1;
    }
    t
}

const fn small_keys<const N: usize>(base: u64) -> [u64; N] {
    let mut t = [0u64; N];
    let mut i = 0;
    while i < N {
        t[i] = mix(SEED ^ (base + i as u64));
        i += 1;
    }
    t
}

/// PIECE[color * 6 + piece_type][square]
pub const PIECE: [[u64; 64]; 12] = piece_keys();
pub const CASTLING: [u64; 16] = small_keys(1000);
pub const EP_FILE: [u64; 8] = small_keys(2000);
pub const SIDE: u64 = mix(SEED ^ 3000);
