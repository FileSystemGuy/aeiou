//! `permute` (contract 0.42, rule V49; brief item 88, `IO500_REGISTER.md` G11): the `at`-th value
//! of a named generator's sequence of permutations of `0..n`, a pure function of `(n, seed, at)`.
//!
//! One generator so far, `ior_lfsr`: IOR's `u_lfsr_range` (`src/utilities-rand.c` at e4e4578),
//! what `ior -z -z -z` (`randomOffset` 3, IO500's `ior-rnd4K-easy-read`) reads its blocks in.
//! For each set bit b of n a maximal LFSR of b bits covers its `2^b` blocks, placed after the
//! larger ones' in bit order; every step chooses an LFSR by splitmix64 weighted by the blocks it
//! has left and returns its next state, the zero state (no LFSR's) last; once every block has
//! been returned, a new range is made from the generator's state. Its definition is IOR's code,
//! ported line for line, and `tests/permute/` holds it to the goldens that code printed.
//!
//! Not a draw: aeiou's seeds are not in it. The generator is sequential, so each thread keeps
//! the state after the last `at` it gave for an `(n, seed)`: the next `at` is one step, an
//! earlier one a replay from the start.

use std::cell::RefCell;
use std::collections::HashMap;

/// IOR's `lfsr_configs`: for each LFSR length, its taps (zero-based), two or four; lengths 0 to 2
/// are IOR's dummies (0 and 1 are never stepped).
const TAPS: [(u8, [u8; 4]); 64] = [
    (1, [0, 0, 0, 0]), (1, [0, 0, 0, 0]), (2, [1, 0, 0, 0]), (2, [2, 1, 0, 0]),
    (2, [3, 2, 0, 0]), (2, [4, 2, 0, 0]), (4, [5, 3, 2, 0]), (2, [6, 2, 0, 0]),
    (4, [7, 3, 2, 1]), (2, [8, 4, 0, 0]), (2, [9, 2, 0, 0]), (2, [10, 1, 0, 0]),
    (4, [11, 5, 3, 0]), (4, [12, 11, 9, 8]), (4, [13, 12, 10, 8]), (2, [14, 0, 0, 0]),
    (4, [15, 11, 2, 0]), (2, [16, 2, 0, 0]), (2, [17, 6, 0, 0]), (4, [18, 17, 16, 12]),
    (2, [19, 2, 0, 0]), (2, [20, 1, 0, 0]), (2, [21, 0, 0, 0]), (2, [22, 4, 0, 0]),
    (4, [23, 6, 1, 0]), (2, [24, 2, 0, 0]), (4, [25, 24, 23, 19]), (4, [26, 25, 24, 21]),
    (2, [27, 2, 0, 0]), (2, [28, 1, 0, 0]), (4, [29, 28, 25, 23]), (2, [30, 2, 0, 0]),
    (4, [31, 30, 29, 9]), (2, [32, 12, 0, 0]), (4, [33, 32, 31, 6]), (2, [34, 1, 0, 0]),
    (2, [35, 10, 0, 0]), (4, [36, 35, 34, 27]), (4, [37, 36, 34, 24]), (2, [38, 3, 0, 0]),
    (4, [39, 38, 37, 4]), (2, [40, 2, 0, 0]), (4, [41, 40, 39, 12]), (4, [42, 41, 40, 30]),
    (4, [43, 42, 40, 5]), (4, [44, 43, 41, 40]), (4, [45, 44, 42, 36]), (2, [46, 4, 0, 0]),
    (4, [47, 46, 44, 19]), (2, [48, 8, 0, 0]), (4, [49, 48, 47, 33]), (4, [50, 49, 48, 22]),
    (2, [51, 2, 0, 0]), (4, [52, 51, 50, 46]), (4, [53, 52, 51, 36]), (2, [54, 23, 0, 0]),
    (4, [55, 54, 53, 13]), (2, [56, 6, 0, 0]), (2, [57, 18, 0, 0]), (4, [58, 57, 56, 34]),
    (2, [59, 0, 0, 0]), (4, [60, 59, 58, 55]), (4, [61, 60, 58, 33]), (2, [62, 0, 0, 0]),
];

/// IOR's `splitmix64`.
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// One LFSR of the range (`LFSR_ELEM`): its length, state, mask, first block, blocks left.
#[derive(Clone, Debug)]
struct Elem {
    bits: u8,
    state: u64,
    mask: u64,
    base: u64,
    remaining: u64,
}

impl Elem {
    /// `u_lfsr_step`.
    fn step(&mut self) {
        let s = self.state;
        let (n, t) = TAPS[self.bits as usize];
        let fb = t[..n as usize].iter().fold(0u64, |f, &k| f ^ (s >> k)) & 1;
        self.state = ((s << 1) & self.mask) | fb;
    }
}

/// IOR's `LFSRRange`.
#[derive(Clone, Debug)]
pub struct IorLfsr {
    elems: Vec<Elem>,
    blocks: u64,
    remaining: u64,
    rng: u64,
}

impl IorLfsr {
    /// `u_lfsr_range_init(blocks, seed)`.
    pub fn new(blocks: u64, seed: u64) -> IorLfsr {
        let mut r = IorLfsr { elems: Vec::new(), blocks, remaining: blocks, rng: seed };
        let mut base = 0u64;
        for b in 0..64u8 {
            if blocks >> b & 1 == 1 {
                let mask = (1u64 << b).wrapping_sub(1);
                let state = (splitmix64(&mut r.rng) | 1) & mask;
                r.elems.push(Elem { bits: b, state, mask, base, remaining: 1u64 << b });
                base = base.wrapping_add(1u64 << b);
            }
        }
        r
    }

    /// `u_lfsr_range_step`: the next block. `blocks` is at least 1.
    pub fn step(&mut self) -> u64 {
        if self.remaining == 0 {
            // every block returned: a new permutation, seeded from the generator's state
            let seed = splitmix64(&mut self.rng);
            *self = IorLfsr::new(self.blocks, seed);
        }
        let mut r = splitmix64(&mut self.rng) % self.remaining;
        let mut x = 0;
        while r >= self.elems[x].remaining {
            r -= self.elems[x].remaining;
            x += 1;
        }
        self.remaining -= 1;
        let e = &mut self.elems[x];
        let block = e.state;
        e.remaining -= 1;
        if e.remaining == 0 {
            // the zero state is in no LFSR's sequence: it comes last
            return e.base;
        }
        if e.bits >= 2 {
            e.step();
        }
        e.base + block
    }
}

thread_local! {
    /// Per `(n, seed)`: the next `at` and the generator's state before it.
    static RANGES: RefCell<HashMap<(u64, u64), (u64, IorLfsr)>> = RefCell::new(HashMap::new());
}

/// The most `(n, seed)` pairs a thread keeps; past it they are dropped and replayed.
const KEPT: usize = 4096;

/// Value `at` of `ior_lfsr` over `n` blocks seeded by `seed` (V49: `n` ≥ 1, `at` ≥ 0).
pub fn ior_lfsr(n: i64, seed: i64, at: i64) -> anyhow::Result<i64> {
    if n < 1 {
        anyhow::bail!("permute: n {n}, not at least 1 (V49)");
    }
    if at < 0 {
        anyhow::bail!("permute: at {at}, not at least 0 (V49)");
    }
    let (n, seed, at) = (n as u64, seed as u64, at as u64);
    RANGES.with(|m| {
        let mut m = m.borrow_mut();
        if m.len() >= KEPT && !m.contains_key(&(n, seed)) {
            m.clear();
        }
        let e = m.entry((n, seed)).or_insert_with(|| (0, IorLfsr::new(n, seed)));
        if e.0 > at {
            *e = (0, IorLfsr::new(n, seed));
        }
        while e.0 < at {
            e.1.step();
            e.0 += 1;
        }
        e.0 += 1;
        Ok(e.1.step() as i64)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every value of a period is a block, each once, whatever n's bits; a second period too.
    #[test]
    fn each_period_is_a_permutation() {
        for n in [1u64, 2, 3, 6, 7, 9, 31, 33, 100, 1023, 1025] {
            let mut r = IorLfsr::new(n, 77);
            for _ in 0..2 {
                let mut v: Vec<u64> = (0..n).map(|_| r.step()).collect();
                v.sort();
                assert_eq!(v, (0..n).collect::<Vec<_>>(), "n {n}");
            }
        }
    }
}
