use std::collections::{HashSet, VecDeque};

use sable_engine::Move;

use super::genfens::SplitMix64;

pub(super) const BINS: usize = 50;
pub(super) type Histogram = [u16; BINS];
const WINDOW: usize = 4096;
const POOL_SIZE: usize = 2048;
const START_MIX: [f64; 10] = [0.080, 0.063, 0.190, 0.220, 0.145, 0.140, 0.094, 0.064, 0.002, 0.002];

pub(super) fn bin(score: i32) -> usize {
    let scaled = BINS as f64 / (1.0 + (-f64::from(score) / 400.0).exp());
    (scaled as usize).min(BINS - 1)
}

pub(super) struct Seed {
    pub key: u64,
    pub fen: String,
    pub prefix: Vec<Move>,
    pub original: Move,
    pub score: i32,
}

pub(super) struct Sampler {
    candidates: [u64; 10],
    totals: [u32; BINS],
    recent: VecDeque<Histogram>,
    pool: Vec<(u64, Seed)>,
    seen: HashSet<u64>,
    branches: u64,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            candidates: [24, 190, 145, 98, 68, 48, 34, 28, 28, 27],
            totals: [0; BINS],
            recent: VecDeque::new(),
            pool: Vec::new(),
            seen: HashSet::new(),
            branches: 0,
        }
    }
}

impl Sampler {
    pub(super) fn accept(&mut self, score: i32, cap: u32, quiet: bool, rng: &mut SplitMix64) -> bool {
        let band = (score.unsigned_abs() / 100).min(9) as usize;
        if band == 0 && cap >= 100 && (!quiet || !(-32..0).contains(&score)) {
            return false;
        }
        self.candidates[band] += 1;
        let rate = |i: usize| START_MIX[i] / self.candidates[i] as f64;
        let max_rate = (0..=(cap / 100).min(9) as usize).map(rate).fold(0.0, f64::max);
        rng.fraction() < (rate(band) / max_rate).max(0.002)
    }

    pub(super) fn weights(&self) -> [f64; BINS] {
        let total = f64::from(self.totals.iter().sum::<u32>());
        std::array::from_fn(|i| {
            let target = match i {
                0 | 49 => 0.0115,
                1 | 48 => 0.0168,
                _ => 0.9434 / 46.0,
            };
            let observed = f64::from(self.totals[i]) + target * 4096.0;
            ((total + 4096.0) * target / observed).min(4.0).powi(2)
        })
    }

    pub(super) fn record(&mut self, counts: Histogram, seed: Option<Seed>, offset: u64, rng: &mut SplitMix64) {
        self.recent.push_back(counts);
        let old = if self.recent.len() > WINDOW { self.recent.pop_front().unwrap() } else { [0; BINS] };
        for i in 0..BINS {
            self.totals[i] += u32::from(counts[i]);
            self.totals[i] -= u32::from(old[i]);
        }
        if let Some(seed) = seed && self.remember(seed.key) {
            if self.pool.len() == POOL_SIZE {
                self.pool.swap_remove(rng.index(POOL_SIZE));
            }
            self.pool.push((offset, seed));
        }
    }

    pub(super) fn remember(&mut self, key: u64) -> bool {
        if self.seen.len() >= 1_000_000 {
            self.seen.clear();
        }
        self.seen.insert(key)
    }

    pub(super) fn take_parent(&mut self, started: u64, rng: &mut SplitMix64) -> Option<(u64, Seed)> {
        if self.pool.is_empty() || self.branches >= started * 15 / 100 {
            return None;
        }
        self.branches += 1;
        Some(self.pool.swap_remove(rng.index(self.pool.len())))
    }

    pub(super) fn decline_branch(&mut self) {
        self.branches -= 1;
    }
}
