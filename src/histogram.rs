//! Symbol counts for the five prefix codes of a group, and what they cost to code.

use crate::lz77::{prefix_encode, Token};
use crate::pixel;
use std::ops::Range;
use std::sync::OnceLock;

const LENGTH_CODES: usize = 24;
const DISTANCE_CODES: usize = 40;

/// Where each of the five alphabets sits in one flat array of counts.
#[derive(Clone, Copy)]
pub struct Layout {
    green: usize,
}

impl Layout {
    pub fn new(cache_bits: u32) -> Self {
        let cache_size = if cache_bits == 0 { 0 } else { 1 << cache_bits };
        Layout {
            green: 256 + LENGTH_CODES + cache_size,
        }
    }

    pub fn len(self) -> usize {
        self.green + 3 * 256 + DISTANCE_CODES
    }

    /// The ranges of the alphabets, in the order in which the file stores their codes.
    pub fn alphabets(self) -> [Range<usize>; 5] {
        let g = self.green;
        [
            0..g,
            g..g + 256,
            g + 256..g + 512,
            g + 512..g + 768,
            g + 768..g + 768 + DISTANCE_CODES,
        ]
    }

    #[inline]
    pub fn literal(self, color: u32) -> [usize; 4] {
        [
            pixel::green(color),
            self.green + pixel::red(color),
            self.green + 256 + pixel::blue(color),
            self.green + 512 + pixel::alpha(color),
        ]
    }

    #[inline]
    pub fn cached(self, index: u32) -> usize {
        256 + LENGTH_CODES + index as usize
    }

    #[inline]
    pub fn length(self, prefix: u32) -> usize {
        256 + prefix as usize
    }

    #[inline]
    pub fn distance(self, prefix: u32) -> usize {
        self.green + 768 + prefix as usize
    }

    /// Calls `f` with the index of each symbol that codes the token.
    #[inline]
    pub fn for_each_symbol(self, token: Token, mut f: impl FnMut(usize)) {
        match token {
            Token::Literal(color) => self.literal(color).into_iter().for_each(f),
            Token::Cached(index) => f(self.cached(index)),
            Token::Copy {
                length,
                distance_code,
            } => {
                f(self.length(prefix_encode(length).0));
                f(self.distance(prefix_encode(distance_code).0));
            }
        }
    }

    pub fn count(self, tokens: &[Token]) -> Vec<u32> {
        let mut counts = vec![0; self.len()];
        for &token in tokens {
            self.for_each_symbol(token, |s| counts[s] += 1);
        }
        counts
    }

    /// Estimates the bits needed for the symbols and for the codes themselves.
    pub fn cost(self, counts: &[u32]) -> f64 {
        self.alphabets()
            .into_iter()
            .map(|range| entropy_bits(&counts[range.clone()]) + header_bits(&counts[range]))
            .sum()
    }

    /// The estimated bits for each symbol, under codes made for these counts.
    pub fn symbol_costs(self, counts: &[u32]) -> Vec<f32> {
        let mut costs = Vec::with_capacity(counts.len());
        for range in self.alphabets() {
            let counts = &counts[range];
            let total: u32 = counts.iter().sum();
            let used = counts.iter().filter(|&&c| c > 0).count();
            // An unused symbol is priced as if it were seen less than once.
            let bits = (total.max(1) as f32).log2();
            costs.extend(counts.iter().map(|&c| match c {
                0 => bits + 2.0,
                _ if used == 1 => 0.0,
                _ => bits - (c as f32).log2(),
            }));
        }
        costs
    }
}

/// `n * log2(n)`, from a table when `n` is small.
#[inline]
pub fn n_log_n(n: u32) -> f64 {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    let exact = |n: u32| f64::from(n) * f64::from(n.max(1)).log2();
    let table = TABLE.get_or_init(|| (0..4096).map(exact).collect());
    table.get(n as usize).copied().unwrap_or_else(|| exact(n))
}

/// The Shannon entropy of the counts, in total bits.
pub fn entropy_bits(counts: &[u32]) -> f64 {
    let mut total = 0;
    let mut sum = 0.0;
    for &count in counts.iter().filter(|&&c| c > 0) {
        total += count;
        sum += n_log_n(count);
    }
    n_log_n(total) - sum
}

/// A rough size for the description of a prefix code.
fn header_bits(counts: &[u32]) -> f64 {
    let mut used = 0;
    let mut gaps = 0;
    let mut in_gap = false;
    for &count in counts {
        used += usize::from(count > 0);
        gaps += usize::from(count == 0 && !in_gap);
        in_gap = count == 0;
    }
    match used {
        0 => 4.0,
        1 => 11.0,
        2 => 19.0,
        _ => 40.0 + 2.8 * used as f64 + 3.5 * gaps as f64,
    }
}
