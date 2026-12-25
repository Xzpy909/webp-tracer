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

    pub fn count(self, tokens: impl Iterator<Item = Token>) -> Vec<u32> {
        let mut counts = vec![0; self.len()];
        for token in tokens {
            self.for_each_symbol(token, |s| counts[s] += 1);
        }
        counts
    }

    /// Estimates the bits needed for the symbols and for the codes themselves.
    pub fn cost(self, counts: &[u32]) -> f64 {
        self.alphabets()
            .into_iter()
            .map(|range| code_bits(&counts[range.clone()]) + header_bits(&counts[range]))
            .sum()
    }

    /// The estimated bits for each symbol, under codes made for these counts.
    pub fn symbol_costs(self, counts: &[u32]) -> Vec<f32> {
        let mut costs = Vec::with_capacity(counts.len());
        for range in self.alphabets() {
            push_costs(counts[range].iter().map(|&c| c as f32), &mut costs);
        }
        costs
    }

    /// Like `symbol_costs`, but expects some of the symbols that the whole image has.
    pub fn smoothed_costs(self, counts: &[u32], global: &[u32]) -> Vec<f32> {
        /// How many symbols of the whole image to add to those of the group.
        const PRIOR: f32 = 32.0;
        let mut costs = Vec::with_capacity(counts.len());
        for range in self.alphabets() {
            let (counts, global) = (&counts[range.clone()], &global[range]);
            let start = costs.len();
            let share = PRIOR / global.iter().sum::<u32>().max(1) as f32;
            let pairs = counts.iter().zip(global);
            push_costs(
                pairs.map(|(&c, &g)| c as f32 + share * g as f32),
                &mut costs,
            );
            let total: u32 = counts.iter().sum();
            if total > 0 && counts.contains(&total) {
                // The only symbol is free, but any other one makes all of them take bits.
                let new = costs.split_at_mut(start).1.iter_mut();
                for (cost, &count) in new.zip(counts) {
                    *cost = if count > 0 {
                        0.0
                    } else {
                        cost.max(0.3 * total as f32)
                    };
                }
            }
        }
        costs
    }
}

/// Appends the bits that each symbol of an alphabet takes in a prefix code for these weights.
fn push_costs(weights: impl Iterator<Item = f32> + Clone, costs: &mut Vec<f32>) {
    let start = costs.len();
    let mut total: f32 = weights.clone().sum();
    // Symbols that are more common than all the ones after them together. Each still takes a bit.
    let mut common: [Option<usize>; 3] = [None; 3];
    for i in 0..common.len() {
        let rest = weights.clone().enumerate();
        let rest = rest.filter(|&(at, _)| !common.contains(&Some(at)));
        let Some((at, largest)) = rest.max_by(|a, b| a.1.total_cmp(&b.1)) else {
            break;
        };
        if 2.0 * largest <= total || total - largest < 0.5 {
            break;
        }
        common[i] = Some(at);
        total -= largest;
    }
    let common = common.iter().flatten();
    let bits = common.clone().count() as f32 + total.max(1.0).log2();
    costs.extend(weights.map(|w| match w {
        // An unused symbol is priced as if it were seen less than once.
        0.0 => bits + 2.0,
        _ => bits - w.log2(),
    }));
    for (i, at) in common.enumerate() {
        costs[start + at] = i as f32 + 1.0;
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

/// Calls `f` with every count that is not zero.
#[inline(always)]
fn for_each_used(counts: &[u32], mut f: impl FnMut(u32)) {
    let mut used = [0; 256];
    for part in counts.chunks(256) {
        // Collecting them first takes no branch that depends on the counts.
        let mut n = 0;
        for &count in part {
            used[n % 256] = count;
            n += usize::from(count > 0);
        }
        used[..n].iter().for_each(|&count| f(count));
    }
}

/// The Shannon entropy of the counts, in total bits.
pub fn entropy_bits(counts: &[u32]) -> f64 {
    let mut total = 0;
    let mut sum = 0.0;
    for_each_used(counts, |count| {
        total += count;
        sum += n_log_n(count);
    });
    n_log_n(total) - sum
}

/// The bits that a prefix code takes for the counts.
///
/// This is more than the entropy when a symbol is more common than all the others together.
/// It still takes a bit, and so does telling that a symbol is one of the others.
fn code_bits(counts: &[u32]) -> f64 {
    let mut total = 0;
    let mut sum = 0.0;
    let mut largest = [0u32; 3];
    for_each_used(counts, |count| {
        total += count;
        sum += n_log_n(count);
        if count > largest[2] {
            largest[2] = count;
            if count > largest[1] {
                largest.swap(1, 2);
            }
            if count > largest[0] {
                largest.swap(0, 1);
            }
        }
    });
    let mut bits = 0.0;
    for count in largest {
        if 2 * count <= total || count == total {
            break;
        }
        bits += f64::from(total);
        total -= count;
        sum -= n_log_n(count);
    }
    bits + n_log_n(total) - sum
}

/// A rough size for the description of a prefix code.
fn header_bits(counts: &[u32]) -> f64 {
    let used: u32 = counts.iter().map(|&count| u32::from(count > 0)).sum();
    // Every gap starts with a zero that comes first or after a count.
    let pairs = counts.iter().zip(counts.get(1..).unwrap_or_default());
    let starts = pairs.map(|(&a, &b)| u32::from(a > 0) & u32::from(b == 0));
    let gaps = starts.sum::<u32>() + u32::from(counts.first() == Some(&0));
    match used {
        0 => 4.0,
        1 => 11.0,
        2 => 19.0,
        _ => 40.0 + 2.8 * f64::from(used) + 3.5 * f64::from(gaps),
    }
}
