//! Building and writing length-limited canonical prefix codes.

use crate::bit_writer::BitWriter;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub const MAX_CODE_LENGTH: u8 = 15;
const MAX_CODE_LENGTH_CODE_LENGTH: u8 = 7;
pub const CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// The code word and its length in bits, for each symbol.
pub struct PrefixCode {
    words: Vec<(u16, u8)>,
}

impl PrefixCode {
    #[inline]
    pub fn write_symbol(&self, symbol: usize, out: &mut BitWriter) {
        let (word, length) = self.words[symbol];
        out.write(word.into(), length.into());
    }

    /// Builds the best code for the counts and writes its description.
    pub fn build_and_write(counts: &[u32], out: &mut BitWriter) -> PrefixCode {
        let used: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
        if used.len() <= 2 && used.iter().all(|&s| s < 256) {
            return write_simple(&used, counts.len(), out);
        }
        // Making similar counts equal can save more in the description than it costs.
        let size = |lengths: &[u8]| {
            let mut description = BitWriter::default();
            write_normal(lengths, &mut description);
            let symbols = counts.iter().zip(lengths);
            description.len()
                + symbols
                    .map(|(&c, &l)| c as usize * usize::from(l))
                    .sum::<usize>()
        };
        let mut lengths = code_lengths(counts, MAX_CODE_LENGTH);
        let mut smallest = size(&lengths);
        for tolerance in [0.0, 0.7, 1.4] {
            let smoothed = code_lengths(&smooth(counts, tolerance), MAX_CODE_LENGTH);
            let size = size(&smoothed);
            if size < smallest {
                (lengths, smallest) = (smoothed, size);
            }
        }
        write_normal(&lengths, out);
        PrefixCode::from_lengths(&lengths)
    }

    fn from_lengths(lengths: &[u8]) -> PrefixCode {
        let mut words = vec![(0, 0); lengths.len()];
        // A code with a single symbol takes no bits at all.
        if lengths.iter().filter(|&&l| l > 0).count() > 1 {
            let mut next = 0u16;
            for length in 1..=MAX_CODE_LENGTH {
                next <<= 1;
                for (symbol, _) in lengths.iter().enumerate().filter(|(_, &l)| l == length) {
                    words[symbol] = (next.reverse_bits() >> (16 - length), length);
                    next = next.wrapping_add(1);
                }
            }
        }
        PrefixCode { words }
    }
}

/// Replaces stretches of similar counts with their average.
///
/// `tolerance` is how far a count can be off, compared with the square root of the average.
fn smooth(counts: &[u32], tolerance: f32) -> Vec<u32> {
    let mut out = Vec::with_capacity(counts.len());
    while out.len() < counts.len() {
        let rest = &counts[out.len()..];
        let (mut sum, mut length) = (0, 0);
        for &count in rest {
            let average = if length == 0 {
                count as f32
            } else {
                sum as f32 / length as f32
            };
            if (count as f32 - average).abs() >= 1.0 + tolerance * average.sqrt() {
                break;
            }
            sum += count;
            length += 1;
        }
        if length < 4 {
            out.push(rest[0]);
        } else {
            let average = (sum + length / 2) / length;
            // A symbol that is used needs a code.
            let average = if sum > 0 { average.max(1) } else { 0 };
            out.resize(out.len() + length as usize, average);
        }
    }
    out
}

fn write_simple(used: &[usize], alphabet: usize, out: &mut BitWriter) -> PrefixCode {
    let first = used.first().copied().unwrap_or(0);
    out.write(1, 1);
    out.write(u32::from(used.len() == 2), 1);
    if first < 2 {
        out.write(0, 1);
        out.write(first as u32, 1);
    } else {
        out.write(1, 1);
        out.write(first as u32, 8);
    }
    let mut words = vec![(0, 0); alphabet];
    if let [first, second] = *used {
        out.write(second as u32, 8);
        words[first] = (0, 1);
        words[second] = (1, 1);
    }
    PrefixCode { words }
}

/// Code lengths of a Huffman code that has no word longer than `limit`.
fn code_lengths(counts: &[u32], limit: u8) -> Vec<u8> {
    let used: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
    let mut lengths = vec![0; counts.len()];
    if used.len() < 2 {
        for symbol in used {
            lengths[symbol] = 1;
        }
        return lengths;
    }
    // Raising the smallest counts flattens the tree, until it fits the limit.
    let mut floor = 1u32;
    loop {
        let depths = tree_depths(used.iter().map(|&s| counts[s].max(floor)));
        if depths.iter().all(|&d| d <= u32::from(limit)) {
            for (&symbol, depth) in used.iter().zip(depths) {
                lengths[symbol] = depth as u8;
            }
            return lengths;
        }
        floor = floor.saturating_mul(2);
    }
}

/// The depth of each leaf in the Huffman tree of the weights.
fn tree_depths(weights: impl Iterator<Item = u32>) -> Vec<u32> {
    let mut heap: BinaryHeap<_> = weights
        .enumerate()
        .map(|(node, weight)| Reverse((u64::from(weight), node)))
        .collect();
    let leaves = heap.len();
    let mut parents = vec![0; 2 * leaves - 1];
    for node in leaves..2 * leaves - 1 {
        let mut weight = 0;
        for _ in 0..2 {
            if let Some(Reverse((w, child))) = heap.pop() {
                weight += w;
                parents[child] = node;
            }
        }
        heap.push(Reverse((weight, node)));
    }
    let mut depths = vec![0; 2 * leaves - 1];
    for node in (0..2 * leaves - 2).rev() {
        depths[node] = depths[parents[node]] + 1;
    }
    depths.truncate(leaves);
    depths
}

/// One step of the run-length coding of code lengths.
struct LengthToken {
    symbol: usize,
    extra: u32,
    extra_bits: u32,
}

fn run_length_encode(lengths: &[u8]) -> Vec<LengthToken> {
    let mut tokens = Vec::new();
    let mut push = |symbol: usize, extra: usize, extra_bits| {
        tokens.push(LengthToken {
            symbol,
            extra: extra as u32,
            extra_bits,
        });
    };
    let mut previous = 8;
    for run in lengths.chunk_by(|a, b| a == b) {
        let value = run[0];
        let mut left = run.len();
        if value == 0 {
            while left >= 3 {
                let n = left.min(138);
                if n <= 10 {
                    push(17, n - 3, 3);
                } else {
                    push(18, n - 11, 7);
                }
                left -= n;
            }
        } else {
            if value != previous {
                push(value.into(), 0, 0);
                left -= 1;
                previous = value;
            }
            while left >= 3 {
                let n = left.min(6);
                push(16, n - 3, 2);
                left -= n;
            }
        }
        for _ in 0..left {
            push(value.into(), 0, 0);
        }
    }
    tokens
}

fn write_normal(lengths: &[u8], out: &mut BitWriter) {
    let tokens = run_length_encode(lengths);
    let mut counts = [0; 19];
    for token in &tokens {
        counts[token.symbol] += 1;
    }
    let token_lengths = code_lengths(&counts, MAX_CODE_LENGTH_CODE_LENGTH);
    let code = PrefixCode::from_lengths(&token_lengths);

    out.write(0, 1);
    let written = CODE_LENGTH_ORDER
        .iter()
        .rposition(|&s| token_lengths[s] > 0)
        .map_or(4, |last| (last + 1).max(4));
    out.write(written as u32 - 4, 4);
    for &symbol in &CODE_LENGTH_ORDER[..written] {
        out.write(token_lengths[symbol].into(), 3);
    }

    // Zeros at the end can be left out by giving the number of tokens instead.
    let zeros = |t: &LengthToken| matches!(t.symbol, 0 | 17 | 18);
    let kept = tokens
        .iter()
        .rposition(|t| !zeros(t))
        .map_or(2, |last| (last + 1).max(2));
    let dropped_bits: u32 = tokens
        .iter()
        .skip(kept)
        .map(|t| u32::from(code.words[t.symbol].1) + t.extra_bits)
        .sum();
    let count = kept as u32 - 2;
    let half_bits = (32 - count.leading_zeros()).max(2).div_ceil(2);
    let kept = if kept < tokens.len() && dropped_bits > 3 + 2 * half_bits {
        out.write(1, 1);
        out.write(half_bits - 1, 3);
        out.write(count, 2 * half_bits);
        kept
    } else {
        out.write(0, 1);
        tokens.len()
    };
    for token in &tokens[..kept] {
        code.write_symbol(token.symbol, out);
        out.write(token.extra, token.extra_bits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_fit_the_limit_and_fill_the_code() {
        // Fibonacci counts give the deepest possible tree.
        let mut counts = vec![1u32, 1];
        while counts.len() < 40 {
            counts.push(counts[counts.len() - 1] + counts[counts.len() - 2]);
        }
        for limit in [7, 15] {
            let lengths = code_lengths(&counts, limit);
            assert!(lengths.iter().all(|&l| (1..=limit).contains(&l)));
            let filled: f64 = lengths.iter().map(|&l| 0.5f64.powi(l.into())).sum();
            assert_eq!(filled, 1.0);
        }
    }

    #[test]
    fn run_lengths_cover_every_symbol() {
        for lengths in [
            vec![8; 256],
            vec![0; 300],
            [vec![3; 8], vec![0; 12]].concat(),
        ] {
            let covered: u32 = run_length_encode(&lengths)
                .iter()
                .map(|t| match t.symbol {
                    16 | 17 => t.extra + 3,
                    18 => t.extra + 11,
                    _ => 1,
                })
                .sum();
            assert_eq!(covered as usize, lengths.len());
        }
    }
}
