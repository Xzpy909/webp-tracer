//! Turning pixels into literals, color cache hits and copies of earlier pixels.

use crate::color_cache::ColorCache;
use crate::histogram::Layout;

const MAX_LENGTH: usize = 4096;
/// Distances above this do not fit the largest distance code.
const MAX_DISTANCE: usize = (1 << 20) - NEAR_OFFSETS.len();
const HASH_BITS: u32 = 16;

/// The offsets, left and up, that have the 120 shortest distance codes.
#[rustfmt::skip]
pub const NEAR_OFFSETS: [(i8, u8); 120] = [
    (0, 1), (1, 0), (1, 1), (-1, 1), (0, 2), (2, 0), (1, 2), (-1, 2), (2, 1), (-2, 1),
    (2, 2), (-2, 2), (0, 3), (3, 0), (1, 3), (-1, 3), (3, 1), (-3, 1), (2, 3), (-2, 3),
    (3, 2), (-3, 2), (0, 4), (4, 0), (1, 4), (-1, 4), (4, 1), (-4, 1), (3, 3), (-3, 3),
    (2, 4), (-2, 4), (4, 2), (-4, 2), (0, 5), (3, 4), (-3, 4), (4, 3), (-4, 3), (5, 0),
    (1, 5), (-1, 5), (5, 1), (-5, 1), (2, 5), (-2, 5), (5, 2), (-5, 2), (4, 4), (-4, 4),
    (3, 5), (-3, 5), (5, 3), (-5, 3), (0, 6), (6, 0), (1, 6), (-1, 6), (6, 1), (-6, 1),
    (2, 6), (-2, 6), (6, 2), (-6, 2), (4, 5), (-4, 5), (5, 4), (-5, 4), (3, 6), (-3, 6),
    (6, 3), (-6, 3), (0, 7), (7, 0), (1, 7), (-1, 7), (5, 5), (-5, 5), (7, 1), (-7, 1),
    (4, 6), (-4, 6), (6, 4), (-6, 4), (2, 7), (-2, 7), (7, 2), (-7, 2), (3, 7), (-3, 7),
    (7, 3), (-7, 3), (5, 6), (-5, 6), (6, 5), (-6, 5), (8, 0), (4, 7), (-4, 7), (7, 4),
    (-7, 4), (8, 1), (8, 2), (6, 6), (-6, 6), (8, 3), (5, 7), (-5, 7), (7, 5), (-7, 5),
    (8, 4), (6, 7), (-6, 7), (7, 6), (-7, 6), (8, 5), (7, 7), (-7, 7), (8, 6), (8, 7),
];

/// One coded element of the image.
#[derive(Clone, Copy, Debug)]
pub enum Token {
    Literal(u32),
    Cached(u32),
    Copy { length: u32, distance_code: u32 },
}

impl Token {
    /// How many pixels the token stands for.
    #[inline]
    pub fn pixels(self) -> usize {
        match self {
            Token::Copy { length, .. } => length as usize,
            _ => 1,
        }
    }
}

/// Splits a length or distance into its prefix symbol, extra bit count and extra bits.
#[inline]
pub fn prefix_encode(value: u32) -> (u32, u32, u32) {
    let v = value - 1;
    if v < 4 {
        return (v, 0, 0);
    }
    let high = v.ilog2();
    let extra_bits = high - 1;
    let second = v >> extra_bits & 1;
    (2 * high + second, extra_bits, v & ((1 << extra_bits) - 1))
}

/// Maps pixel distances to the codes stored in the file.
struct DistanceCodes {
    near: Vec<u8>,
}

impl DistanceCodes {
    fn new(width: usize) -> Self {
        let mut near = vec![0; 7 * width + 9];
        // Reversed, so that the shortest code wins when offsets coincide in a narrow image.
        for (i, &(left, up)) in NEAR_OFFSETS.iter().enumerate().rev() {
            let distance = up as isize * width as isize + left as isize;
            if distance >= 1 {
                near[distance as usize] = i as u8 + 1;
            }
        }
        DistanceCodes { near }
    }

    #[inline]
    fn code(&self, distance: usize) -> u32 {
        match self.near.get(distance) {
            Some(&code) if code > 0 => code.into(),
            _ => (distance + NEAR_OFFSETS.len()) as u32,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Match {
    length: u32,
    distance: u32,
}

/// How hard to look for matches.
#[derive(Clone, Copy)]
pub struct SearchLimits {
    /// How many earlier positions to try for each pixel.
    pub chain: usize,
    /// A match this long ends the search.
    pub good_length: usize,
}

/// The best matches found for each pixel of an image.
pub struct Matches {
    /// The longest match with a cheap distance: the pixel to the left or the one above.
    near: Vec<Match>,
    /// The best match at any distance.
    any: Vec<Match>,
    codes: DistanceCodes,
}

#[inline]
fn match_length(pixels: &[u32], from: usize, at: usize, known: usize) -> usize {
    let limit = (pixels.len() - at).min(MAX_LENGTH);
    let known = known.min(limit);
    let earlier = &pixels[from + known..from + limit];
    let later = &pixels[at + known..at + limit];
    // Whole chunks at a time first, which the compiler turns into wide comparisons.
    const CHUNK: usize = 8;
    let chunks = earlier.chunks_exact(CHUNK).zip(later.chunks_exact(CHUNK));
    let same = CHUNK * chunks.take_while(|(a, b)| a == b).count();
    let rest = earlier[same..].iter().zip(&later[same..]);
    known + same + rest.take_while(|(a, b)| a == b).count()
}

/// Matches carry over from one pixel to the next, one shorter, without comparing again.
#[inline]
fn carried(previous: Option<&Match>) -> Match {
    match previous {
        Some(m) if m.length > 1 => Match {
            length: m.length - 1,
            distance: m.distance,
        },
        _ => Match::default(),
    }
}

impl Matches {
    pub fn find(pixels: &[u32], width: usize, limits: SearchLimits) -> Self {
        let n = pixels.len();
        let codes = DistanceCodes::new(width);
        let mut near: Vec<Match> = Vec::with_capacity(n);
        let mut any: Vec<Match> = Vec::with_capacity(n);
        const NONE: u32 = u32::MAX;
        let mut heads = vec![NONE; 1 << HASH_BITS];
        let mut chain = vec![NONE; n];
        // Weighs the pixels covered against the bits that the distance takes.
        let score = |m: Match| {
            let distance_bits = codes.code(m.distance as usize).ilog2();
            i64::from(m.length) * 8 - i64::from(distance_bits)
        };

        let mut near_lengths = [0usize; 2];
        // How many pixels after the current one have the same color.
        let mut run = 0usize;
        for at in 0..n {
            let mut best_near = Match::default();
            for (distance, length) in [1, width].into_iter().zip(&mut near_lengths) {
                if distance <= at {
                    // One less than at the pixel before, unless it ended there.
                    *length = match_length(pixels, at - distance, at, length.saturating_sub(1));
                    if *length > best_near.length as usize {
                        best_near = Match {
                            length: *length as u32,
                            distance: distance as u32,
                        };
                    }
                }
            }

            let mut best = carried(any.last());
            if best.length > 0 {
                let from = at - best.distance as usize;
                best.length = match_length(pixels, from, at, best.length as usize) as u32;
            }
            if best_near.length > 0 && (best.length == 0 || score(best_near) >= score(best)) {
                best = best_near;
            }
            if at + 1 < n {
                // Inside a run of one color, only places with as much of the run left are of use.
                run = match_length(pixels, at, at + 1, run.saturating_sub(1));
                let next = if run == 0 { pixels[at + 1] } else { run as u32 };
                let pair = u64::from(pixels[at]) << 32 | u64::from(next);
                let hash = pair.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - HASH_BITS);
                let head = &mut heads[hash as usize];
                let mut candidate = *head;
                chain[at] = *head;
                *head = at as u32;
                // Beating a match that is already long is rare, and comparing takes long.
                let mut tries = if best.length < 32 {
                    limits.chain
                } else {
                    limits.chain / 4
                };
                while candidate != NONE && tries > 0 && (best.length as usize) < limits.good_length
                {
                    let from = candidate as usize;
                    if at - from > MAX_DISTANCE {
                        break;
                    }
                    // Distances only grow along the chain, so a match has to be longer to win.
                    let probe = best.length as usize;
                    if at + probe >= n {
                        break;
                    }
                    if pixels[from + probe] == pixels[at + probe]
                        && pixels[from + probe / 2] == pixels[at + probe / 2]
                    {
                        let found = Match {
                            length: match_length(pixels, from, at, 0) as u32,
                            distance: (at - from) as u32,
                        };
                        if found.length > 1 && (best.length == 0 || score(found) > score(best)) {
                            best = found;
                        }
                    }
                    candidate = chain[from];
                    tries -= 1;
                }
            }
            near.push(best_near);
            any.push(best);
        }
        Matches { near, any, codes }
    }

    fn copy(&self, m: Match) -> Token {
        Token::Copy {
            length: m.length,
            distance_code: self.codes.code(m.distance as usize),
        }
    }

    /// Takes matches as they come, unless the next pixel starts a longer one.
    ///
    /// A match also has to be cheaper than its pixels are at `literal_bits` each.
    pub fn parse_lazily(&self, pixels: &[u32], literal_bits: f64) -> Vec<Token> {
        // What the two prefix symbols of a copy take, with a margin because a short copy that
        // barely pays off makes the symbols of the longer ones dearer.
        const SYMBOL_BITS: u32 = 18;
        let mut tokens = Vec::new();
        let mut at = 0;
        while at < pixels.len() {
            let m = self.any[at];
            let next = self.any.get(at + 1).map_or(0, |m| m.length);
            let worth_it = m.length > 1 && {
                let code = self.codes.code(m.distance as usize);
                let bits = SYMBOL_BITS + prefix_encode(m.length).1 + prefix_encode(code).1;
                f64::from(m.length) * literal_bits > f64::from(bits)
            };
            if worth_it && next <= m.length {
                tokens.push(self.copy(m));
                at += m.length as usize;
            } else {
                tokens.push(Token::Literal(pixels[at]));
                at += 1;
            }
        }
        tokens
    }

    /// Finds the cheapest way to code the image, given the bits each symbol takes.
    ///
    /// `costs` has one table per group, and `group_at` tells which group codes a pixel.
    pub fn parse_cheapest(
        &self,
        pixels: &[u32],
        cache_bits: u32,
        costs: &[Vec<f32>],
        group_at: impl Fn(usize) -> usize,
    ) -> Vec<Token> {
        let n = pixels.len();
        let layout = Layout::new(cache_bits);
        // For each group, the cost of every length, with its extra bits.
        let length_costs: Vec<Vec<f32>> = costs
            .iter()
            .map(|table| {
                let of_length = |length| {
                    let (prefix, extra_bits, _) = prefix_encode(length);
                    table[layout.length(prefix)] + extra_bits as f32
                };
                std::iter::once(0.0)
                    .chain((1..=MAX_LENGTH as u32).map(of_length))
                    .collect()
            })
            .collect();

        let mut cache = (cache_bits > 0).then(|| ColorCache::new(cache_bits));
        // The cache holds the same colors at a pixel however the pixels before it were coded.
        let single: Vec<Token> = pixels
            .iter()
            .map(|&p| match cache.as_mut().and_then(|c| c.insert(p)) {
                Some(index) => Token::Cached(index),
                None => Token::Literal(p),
            })
            .collect();

        // The cheapest cost to reach each pixel, and the copy that ends there if one does.
        let mut total = vec![f64::INFINITY; n + 1];
        let mut arrival = vec![Match::default(); n + 1];
        total[0] = 0.0;
        for at in 0..n {
            let group = group_at(at);
            let (table, length_costs) = (&costs[group], &length_costs[group]);
            let here = total[at];
            let mut literal = 0.0;
            layout.for_each_symbol(single[at], |s| literal += table[s]);
            if here + f64::from(literal) < total[at + 1] {
                total[at + 1] = here + f64::from(literal);
                arrival[at + 1] = Match::default();
            }
            let (near, any) = (self.near[at], self.any[at]);
            let candidates = [near, any];
            let count = if near.distance == any.distance { 1 } else { 2 };
            for m in &candidates[2 - count..] {
                if m.length == 0 {
                    continue;
                }
                let (prefix, extra_bits, _) = prefix_encode(self.codes.code(m.distance as usize));
                let base = here + f64::from(table[layout.distance(prefix)]) + f64::from(extra_bits);
                let mut arrive = |length: usize| {
                    let cost = base + f64::from(length_costs[length]);
                    if cost < total[at + length] {
                        total[at + length] = cost;
                        arrival[at + length] = Match {
                            length: length as u32,
                            distance: m.distance,
                        };
                    }
                };
                // Every short length, then only the longest one of each prefix symbol.
                let longest = m.length as usize;
                (1..=longest.min(16)).for_each(&mut arrive);
                let mut step = 8;
                let mut length = 16;
                while length + step < longest {
                    length += step;
                    arrive(length);
                    if length.is_power_of_two() {
                        step *= 2;
                    }
                }
                arrive(longest);
            }
        }

        let mut tokens = Vec::new();
        let mut at = n;
        while at > 0 {
            let m = arrival[at];
            if m.length == 0 {
                at -= 1;
                tokens.push(single[at]);
            } else {
                at -= m.length as usize;
                tokens.push(self.copy(m));
            }
        }
        tokens.reverse();
        tokens
    }
}

/// Replaces literals that the color cache holds with their index in it.
pub fn use_color_cache(tokens: &[Token], pixels: &[u32], cache_bits: u32) -> Vec<Token> {
    if cache_bits == 0 {
        return tokens.to_vec();
    }
    let mut cache = ColorCache::new(cache_bits);
    let mut at = 0;
    tokens
        .iter()
        .map(|&token| {
            let covered = &pixels[at..at + token.pixels()];
            at += covered.len();
            if let Token::Literal(color) = token {
                return cache.insert(color).map_or(token, Token::Cached);
            }
            for &color in covered {
                cache.insert(color);
            }
            token
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_codes_keep_the_value() {
        for value in 1..=1 << 20 {
            let (prefix, extra_bits, extra) = prefix_encode(value);
            // The decoding formula from the specification.
            let decoded = if prefix < 4 {
                prefix + 1
            } else {
                ((2 + (prefix & 1)) << ((prefix - 2) >> 1)) + extra + 1
            };
            assert_eq!(decoded, value);
            assert!(prefix < 40 && extra >> extra_bits == 0);
        }
    }
}
