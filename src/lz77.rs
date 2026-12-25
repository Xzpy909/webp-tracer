//! Turning pixels into literals, color cache hits and copies of earlier pixels.

use crate::color_cache::ColorCache;
use crate::histogram::Layout;

const MAX_LENGTH: usize = 4096;
const DISTANCE_BITS: u32 = 20;
/// Distances above this do not fit the largest distance code.
const MAX_DISTANCE: usize = (1 << DISTANCE_BITS) - NEAR_OFFSETS.len();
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
pub struct DistanceCodes {
    near: Vec<u8>,
}

impl DistanceCodes {
    pub fn new(width: usize) -> Self {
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

/// A copy of `length` pixels from `distance` back, or no copy if both are zero.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Match {
    length: u32,
    distance: u32,
}

impl Match {
    /// How many pixels it stands for as a step of a [`Parse`]. No match is a single pixel.
    #[inline]
    fn pixels(self) -> usize {
        self.length.max(1) as usize
    }

    #[inline]
    fn pack(self) -> PackedMatch {
        PackedMatch(self.length.saturating_sub(1) << DISTANCE_BITS | self.distance)
    }
}

/// A match in four bytes, for the lists that have one for every pixel of the image.
#[derive(Clone, Copy, Default)]
struct PackedMatch(u32);

impl PackedMatch {
    #[inline]
    fn unpack(self) -> Match {
        let distance = self.0 & ((1 << DISTANCE_BITS) - 1);
        Match {
            length: (self.0 >> DISTANCE_BITS) + u32::from(distance > 0),
            distance,
        }
    }
}

/// How hard to look for matches.
#[derive(Clone, Copy)]
pub struct SearchLimits {
    /// How many earlier positions to try for each pixel.
    pub chain: usize,
    /// A match this long ends the search.
    pub good_length: usize,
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

/// The length of a match one pixel further on, given its length here.
#[inline]
fn next_length(pixels: &[u32], from: usize, at: usize, length: usize) -> usize {
    match length {
        // It ends at the same place, because something other than the limit ended it.
        1..MAX_LENGTH => length - 1,
        // Often there is no match, and this tells so without a call.
        0 if pixels[from] != pixels[at] => 0,
        _ => match_length(pixels, from, at, length.saturating_sub(1)),
    }
}

/// Follows the matches with the pixel to the left and the one above, which have the cheapest
/// distances.
struct Neighbours {
    distances: [usize; 2],
    lengths: [usize; 2],
}

impl Neighbours {
    fn new(width: usize) -> Self {
        Neighbours {
            distances: [1, width],
            lengths: [0; 2],
        }
    }

    /// The longer of the two matches. This has to be called for every pixel in turn.
    #[inline]
    fn longest_match(&mut self, pixels: &[u32], at: usize) -> Match {
        let mut best = Match::default();
        for (&distance, length) in self.distances.iter().zip(&mut self.lengths) {
            if distance <= at {
                *length = next_length(pixels, at - distance, at, *length);
                if *length > best.length as usize {
                    best = Match {
                        length: *length as u32,
                        distance: distance as u32,
                    };
                }
            }
        }
        best
    }
}

/// Stands for no position at all, and is out of reach of every other one.
const NONE: u32 = u32::MAX;
/// A place in the chain is used again when the last position there is out of reach.
const WINDOW: usize = 1 << DISTANCE_BITS;

/// The first position from `candidate` on along the chain that has the wanted pixel.
///
/// Every position that does not have it takes one of the `tries`.
#[inline]
fn follow(
    pixels: &[u32],
    chain: &[u32],
    at: usize,
    wanted: u32,
    mut candidate: u32,
    tries: &mut usize,
) -> Option<usize> {
    while *tries > 0 {
        let from = candidate as usize;
        if at.wrapping_sub(from) > MAX_DISTANCE {
            return None;
        }
        if pixels[from] == wanted {
            return Some(from);
        }
        candidate = chain[from % WINDOW];
        *tries -= 1;
    }
    None
}

/// The best match for each pixel of an image, among those that were tried.
#[derive(Clone)]
pub struct Matches<'a> {
    pixels: &'a [u32],
    width: usize,
    codes: &'a DistanceCodes,
    best: Vec<PackedMatch>,
}

impl<'a> Matches<'a> {
    pub fn find(
        pixels: &'a [u32],
        width: usize,
        codes: &'a DistanceCodes,
        limits: SearchLimits,
    ) -> Self {
        let n = pixels.len();
        let mut found = Vec::with_capacity(n);
        let mut heads = vec![NONE; 1 << HASH_BITS];
        let mut chain = vec![NONE; n.min(WINDOW)];
        // Weighs the pixels covered against the bits that the distance takes.
        let score = |m: Match| {
            let distance_bits = codes.code(m.distance as usize).ilog2();
            i64::from(m.length) * 8 - i64::from(distance_bits)
        };

        let mut neighbours = Neighbours::new(width);
        let mut best = Match::default();
        // How many pixels after the current one have the same color.
        let mut run = 0usize;
        for at in 0..n {
            // The match of the pixel before goes on here, unless it ended there.
            if best.length > 1 {
                let from = at - best.distance as usize;
                best.length = next_length(pixels, from, at, best.length as usize) as u32;
            } else {
                best = Match::default();
            }
            let near = neighbours.longest_match(pixels, at);
            if near.length > 0 && (best.length == 0 || score(near) >= score(best)) {
                best = near;
            }
            if at + 1 < n {
                // Inside a run of one color, only places with as much of the run left are of use.
                run = next_length(pixels, at, at + 1, run);
                let next = if run == 0 { pixels[at + 1] } else { run as u32 };
                let pair = u64::from(pixels[at]) << 32 | u64::from(next);
                let hash = pair.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - HASH_BITS);
                let head = &mut heads[hash as usize];
                let mut candidate = *head;
                chain[at % WINDOW] = *head;
                *head = at as u32;
                // Beating a match that is already long is rare, and comparing takes long.
                let mut tries = if best.length < 32 {
                    limits.chain
                } else {
                    limits.chain / 4
                };
                while tries > 0 && (best.length as usize) < limits.good_length {
                    // Distances only grow along the chain, so a match has to be longer to win.
                    let probe = best.length as usize;
                    let Some(&wanted) = pixels.get(at + probe) else {
                        break;
                    };
                    let next = follow(&pixels[probe..], &chain, at, wanted, candidate, &mut tries);
                    let Some(from) = next else {
                        break;
                    };
                    if pixels[from + probe / 2] == pixels[at + probe / 2] {
                        let found = Match {
                            length: match_length(pixels, from, at, 0) as u32,
                            distance: (at - from) as u32,
                        };
                        if found.length > 1 && (best.length == 0 || score(found) > score(best)) {
                            best = found;
                        }
                    }
                    candidate = chain[from % WINDOW];
                    tries -= 1;
                }
            }
            found.push(best.pack());
        }
        Matches {
            pixels,
            width,
            codes,
            best: found,
        }
    }

    /// Takes matches as they come, unless the next pixel starts a longer one.
    ///
    /// A match also has to be cheaper than its pixels are at `literal_bits` each.
    pub fn parse_lazily(self, literal_bits: f64) -> Parse<'a> {
        // What the two prefix symbols of a copy take, with a margin because a short copy that
        // barely pays off makes the symbols of the longer ones dearer.
        const SYMBOL_BITS: u32 = 18;
        // The steps replace the matches in the same list, as there are never more of them.
        let mut steps = self.best;
        let mut count = 0;
        let mut at = 0;
        while at < steps.len() {
            let m = steps[at].unpack();
            let next = steps.get(at + 1).map_or(0, |m| m.unpack().length);
            let worth_it = m.length > 1 && {
                let code = self.codes.code(m.distance as usize);
                let bits = SYMBOL_BITS + prefix_encode(m.length).1 + prefix_encode(code).1;
                f64::from(m.length) * literal_bits > f64::from(bits)
            };
            let step = if worth_it && next <= m.length {
                m
            } else {
                Match::default()
            };
            steps[count] = step.pack();
            count += 1;
            at += step.pixels();
        }
        steps.truncate(count);
        Parse {
            pixels: self.pixels,
            codes: self.codes,
            steps: Steps(steps),
        }
    }

    /// Finds the cheapest way to code the image, given the bits each symbol takes.
    ///
    /// `costs` has one table per group, and `group_at` tells which group codes a pixel.
    pub fn parse_cheapest(
        &self,
        cache_bits: u32,
        costs: &[Vec<f32>],
        group_at: impl Fn(usize) -> usize,
    ) -> Parse<'a> {
        let pixels = self.pixels;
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

        // The cache holds the same colors at a pixel however the pixels before it are coded.
        let mut singles = Tokenizer::new(pixels, self.codes, cache_bits);
        let mut neighbours = Neighbours::new(self.width);
        // The cheapest cost to reach each pixel, for as many of them as a copy can reach.
        const REACH: usize = 2 * MAX_LENGTH;
        let mut total = vec![f64::INFINITY; REACH];
        // The last step on the cheapest way that ends with each pixel.
        let mut steps = vec![PackedMatch::default(); n];
        total[0] = 0.0;
        for at in 0..n {
            let group = group_at(at);
            let (table, length_costs) = (&costs[group], &length_costs[group]);
            let here = std::mem::replace(&mut total[at % REACH], f64::INFINITY);
            let mut arrive = |step: Match, cost: f64| {
                let end = at + step.pixels();
                if cost < total[end % REACH] {
                    total[end % REACH] = cost;
                    steps[end - 1] = step.pack();
                }
            };
            let mut literal = 0.0;
            layout.for_each_symbol(singles.token(Match::default()), |s| literal += table[s]);
            arrive(Match::default(), here + f64::from(literal));

            let near = neighbours.longest_match(pixels, at);
            let best = self.best[at].unpack();
            let candidates = [near, best];
            let count = if near.distance == best.distance { 1 } else { 2 };
            for m in &candidates[2 - count..] {
                if m.length == 0 {
                    continue;
                }
                let (prefix, extra_bits, _) = prefix_encode(self.codes.code(m.distance as usize));
                let base = here + f64::from(table[layout.distance(prefix)]) + f64::from(extra_bits);
                let mut arrive_after = |length: u32| {
                    let cost = base + f64::from(length_costs[length as usize]);
                    arrive(Match { length, ..*m }, cost);
                };
                // Every short length, then only the longest one of each prefix symbol.
                (1..=m.length.min(16)).for_each(&mut arrive_after);
                let mut step = 8;
                let mut length = 16;
                while length + step < m.length {
                    length += step;
                    arrive_after(length);
                    if length.is_power_of_two() {
                        step *= 2;
                    }
                }
                arrive_after(m.length);
            }
        }

        // Go back from the end, and move the steps taken to the end of the list.
        let mut at = n;
        let mut first = n;
        while at > 0 {
            let step = steps[at - 1];
            at -= step.unpack().pixels();
            first -= 1;
            steps[first] = step;
        }
        steps.drain(..first);
        Parse {
            pixels,
            codes: self.codes,
            steps: Steps(steps),
        }
    }
}

/// The copies of a [`Parse`], in the order of the image. A single pixel is there as no match.
#[derive(Clone)]
pub struct Steps(Vec<PackedMatch>);

/// The image split into copies and single pixels.
pub struct Parse<'a> {
    pixels: &'a [u32],
    codes: &'a DistanceCodes,
    steps: Steps,
}

impl<'a> Parse<'a> {
    /// A parse of these pixels that was taken apart by [`Parse::into_steps`].
    pub fn from_steps(pixels: &'a [u32], codes: &'a DistanceCodes, steps: Steps) -> Self {
        Parse {
            pixels,
            codes,
            steps,
        }
    }

    pub fn into_steps(self) -> Steps {
        self.steps
    }

    /// The tokens for the image, with a color cache of this size or without one if it is zero.
    pub fn tokens(&self, cache_bits: u32) -> impl Iterator<Item = Token> + '_ {
        let mut tokenizer = Tokenizer::new(self.pixels, self.codes, cache_bits);
        let steps = &self.steps.0;
        steps.iter().map(move |step| tokenizer.token(step.unpack()))
    }

    /// How many bits the lengths and distances take besides their symbols.
    pub fn extra_bits(&self) -> u64 {
        let copies = self.steps.0.iter().map(|s| s.unpack());
        copies
            .filter(|m| m.length > 0)
            .map(|m| {
                let code = self.codes.code(m.distance as usize);
                u64::from(prefix_encode(m.length).1 + prefix_encode(code).1)
            })
            .sum()
    }
}

/// Turns the steps through an image into tokens, one after the other.
struct Tokenizer<'a> {
    /// The pixels from the current position on.
    rest: &'a [u32],
    codes: &'a DistanceCodes,
    cache: Option<ColorCache>,
}

impl<'a> Tokenizer<'a> {
    fn new(pixels: &'a [u32], codes: &'a DistanceCodes, cache_bits: u32) -> Self {
        Tokenizer {
            rest: pixels,
            codes,
            cache: (cache_bits > 0).then(|| ColorCache::new(cache_bits)),
        }
    }

    #[inline]
    fn token(&mut self, step: Match) -> Token {
        let (covered, rest) = self.rest.split_at(step.pixels());
        self.rest = rest;
        if step.length == 0 {
            let color = covered[0];
            let hit = self.cache.as_mut().and_then(|c| c.insert(color));
            return hit.map_or(Token::Literal(color), Token::Cached);
        }
        if let Some(cache) = &mut self.cache {
            for &color in covered {
                cache.insert(color);
            }
        }
        Token::Copy {
            length: step.length,
            distance_code: self.codes.code(step.distance as usize),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_matches_keep_the_values() {
        assert_eq!(Match::default().pack().unpack(), Match::default());
        for length in [1, 2, MAX_LENGTH as u32] {
            for distance in [1, 2, MAX_DISTANCE as u32] {
                let m = Match { length, distance };
                assert_eq!(m.pack().unpack(), m);
            }
        }
    }

    #[test]
    fn copies_reach_as_far_as_the_format_allows() {
        let mut noise = 1u32;
        let mut next = || {
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            noise
        };
        for (distance, is_in_reach) in [(MAX_DISTANCE, true), (MAX_DISTANCE + 1, false)] {
            // The end repeats what comes after the first thousand pixels.
            let mut pixels: Vec<u32> = (0..1000 + distance).map(|_| next()).collect();
            pixels.extend_from_within(1000..1100);
            let codes = DistanceCodes::new(700);
            let limits = SearchLimits {
                chain: 200,
                good_length: 200,
            };
            let matches = Matches::find(&pixels, 700, &codes, limits);
            let expected = Match {
                length: 100,
                distance: distance as u32,
            };
            let found = matches.best[1000 + distance].unpack();
            assert_eq!(found == expected, is_in_reach, "{found:?}");
        }
    }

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
