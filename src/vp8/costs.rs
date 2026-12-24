//! How many bits things take, for choosing between ways to code a block.

use super::predict::{BlockMode, Mode};
use super::tables::{CoefficientProbabilities, BLOCK_MODES, TOKENS};
use super::{BANDS, ZIGZAG};
use crate::vp8::dct::Block;

/// The largest coefficient that a token can stand for.
pub const MAX_LEVEL: i32 = 2047;

/// A choice in a tree of bits: the number of the probability, and the bit.
type Path = &'static [(usize, bool)];

/// The bits that lead to each kind of token, after the one that says that the block goes on.
#[rustfmt::skip]
const TOKEN_PATHS: [Path; 11] = [
    &[(1, false)],
    &[(1, true), (2, false)],
    &[(1, true), (2, true), (3, false), (4, false)],
    &[(1, true), (2, true), (3, false), (4, true), (5, false)],
    &[(1, true), (2, true), (3, false), (4, true), (5, true)],
    &[(1, true), (2, true), (3, true), (6, false), (7, false)],
    &[(1, true), (2, true), (3, true), (6, false), (7, true)],
    &[(1, true), (2, true), (3, true), (6, true), (8, false), (9, false)],
    &[(1, true), (2, true), (3, true), (6, true), (8, false), (9, true)],
    &[(1, true), (2, true), (3, true), (6, true), (8, true), (10, false)],
    &[(1, true), (2, true), (3, true), (6, true), (8, true), (10, true)],
];

/// The bits for the mode of a 4x4 block.
#[rustfmt::skip]
pub const fn block_mode_path(mode: BlockMode) -> Path {
    match mode {
        BlockMode::Dc => &[(0, false)],
        BlockMode::TrueMotion => &[(0, true), (1, false)],
        BlockMode::Vertical => &[(0, true), (1, true), (2, false)],
        BlockMode::Horizontal => &[(0, true), (1, true), (2, true), (3, false), (4, false)],
        BlockMode::RightDown => &[(0, true), (1, true), (2, true), (3, false), (4, true), (5, false)],
        BlockMode::VerticalRight => &[(0, true), (1, true), (2, true), (3, false), (4, true), (5, true)],
        BlockMode::LeftDown => &[(0, true), (1, true), (2, true), (3, true), (6, false)],
        BlockMode::VerticalLeft => &[(0, true), (1, true), (2, true), (3, true), (6, true), (7, false)],
        BlockMode::HorizontalDown => &[(0, true), (1, true), (2, true), (3, true), (6, true), (7, true), (8, false)],
        BlockMode::HorizontalUp => &[(0, true), (1, true), (2, true), (3, true), (6, true), (7, true), (8, true)],
    }
}

/// The bits for the mode of a whole luma block, each with its probability.
pub const fn luma_mode_bits(mode: Mode) -> [(bool, u8); 2] {
    match mode {
        Mode::Dc => [(false, 156), (false, 163)],
        Mode::Vertical => [(false, 156), (true, 163)],
        Mode::Horizontal => [(true, 156), (false, 128)],
        Mode::TrueMotion => [(true, 156), (true, 128)],
    }
}

/// The bits for the mode of the chroma blocks, each with its probability.
pub const fn chroma_mode_bits(mode: Mode) -> &'static [(bool, u8)] {
    match mode {
        Mode::Dc => &[(false, 142)],
        Mode::Vertical => &[(true, 142), (false, 114)],
        Mode::Horizontal => &[(true, 142), (true, 114), (false, 183)],
        Mode::TrueMotion => &[(true, 142), (true, 114), (true, 183)],
    }
}

/// The kind of token for a coefficient of this size.
#[inline]
fn token_for(size: i32) -> usize {
    match size {
        0..=4 => size as usize,
        5..=6 => 5,
        7..=10 => 6,
        11..=18 => 7,
        19..=34 => 8,
        35..=66 => 9,
        _ => 10,
    }
}

/// How the context for the next coefficient depends on the size of this one.
#[inline]
pub fn context_after(size: i32) -> usize {
    size.min(2) as usize
}

/// The types of blocks, in the order of the tables of probabilities.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BlockType {
    /// Luma of which the first coefficients are in a block of their own.
    LumaWithoutDc,
    LumaDc,
    Chroma,
    Luma,
}

/// What the probabilities for a block depend on.
#[derive(Clone, Copy)]
pub struct BlockContext {
    pub block_type: BlockType,
    /// How many of the blocks above and to the left have coefficients.
    pub filled_neighbours: u8,
}

impl BlockContext {
    pub fn new(block_type: BlockType, top: bool, left: bool) -> Self {
        BlockContext {
            block_type,
            filled_neighbours: u8::from(top) + u8::from(left),
        }
    }

    /// The number of the first coefficient that is stored.
    pub fn first(self) -> usize {
        usize::from(self.block_type == BlockType::LumaWithoutDc)
    }
}

/// A bit of a coefficient.
pub enum TokenBit {
    /// Its probability is in the table for the block type, at this band, context and node.
    Modelled {
        place: [usize; 3],
        bit: bool,
    },
    Fixed {
        probability: u8,
        bit: bool,
    },
}

/// Goes through the bits that code the levels of a block.
///
/// The levels are in the order of the file.
pub fn visit_bits(levels: &Block, block: BlockContext, mut f: impl FnMut(TokenBit)) {
    let first = block.first();
    let end = levels
        .iter()
        .rposition(|&l| l != 0)
        .map_or(first, |i| i + 1);
    let mut context = usize::from(block.filled_neighbours);
    let mut after_zero = false;
    for at in first..16 {
        let mut modelled = |node, bit| {
            f(TokenBit::Modelled {
                place: [BANDS[at], context, node],
                bit,
            });
        };
        // After a zero, there is always another coefficient.
        if !after_zero {
            modelled(0, at < end);
        }
        if at >= end {
            return;
        }
        let level = i32::from(levels[at]);
        let size = level.abs();
        let token = token_for(size);
        for &(node, bit) in TOKEN_PATHS[token] {
            modelled(node, bit);
        }
        let (smallest, extra) = TOKENS[token];
        for (i, &probability) in extra.iter().enumerate() {
            let bit = (size - smallest) >> (extra.len() - 1 - i) & 1 != 0;
            f(TokenBit::Fixed { probability, bit });
        }
        if size > 0 {
            f(TokenBit::Fixed {
                probability: 128,
                bit: level < 0,
            });
        }
        context = context_after(size);
        after_zero = size == 0;
    }
}

/// The cost of coefficients in one band after one kind of coefficient, in bits.
#[derive(Clone, Copy, Default)]
struct ContextCosts {
    end: f32,
    no_end: f32,
    tokens: [f32; 11],
}

/// The costs of everything that has a fixed table of probabilities during a pass.
pub struct Costs {
    /// The cost of a zero, by its probability.
    zero_bits: [f32; 257],
    /// By block type, place in the block and context.
    coefficients: Box<[[[ContextCosts; 3]; 16]; 4]>,
    /// The sign and the extra bits of each size.
    extra: Vec<f32>,
    /// By the mode above, the mode to the left and the mode itself.
    block_modes: Box<[[[f32; 10]; 10]; 10]>,
}

impl Costs {
    pub fn new(probabilities: &CoefficientProbabilities) -> Self {
        let zero_bits: [f32; 257] = std::array::from_fn(|p| 8.0 - (p.max(1) as f32).log2());
        let bit_cost = |bit: bool, probability: u8| {
            zero_bits[if bit {
                256 - usize::from(probability)
            } else {
                probability.into()
            }]
        };
        let path_cost = |path: Path, probabilities: &[u8]| -> f32 {
            path.iter()
                .map(|&(node, bit)| bit_cost(bit, probabilities[node]))
                .sum()
        };
        let mut coefficients = Box::new([[[ContextCosts::default(); 3]; 16]; 4]);
        for (places, bands) in coefficients.iter_mut().zip(probabilities) {
            for (contexts, band) in places.iter_mut().zip(BANDS) {
                for (costs, p) in contexts.iter_mut().zip(&bands[band]) {
                    *costs = ContextCosts {
                        end: bit_cost(false, p[0]),
                        no_end: bit_cost(true, p[0]),
                        tokens: TOKEN_PATHS.map(|path| path_cost(path, p)),
                    };
                }
            }
        }
        let extra = (0..=MAX_LEVEL)
            .map(|size| {
                let (smallest, extra) = TOKENS[token_for(size)];
                let bits: f32 = (0..extra.len())
                    .map(|i| {
                        let bit = (size - smallest) >> (extra.len() - 1 - i) & 1 != 0;
                        bit_cost(bit, extra[i])
                    })
                    .sum();
                bits + if size > 0 { 1.0 } else { 0.0 }
            })
            .collect();
        let mut block_modes = Box::new([[[0.0; 10]; 10]; 10]);
        for (above, probabilities) in block_modes.iter_mut().zip(&BLOCK_MODES) {
            for (left, probabilities) in above.iter_mut().zip(probabilities) {
                *left = BlockMode::ALL.map(|m| path_cost(block_mode_path(m), probabilities));
            }
        }
        Costs {
            zero_bits,
            coefficients,
            extra,
            block_modes,
        }
    }

    pub fn bits(&self, bits: &[(bool, u8)]) -> f32 {
        let cost = |&(bit, probability): &(bool, u8)| {
            let probability = usize::from(probability);
            self.zero_bits[if bit { 256 - probability } else { probability }]
        };
        bits.iter().map(cost).sum()
    }

    pub fn block_mode(&self, above: BlockMode, left: BlockMode) -> &[f32; 10] {
        &self.block_modes[above as usize][left as usize]
    }

    /// The cost of ending a block before number `at`, when the coefficient before was not zero.
    #[inline]
    pub fn end(&self, block_type: BlockType, at: usize, context: usize) -> f32 {
        if at == 16 {
            return 0.0;
        }
        self.coefficients[block_type as usize][at][context].end
    }

    /// The cost of a coefficient of this size at number `at`.
    #[inline]
    pub fn level(
        &self,
        block_type: BlockType,
        at: usize,
        context: usize,
        after_zero: bool,
        size: i32,
    ) -> f32 {
        let costs = &self.coefficients[block_type as usize][at][context];
        let go_on = if after_zero { 0.0 } else { costs.no_end };
        go_on + costs.tokens[token_for(size)] + self.extra[size as usize]
    }

    /// The cost of a whole block.
    pub fn block(&self, levels: &Block, block: BlockContext) -> f32 {
        let first = block.first();
        let end = levels
            .iter()
            .rposition(|&l| l != 0)
            .map_or(first, |i| i + 1);
        let mut context = usize::from(block.filled_neighbours);
        let mut after_zero = false;
        let mut cost = 0.0;
        for (at, &level) in levels.iter().enumerate().take(end).skip(first) {
            let size = i32::from(level).abs();
            cost += self.level(block.block_type, at, context, after_zero, size);
            context = context_after(size);
            after_zero = size == 0;
        }
        cost + self.end(block.block_type, end, context)
    }
}

/// Turns levels in the order of the file back into coefficients.
pub fn dequantize(levels: &Block, steps: [i32; 2]) -> Block {
    let mut coefficients = [0; 16];
    for (at, (&level, place)) in levels.iter().zip(ZIGZAG).enumerate() {
        coefficients[place] = (i32::from(level) * steps[usize::from(at > 0)]) as i16;
    }
    coefficients
}
