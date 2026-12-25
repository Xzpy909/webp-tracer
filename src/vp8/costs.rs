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

/// The cost of coefficients in one place after one kind of coefficient, in bits.
#[derive(Clone, Copy, Default)]
struct ContextCosts {
    end: f32,
    /// By kind of token, with the bit that says that the block goes on.
    tokens: [f32; 11],
    /// The same after a zero, where that bit is not there.
    tokens_after_zero: [f32; 11],
}

/// What a level costs in some place, by the context there.
pub struct PlaceCosts<'a>(&'a [ContextCosts; 3]);

impl PlaceCosts<'_> {
    /// The cost of ending the block before this place, when the coefficient before was not zero.
    #[inline(always)]
    pub fn end(&self, context: usize) -> f32 {
        self.0[context].end
    }

    /// The cost of this token without its extra bits, in all three contexts.
    ///
    /// Except for the first coefficient of a block, the first context is always after a zero.
    #[inline(always)]
    pub fn token(&self, token: usize, is_first: bool) -> [f32; 3] {
        let [zero, one, more] = self.0;
        let after_zero = if is_first {
            &zero.tokens
        } else {
            &zero.tokens_after_zero
        };
        [after_zero[token], one.tokens[token], more.tokens[token]]
    }
}

/// The token for a level, and the cost of its extra bits and its sign.
#[derive(Clone, Copy, Default)]
pub struct LevelToken {
    pub token: usize,
    pub extra: f32,
}

/// The costs of everything that has a fixed table of probabilities during a pass.
pub struct Costs {
    /// The cost of a zero, by its probability.
    zero_bits: [f32; 257],
    /// By block type, place in the block and context. It costs nothing to end after the last one.
    coefficients: Box<[[[ContextCosts; 3]; 17]; 4]>,
    /// By size.
    levels: Box<[LevelToken; MAX_LEVEL as usize + 1]>,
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
        let mut coefficients = Box::new([[[ContextCosts::default(); 3]; 17]; 4]);
        for (places, bands) in coefficients.iter_mut().zip(probabilities) {
            for (contexts, band) in places.iter_mut().zip(BANDS) {
                for (costs, p) in contexts.iter_mut().zip(&bands[band]) {
                    let tokens = TOKEN_PATHS.map(|path| path_cost(path, p));
                    *costs = ContextCosts {
                        end: bit_cost(false, p[0]),
                        tokens: tokens.map(|cost| bit_cost(true, p[0]) + cost),
                        tokens_after_zero: tokens,
                    };
                }
            }
        }
        let mut levels = Box::new([LevelToken::default(); MAX_LEVEL as usize + 1]);
        for (size, level) in (0..).zip(levels.iter_mut()) {
            let token = token_for(size);
            let (smallest, extra) = TOKENS[token];
            let bits: f32 = (0..extra.len())
                .map(|i| {
                    let bit = (size - smallest) >> (extra.len() - 1 - i) & 1 != 0;
                    bit_cost(bit, extra[i])
                })
                .sum();
            let sign = if size > 0 { 1.0 } else { 0.0 };
            *level = LevelToken {
                token,
                extra: bits + sign,
            };
        }
        let mut block_modes = Box::new([[[0.0; 10]; 10]; 10]);
        for (above, probabilities) in block_modes.iter_mut().zip(&BLOCK_MODES) {
            for (left, probabilities) in above.iter_mut().zip(probabilities) {
                *left = BlockMode::ALL.map(|m| path_cost(block_mode_path(m), probabilities));
            }
        }
        Costs {
            zero_bits,
            coefficients,
            levels,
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

    /// The costs in one place of a block, which is 16 after the last one.
    #[inline(always)]
    pub fn place(&self, block_type: BlockType, at: usize) -> PlaceCosts<'_> {
        PlaceCosts(&self.coefficients[block_type as usize][at])
    }

    /// The token for a level of this size, up to [`MAX_LEVEL`].
    #[inline(always)]
    pub fn level(&self, size: usize) -> LevelToken {
        self.levels[size & MAX_LEVEL as usize]
    }

    /// The cost of a whole block.
    pub fn block(&self, block: &Levels, context: BlockContext) -> f32 {
        let places = &self.coefficients[context.block_type as usize];
        let first = context.first();
        let mut costs = &places[first][usize::from(context.filled_neighbours)];
        let mut tokens = &costs.tokens;
        let mut cost = 0.0;
        for at in first..block.end.min(16) {
            let size = usize::from(block.levels[at].unsigned_abs());
            let level = self.level(size);
            cost += tokens[level.token] + level.extra;
            costs = &places[at + 1][size.min(2)];
            tokens = if size == 0 {
                &costs.tokens_after_zero
            } else {
                &costs.tokens
            };
        }
        cost + costs.end
    }
}

/// The levels of a block, in the order of the file.
#[derive(Clone, Copy)]
pub struct Levels {
    pub levels: Block,
    /// The number after the last level that is not zero, or that of the first one in the file if
    /// all of them are.
    pub end: usize,
}

/// Turns levels back into coefficients.
#[inline]
pub fn dequantize(levels: &Levels, steps: [i32; 2]) -> Block {
    let mut coefficients = [0; 16];
    for at in 0..levels.end.min(16) {
        let step = steps[usize::from(at > 0)];
        coefficients[ZIGZAG[at]] = (i32::from(levels.levels[at]) * step) as i16;
    }
    coefficients
}
