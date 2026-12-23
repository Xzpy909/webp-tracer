//! Rounding coefficients to levels, the multiples of a step that the file stores.

use super::costs::{context_after, Costs, MAX_LEVEL};
use super::dct::Block;
use super::ZIGZAG;

/// What kind of block is quantized, and what is around it.
#[derive(Clone, Copy)]
pub struct BlockContext {
    pub block_type: usize,
    /// The number of the first coefficient that is stored.
    pub first: usize,
    /// How many of the two neighbouring blocks have coefficients.
    pub context: usize,
}

/// Rounds each coefficient on its own, more often towards zero than away from it.
pub fn quantize_simply(coefficients: &Block, steps: [i32; 2], first: usize) -> Block {
    let mut levels = [0; 16];
    for at in first..16 {
        let step = steps[usize::from(at > 0)];
        let coefficient = i32::from(coefficients[ZIGZAG[at]]);
        // The share of a step to add before rounding down, in 1/256.
        let bias = if at == 0 { 112 } else { 90 };
        let size = (coefficient.abs() + ((step * bias) >> 8)) / step;
        levels[at] = (size.min(MAX_LEVEL) * coefficient.signum()) as i16;
    }
    levels
}

/// Finds the levels with the best balance between errors and bits.
///
/// `lambda` is how much squared error in the coefficients one bit is worth.
pub fn quantize_best(
    coefficients: &Block,
    steps: [i32; 2],
    costs: &Costs,
    lambda: f32,
    block: BlockContext,
) -> Block {
    let BlockContext {
        block_type,
        first,
        context,
    } = block;
    /// The best way so far to code the coefficients up to some place, for one context there.
    #[derive(Clone, Copy)]
    struct State {
        score: f32,
        after_zero: bool,
    }
    const UNREACHED: State = State {
        score: f32::INFINITY,
        after_zero: false,
    };
    let mut states = [UNREACHED; 3];
    states[context].score = 0.0;
    // For each place and context after it: the level there and the context before it.
    let mut steps_back = [[(0i16, 0u8); 3]; 16];
    // Scores are relative to a block of zeros, so coefficients after the end count nothing.
    let mut best_end = (lambda * costs.end(block_type, first, context), first, 0);

    for at in first..16 {
        let step = steps[usize::from(at > 0)];
        let coefficient = i32::from(coefficients[ZIGZAG[at]]);
        let size = coefficient.abs();
        let lower = (size / step).min(MAX_LEVEL);
        let upper = (lower + 1).min(MAX_LEVEL);
        // Going up from far below the middle is never worth it.
        let highest = if 3 * (size - lower * step) > step {
            upper
        } else {
            lower
        };
        let mut next = [UNREACHED; 3];
        let mut try_level = |level: i32| {
            let error = (size - level * step) as f32;
            let change = error * error - (size * size) as f32;
            let context_after = context_after(level);
            for (context, state) in states.iter().enumerate() {
                if state.score == f32::INFINITY {
                    continue;
                }
                let bits = costs.level(block_type, at, context, state.after_zero, level);
                let score = state.score + change + lambda * bits;
                if score < next[context_after].score {
                    next[context_after] = State {
                        score,
                        after_zero: level == 0,
                    };
                    let level = (level * coefficient.signum()) as i16;
                    steps_back[at][context_after] = (level, context as u8);
                }
            }
        };
        try_level(0);
        for level in lower.max(1)..=highest {
            try_level(level);
        }
        states = next;
        for (context, state) in states.iter().enumerate().skip(1) {
            let score = state.score + lambda * costs.end(block_type, at + 1, context);
            if score < best_end.0 {
                best_end = (score, at + 1, context);
            }
        }
    }

    let mut levels = [0; 16];
    let (_, end, mut context) = best_end;
    for at in (first..end).rev() {
        let (level, before) = steps_back[at][context];
        levels[at] = level;
        context = before.into();
    }
    levels
}
