//! Rounding coefficients to levels, the multiples of a step that the file stores.

use super::costs::{context_after, BlockContext, Costs, MAX_LEVEL};
use super::dct::Block;
use super::ZIGZAG;

/// Rounds each coefficient on its own, or drops it if that hardly shows.
///
/// `weights` say how much a squared error in each coefficient counts, and `lambda` how much a bit.
pub fn quantize_simply(
    coefficients: &Block,
    steps: [i32; 2],
    weights: &[f32; 16],
    lambda: f32,
    first: usize,
) -> Block {
    // About as many bits as it takes to write a coefficient that is not zero.
    let price = 3.0 * lambda;
    let mut levels = [0; 16];
    for at in first..16 {
        let step = steps[usize::from(at > 0)];
        let coefficient = i32::from(coefficients[ZIGZAG[at]]);
        let size = coefficient.abs();
        // How much smaller the squared error gets.
        let gain = step * (2 * size - step);
        if weights[ZIGZAG[at]] * gain as f32 > price {
            let level = (size + step / 2) / step;
            levels[at] = (level.min(MAX_LEVEL) * coefficient.signum()) as i16;
        }
    }
    levels
}

/// Finds the levels with the best balance between errors and bits.
///
/// `weights` say how much a squared error in each coefficient counts, and `lambda` how much a bit.
pub fn quantize_best(
    coefficients: &Block,
    steps: [i32; 2],
    weights: &[f32; 16],
    costs: &Costs,
    lambda: f32,
    block: BlockContext,
) -> Block {
    let first = block.first();
    let context = usize::from(block.filled_neighbours);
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
    let mut best_end = (
        lambda * costs.end(block.block_type, first, context),
        first,
        0,
    );
    // Going up from far below the middle between two levels is never worth it.
    let may_go_up = |rest: i32, step: i32| 3 * rest > step;
    let last = (first..16).rfind(|&at| {
        let size = i32::from(coefficients[ZIGZAG[at]]).abs();
        may_go_up(size, steps[usize::from(at > 0)])
    });

    for at in first..last.map_or(first, |last| last + 1) {
        let step = steps[usize::from(at > 0)];
        let coefficient = i32::from(coefficients[ZIGZAG[at]]);
        let size = coefficient.abs();
        let lower = (size / step).min(MAX_LEVEL);
        let upper = (lower + 1).min(MAX_LEVEL);
        let highest = if may_go_up(size - lower * step, step) {
            upper
        } else {
            lower
        };
        let mut next = [UNREACHED; 3];
        let mut try_level = |level: i32| {
            let error = (size - level * step) as f32;
            let change = weights[ZIGZAG[at]] * (error * error - (size * size) as f32);
            let context_after = context_after(level);
            for (context, state) in states.iter().enumerate() {
                if state.score == f32::INFINITY {
                    continue;
                }
                let bits = costs.level(block.block_type, at, context, state.after_zero, level);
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
            let score = state.score + lambda * costs.end(block.block_type, at + 1, context);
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

#[cfg(test)]
mod tests {
    use super::super::costs::BlockType;
    use super::super::tables::DEFAULT_COEFFICIENTS;
    use super::*;

    const STEPS: [i32; 2] = [9, 14];

    /// Quantizes coefficients of many sizes in both ways.
    fn check(lambda: f32, is_expected: impl Fn(i32, i32, i32) -> bool) {
        let costs = Costs::new(&DEFAULT_COEFFICIENTS);
        let block = BlockContext::new(BlockType::Luma, false, false);
        let weights = [1.0; 16];
        for i in 0..500 {
            let coefficients: Block =
                std::array::from_fn(|place| ((i * 7919 + place * 104_729) % 401) as i16 - 200);
            for levels in [
                quantize_simply(&coefficients, STEPS, &weights, lambda, 0),
                quantize_best(&coefficients, STEPS, &weights, &costs, lambda, block),
            ] {
                for (at, level) in levels.into_iter().enumerate() {
                    let step = STEPS[usize::from(at > 0)];
                    let coefficient = coefficients[ZIGZAG[at]].into();
                    let what = format!("{coefficient} became {level} steps of {step}");
                    assert!(is_expected(coefficient, level.into(), step), "{what}");
                }
            }
        }
    }

    #[test]
    fn free_bits_give_the_closest_levels() {
        check(0.0, |coefficient, level, step| {
            2 * (coefficient - level * step).abs() <= step
        });
    }

    #[test]
    fn expensive_bits_leave_only_zeros() {
        check(1e6, |_, level, _| level == 0);
    }
}
