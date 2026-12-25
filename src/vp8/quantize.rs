//! Rounding coefficients to levels, the multiples of a step that the file stores.

use super::costs::{BlockContext, Costs, Levels, MAX_LEVEL};
use super::dct::Block;
use super::lanes::{in_file_order, quantize_block, Scale};
use super::ZIGZAG;

/// Rounds each coefficient on its own, or drops it if that hardly shows.
///
/// `first` is the number of the first coefficient that the block has in the file.
pub fn quantize_simply(coefficients: &Block, scale: &Scale, first: usize) -> Levels {
    in_file_order(&quantize_block(coefficients, scale), first)
}

/// Finds the levels with the best balance between errors and bits.
///
/// `lambda` says how much a bit counts.
pub fn quantize_best(
    coefficients: &Block,
    scale: &Scale,
    costs: &Costs,
    lambda: f32,
    block: BlockContext,
) -> Levels {
    let Scale { steps, weights, .. } = scale;
    let first = block.first();
    let context = usize::from(block.filled_neighbours);
    let mut best = Levels {
        levels: [0; 16],
        end: first,
    };
    // Going up from far below the middle between two levels is never worth it.
    let may_go_up = |rest: i32, step: i32| 3 * rest > step;
    let last = (first..16).rfind(|&at| {
        let size = i32::from(coefficients[ZIGZAG[at]]).abs();
        may_go_up(size, steps[usize::from(at > 0)])
    });
    let Some(last) = last else {
        return best;
    };

    // The score of the best way so far to code the coefficients up to some place, for each context
    // there. Scores are relative to a block of zeros, so coefficients after the end count nothing.
    let mut scores = [f32::INFINITY; 3];
    scores[context] = 0.0;
    // For each place and context after it: the size of the level there and the context before it.
    let mut steps_back = [[(0u16, 0u8); 3]; 16];
    let mut place = costs.place(block.block_type, first);
    let mut best_score = lambda * place.end(context);
    let mut best_context = 0;
    for at in first..=last {
        let step = steps[usize::from(at > 0)];
        let size = i32::from(coefficients[ZIGZAG[at]]).abs();
        let weight = weights[ZIGZAG[at]];
        let error_of_zero = (size * size) as f32;
        // The best score with this level, and the context before it.
        let try_level = |level: i32| {
            let error = (size - level * step) as f32;
            let change = weight * (error * error - error_of_zero);
            let token = costs.level(level as usize);
            let bits = place.token(token.token, at == first);
            let mut best = (f32::INFINITY, 0);
            for context in 0..3 {
                let bits = bits[context] + token.extra;
                let score = scores[context] + change + lambda * bits;
                if score < best.0 {
                    best = (score, context as u8);
                }
            }
            best
        };
        let mut next = [f32::INFINITY; 3];
        let (score, before) = try_level(0);
        next[0] = score;
        steps_back[at][0] = (0, before);

        let lower = if size < step {
            0
        } else {
            (size / step).min(MAX_LEVEL)
        };
        let highest = if may_go_up(size - lower * step, step) {
            (lower + 1).min(MAX_LEVEL)
        } else {
            lower
        };
        for level in lower.max(1)..=highest {
            let (score, before) = try_level(level);
            let context = level.min(2) as usize;
            if score < next[context] {
                next[context] = score;
                steps_back[at][context] = (level as u16, before);
            }
        }

        scores = next;
        place = costs.place(block.block_type, at + 1);
        for (context, score) in scores.iter().enumerate().skip(1) {
            let score = score + lambda * place.end(context);
            if score < best_score {
                (best_score, best_context) = (score, context);
                best.end = at + 1;
            }
        }
    }

    for at in (first..best.end).rev() {
        let (size, before) = steps_back[at][best_context];
        let is_negative = coefficients[ZIGZAG[at]] < 0;
        best.levels[at] = if is_negative {
            -(size as i16)
        } else {
            size as i16
        };
        best_context = before.into();
    }
    best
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
        let scale = Scale::new(STEPS, [1.0; 16], lambda);
        for i in 0..500 {
            let coefficients: Block =
                std::array::from_fn(|place| ((i * 7919 + place * 104_729) % 401) as i16 - 200);
            for levels in [
                quantize_simply(&coefficients, &scale, 0),
                quantize_best(&coefficients, &scale, &costs, lambda, block),
            ] {
                for (at, level) in levels.levels.into_iter().enumerate() {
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
