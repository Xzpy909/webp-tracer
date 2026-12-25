//! Working on several blocks at once.
//!
//! The functions here are not inlined and take arrays of a fixed size. This way, the compiler finds
//! vector instructions for them.

use super::costs::{Levels, MAX_LEVEL};
use super::dct::{Block, COS, SIN};
use super::ZIGZAG;

/// Mixes the first half of the lines with the second half, one value from each in turn.
///
/// Seen as one long list, this turns the highest bit of the place of a value into the lowest one.
/// So, doing it four times turns 16 rows of `L` values into `L` columns, and as many times as 2
/// has to be doubled for `L` turns them back.
#[inline(never)]
pub fn interleave<const L: usize>(lines: &[[u8; 16]; L]) -> [[u8; 16]; L] {
    let mut mixed = [[0; 16]; L];
    let (first, second) = lines.split_at(L / 2);
    for (to, (a, b)) in mixed.chunks_exact_mut(2).zip(first.iter().zip(second)) {
        for i in 0..8 {
            to[0][2 * i] = a[i];
            to[0][2 * i + 1] = b[i];
            to[1][2 * i] = a[8 + i];
            to[1][2 * i + 1] = b[8 + i];
        }
    }
    mixed
}

/// How many blocks to transform at once.
pub const LANES: usize = 8;

/// The pixels of a block, row by row.
pub type Pixels = [u8; 16];

/// The coefficients of several blocks: first number 0 of each of them, then number 1 and so on.
pub type Batch = [[i16; LANES]; 16];

/// Takes one of the blocks out of a batch.
#[inline]
pub fn block_of(batch: &Batch, lane: usize) -> Block {
    batch.map(|values| values[lane])
}

/// The coefficients of what each prediction leaves of its source.
pub fn transform_differences(source: &[Pixels; LANES], predicted: &[Pixels; LANES]) -> Batch {
    let turn = |blocks| interleave(&interleave(&interleave(blocks)));
    transform_columns(&transform_rows(&turn(source), &turn(predicted)))
}

/// The first half of `super::dct::forward_dct`, for pixels in the order of a [`Batch`].
#[inline(never)]
fn transform_rows(source: &[Pixels; LANES], predicted: &[Pixels; LANES]) -> [[i32; LANES]; 16] {
    let mut differences = [[0i16; LANES]; 16];
    let pixels = source.as_flattened().iter().zip(predicted.as_flattened());
    for (difference, (&a, &b)) in differences.as_flattened_mut().iter_mut().zip(pixels) {
        *difference = i16::from(a) - i16::from(b);
    }
    let mut output = [[0; LANES]; 16];
    for (row, out) in differences.chunks_exact(4).zip(output.chunks_exact_mut(4)) {
        for i in 0..LANES {
            let (outer, inner) = (row[0][i] + row[3][i], row[1][i] + row[2][i]);
            let outer_difference = i32::from(row[0][i] - row[3][i]);
            let inner_difference = i32::from(row[1][i] - row[2][i]);
            out[0][i] = i32::from(outer + inner) << 6;
            out[1][i] = (outer_difference * COS + inner_difference * SIN + 32) >> 6;
            out[2][i] = i32::from(outer - inner) << 6;
            out[3][i] = (outer_difference * SIN - inner_difference * COS + 32) >> 6;
        }
    }
    output
}

/// The second half of `super::dct::forward_dct`.
#[inline(never)]
fn transform_columns(rows: &[[i32; LANES]; 16]) -> Batch {
    let mut output = [[0; LANES]; 16];
    let round = |x: i32| ((x + (1 << 18)) >> 19) as i16;
    for x in 0..4 {
        for i in 0..LANES {
            let [a, b, c, d] = [rows[x][i], rows[4 + x][i], rows[8 + x][i], rows[12 + x][i]];
            let (outer, inner) = (a + d, b + c);
            let (outer_difference, inner_difference) = (a - d, b - c);
            output[x][i] = round((outer + inner) << 12);
            output[4 + x][i] = round(outer_difference * COS + inner_difference * SIN);
            output[8 + x][i] = round((outer - inner) << 12);
            output[12 + x][i] = round(outer_difference * SIN - inner_difference * COS);
        }
    }
    output
}

/// Puts levels in the order of the file, for a block that starts with number `first` there.
#[inline]
pub fn in_file_order(levels: &Block, first: usize) -> Levels {
    let mut ordered = Levels {
        levels: [0; 16],
        end: first,
    };
    if *levels == [0; 16] {
        return ordered;
    }
    for at in first..16 {
        let level = levels[ZIGZAG[at]];
        ordered.levels[at] = level;
        if level != 0 {
            ordered.end = at + 1;
        }
    }
    ordered
}

/// How to turn the coefficients of a block into levels, and how much errors in them matter.
pub struct Scale {
    /// The step sizes of the first and the other coefficients, from 4 to 440.
    pub steps: [i32; 2],
    /// How much a squared error in each coefficient counts.
    pub weights: [f32; 16],
    /// How large a coefficient has to be to be worth its bits, if each is judged on its own.
    smallest: [i16; 16],
}

impl Scale {
    /// `lambda` says how much a bit counts.
    pub fn new(steps: [i32; 2], weights: [f32; 16], lambda: f32) -> Self {
        // About as many bits as it takes to write a coefficient that is not zero.
        let price = 3.0 * lambda;
        Scale {
            steps,
            weights,
            smallest: smallest_sizes(steps, &weights, price),
        }
    }
}

/// Finds the smallest sizes of coefficients for which having them is worth the price.
#[inline(never)]
fn smallest_sizes(steps: [i32; 2], weights: &[f32; 16], price: f32) -> [i16; 16] {
    let mut all_steps = [steps[1] as f32; 16];
    all_steps[0] = steps[0] as f32;
    let mut smallest = [0; 16];
    for i in 0..16 {
        let (step, weight) = (all_steps[i], weights[i]);
        // How much smaller the squared error gets, against the price.
        let is_too_small =
            |size: f32| f32::from(u8::from(weight * (step * (2.0 * size - step)) <= price));
        let guess = 0.5 * (price / (weight * step) + step);
        // The result is off by less than one, and nothing is larger than the limit.
        let start = floor(guess.min(32_000.0)) - 1.0;
        let size =
            start + is_too_small(start) + is_too_small(start + 1.0) + is_too_small(start + 2.0);
        smallest[i] = low_bits(size);
    }
    smallest
}

/// There are no vector instructions for turning a number into an integer like Rust does, but
/// adding this moves its whole part to the lowest bits.
const LARGE: f32 = 8_388_608.0;

/// Rounds down a number that is not negative and far smaller than [`LARGE`].
#[inline(always)]
fn floor(x: f32) -> f32 {
    let nearest = (x + LARGE) - LARGE;
    nearest - f32::from(u8::from(nearest > x))
}

#[inline(always)]
fn low_bits(x: f32) -> i16 {
    (x + LARGE).to_bits() as i16
}

/// A step size with what it takes to divide by it.
#[derive(Clone, Copy)]
struct Divisor {
    step: u16,
    /// 65536 divided by the step, rounded up.
    inverse: u16,
}

impl Divisor {
    #[inline(always)]
    fn new(step: i32) -> Self {
        Divisor {
            step: step as u16,
            inverse: (65536 / step + 1) as u16,
        }
    }

    /// Rounds a coefficient to a level, or drops it if it is too small. Also gives the error.
    #[inline(always)]
    fn quantize(self, coefficient: i16, smallest: i16) -> (i16, i16) {
        let is_negative = coefficient >> 15;
        let size = (coefficient ^ is_negative) - is_negative;
        let sum = size as u16 + self.step / 2;
        let level = ((u32::from(sum) * u32::from(self.inverse)) >> 16) as u16;
        // This is either right or one too large.
        let is_too_large = level.wrapping_mul(self.step) > sum;
        let level = (level - u16::from(is_too_large)).min(MAX_LEVEL as u16) as i16;
        let level = if size >= smallest { level } else { 0 };
        let error = size.wrapping_sub(level.wrapping_mul(self.step as i16));
        ((level ^ is_negative) - is_negative, error)
    }
}

/// The levels of [`super::quantize::quantize_simply`], but not in the order of the file.
#[inline(never)]
pub fn quantize_block(coefficients: &Block, scale: &Scale) -> Block {
    let [first, others] = scale.steps.map(Divisor::new);
    let mut levels = [0; 16];
    for i in 0..16 {
        levels[i] = others.quantize(coefficients[i], scale.smallest[i]).0;
    }
    levels[0] = first.quantize(coefficients[0], scale.smallest[0]).0;
    levels
}

/// Blocks after [`quantize_batch`].
pub struct QuantizedBatch {
    levels: Batch,
    /// How visible the errors in each block are.
    pub errors: [f32; LANES],
}

impl QuantizedBatch {
    /// Takes out the levels of one block.
    #[inline]
    pub fn levels(&self, lane: usize, first: usize) -> Levels {
        in_file_order(&block_of(&self.levels, lane), first)
    }
}

/// Does the same as [`quantize_block`] for several blocks, and adds up their errors.
#[inline(never)]
pub fn quantize_batch(coefficients: &Batch, scale: &Scale) -> QuantizedBatch {
    let mut batch = QuantizedBatch {
        levels: [[0; LANES]; 16],
        errors: [0.0; LANES],
    };
    let divisors = scale.steps.map(Divisor::new);
    for at in 0..16 {
        let (smallest, weight) = (scale.smallest[at], scale.weights[at]);
        let divisor = divisors[usize::from(at > 0)];
        let mut errors = [0; LANES];
        for i in 0..LANES {
            (batch.levels[at][i], errors[i]) = divisor.quantize(coefficients[at][i], smallest);
        }
        for i in 0..LANES {
            let error = f32::from(errors[i]);
            batch.errors[i] += weight * error * error;
        }
    }
    batch
}

/// The sum of the squared differences between two blocks.
#[inline(never)]
pub fn squared_error(a: &Pixels, b: &Pixels) -> i32 {
    let mut sum = 0;
    for i in 0..16 {
        let difference = i16::from(a[i]) - i16::from(b[i]);
        sum += i32::from(difference) * i32::from(difference);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::super::dct::forward_dct;
    use super::*;

    #[test]
    fn levels_are_the_closest_multiples() {
        for step in 4..=440 {
            let divisor = Divisor::new(step);
            for coefficient in -i16::MAX..=i16::MAX {
                let size = i32::from(coefficient).abs();
                let level = ((size + step / 2) / step).min(MAX_LEVEL);
                let expected = (
                    (level * i32::from(coefficient.signum())) as i16,
                    (size - level * step) as i16,
                );
                let found = divisor.quantize(coefficient, 0);
                assert_eq!(found, expected, "{coefficient} in steps of {step}");
            }
        }
    }

    #[test]
    fn coefficients_are_dropped_below_the_right_size() {
        for step in 4..=440 {
            for (i, price) in [0.0, 0.3, 7.0, 100.0, 3000.0, 1e5].into_iter().enumerate() {
                let weights: [f32; 16] = std::array::from_fn(|k| 0.02 + (k * k + i) as f32 / 77.0);
                let found = smallest_sizes([step; 2], &weights, price);
                for (weight, found) in weights.into_iter().zip(found) {
                    let is_worth_it = |size: i32| {
                        let gain = step * (2 * size - step);
                        weight * gain as f32 > price
                    };
                    let found = i32::from(found);
                    assert!(
                        is_worth_it(found) || found >= 32_000,
                        "{step} {price} {weight}"
                    );
                    assert!(!is_worth_it(found - 1), "{step} {price} {weight}");
                }
            }
        }
    }

    #[test]
    fn several_blocks_are_transformed_like_one() {
        let mut noise = 1u32;
        let mut pixels = || {
            std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (noise >> 24) as u8
                })
            })
        };
        for _ in 0..1000 {
            let (source, predicted) = (pixels(), pixels());
            let batch = transform_differences(&source, &predicted);
            for lane in 0..LANES {
                let difference =
                    |i: usize| i16::from(source[lane][i]) - i16::from(predicted[lane][i]);
                let expected = forward_dct(&std::array::from_fn(difference));
                assert_eq!(block_of(&batch, lane), expected);
            }
        }
    }
}
