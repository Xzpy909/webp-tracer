//! The transforms between pixels and coefficients.

use super::predict::{Workspace, STRIDE};

/// The coefficients or residuals of a 4x4 block, row by row.
pub type Block = [i16; 16];

/// Turns the coefficients of the second luma level into the first coefficient of each block.
pub fn inverse_wht(input: &Block) -> Block {
    let input = input.map(i32::from);
    let mut columns = [0; 16];
    for i in 0..4 {
        let outer = input[i] + input[12 + i];
        let inner = input[4 + i] + input[8 + i];
        let inner_difference = input[4 + i] - input[8 + i];
        let outer_difference = input[i] - input[12 + i];
        columns[i] = outer + inner;
        columns[4 + i] = outer_difference + inner_difference;
        columns[8 + i] = outer - inner;
        columns[12 + i] = outer_difference - inner_difference;
    }
    let mut output = [0; 16];
    for (row, out) in columns.chunks_exact(4).zip(output.chunks_exact_mut(4)) {
        let rounded = row[0] + 3;
        let outer = rounded + row[3];
        let inner = row[1] + row[2];
        let inner_difference = row[1] - row[2];
        let outer_difference = rounded - row[3];
        out[0] = ((outer + inner) >> 3) as i16;
        out[1] = ((outer_difference + inner_difference) >> 3) as i16;
        out[2] = ((outer - inner) >> 3) as i16;
        out[3] = ((outer_difference - inner_difference) >> 3) as i16;
    }
    output
}

/// Multiplies by the square root of 2 times the cosine of an eighth of a turn's half.
///
/// Damaged files can have coefficients that are too large for this and for [`times_sin`]. Their
/// pixels are meaningless anyway, so the products just wrap around.
#[inline]
fn times_cos(x: i32) -> i32 {
    (x.wrapping_mul(20091) >> 16) + x
}

/// Multiplies by the square root of 2 times the sine of the same angle.
#[inline]
fn times_sin(x: i32) -> i32 {
    x.wrapping_mul(35468) >> 16
}

#[inline]
fn butterfly(a: i32, b: i32, c: i32, d: i32) -> [i32; 4] {
    let (even, odd) = (a + c, a - c);
    let low = times_sin(b) - times_cos(d);
    let high = times_cos(b) + times_sin(d);
    [even + high, odd + low, odd - low, even - high]
}

/// Transforms the coefficients and adds them to the 4x4 pixels that start at `at`.
pub fn add_inverse_dct(coefficients: &Block, work: &mut Workspace, at: usize) {
    let mut columns = [[0; 4]; 4];
    // Column by column first.
    for (i, column) in columns.iter_mut().enumerate() {
        let [a, b, c, d] = [
            coefficients[i],
            coefficients[4 + i],
            coefficients[8 + i],
            coefficients[12 + i],
        ];
        *column = butterfly(a.into(), b.into(), c.into(), d.into());
    }
    for y in 0..4 {
        let [a, b, c, d] = [columns[0][y], columns[1][y], columns[2][y], columns[3][y]];
        let residuals = butterfly(a + 4, b, c, d);
        let row = &mut work[at + y * STRIDE..][..4];
        for x in 0..4 {
            row[x] = (i32::from(row[x]) + (residuals[x] >> 3)).clamp(0, 255) as u8;
        }
    }
}

/// The same as [`add_inverse_dct`], for a block that has only its first coefficient.
pub fn add_dc(coefficient: i16, work: &mut Workspace, at: usize) {
    let residual = (i32::from(coefficient) + 4) >> 3;
    for y in 0..4 {
        for p in &mut work[at + y * STRIDE..][..4] {
            *p = (i32::from(*p) + residual).clamp(0, 255) as u8;
        }
    }
}

/// The square root of 2 times the cosine and the sine of 22.5 degrees, in 1/4096.
pub const COS: i32 = 5352;
pub const SIN: i32 = 2217;

/// Transforms the differences of a 4x4 block to coefficients.
///
/// The encoder transforms several blocks at once, and this shows what the results have to be.
#[cfg(test)]
pub fn forward_dct(differences: &Block) -> Block {
    let transform = |[a, b, c, d]: [i32; 4]| {
        let (outer, inner) = (a + d, b + c);
        let (outer_difference, inner_difference) = (a - d, b - c);
        [
            (outer + inner) << 12,
            outer_difference * COS + inner_difference * SIN,
            (outer - inner) << 12,
            outer_difference * SIN - inner_difference * COS,
        ]
    };
    let mut rows = [[0; 4]; 4];
    for (row, input) in rows.iter_mut().zip(differences.chunks_exact(4)) {
        let input = [input[0], input[1], input[2], input[3]].map(i32::from);
        // Six fractional bits are enough to round only once in the end.
        *row = transform(input).map(|x| (x + 32) >> 6);
    }
    let mut output = [0; 16];
    for x in 0..4 {
        let column = transform([rows[0][x], rows[1][x], rows[2][x], rows[3][x]]);
        for (y, value) in column.into_iter().enumerate() {
            // The transform doubles the coefficients.
            output[4 * y + x] = ((value + (1 << 18)) >> 19) as i16;
        }
    }
    output
}

/// Transforms the first coefficients of the 16 luma blocks once more.
pub fn forward_wht(input: &Block) -> Block {
    let transform =
        |[a, b, c, d]: [i32; 4]| [a + b + c + d, a + b - c - d, a - b - c + d, a - b + c - d];
    let mut rows = [[0; 4]; 4];
    for (row, input) in rows.iter_mut().zip(input.chunks_exact(4)) {
        *row = transform([input[0], input[1], input[2], input[3]].map(i32::from));
    }
    let mut output = [0; 16];
    for x in 0..4 {
        let column = transform([rows[0][x], rows[1][x], rows[2][x], rows[3][x]]);
        for (y, value) in column.into_iter().enumerate() {
            output[4 * y + x] = ((value + 1) >> 1) as i16;
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise() -> impl Iterator<Item = i32> {
        std::iter::successors(Some(1u32), |x| {
            Some(x.wrapping_mul(1_664_525).wrapping_add(1_013))
        })
        .map(|x| (x >> 16) as i32)
    }

    #[test]
    fn dct_can_be_undone() {
        let mut noise = noise();
        for _ in 0..1000 {
            let differences: Block = std::array::from_fn(|_| (noise.next().unwrap() % 128) as i16);
            let mut pixels = [100; 17 * STRIDE];
            add_inverse_dct(&forward_dct(&differences), &mut pixels, 0);
            for (i, d) in differences.into_iter().enumerate() {
                let p = pixels[i / 4 * STRIDE + i % 4];
                assert!((i32::from(p) - 100 - i32::from(d)).abs() <= 1);
            }
        }
    }

    #[test]
    fn huge_coefficients_do_not_overflow() {
        for signs in 0..1 << 16 {
            let coefficients: Block = std::array::from_fn(|i| {
                if signs >> i & 1 == 0 {
                    i16::MIN
                } else {
                    i16::MAX
                }
            });
            add_inverse_dct(&coefficients, &mut [100; 17 * STRIDE], 0);
            inverse_wht(&coefficients);
        }
    }

    #[test]
    fn wht_can_be_undone() {
        let mut noise = noise();
        for _ in 0..1000 {
            let input: Block =
                std::array::from_fn(|_| (noise.next().unwrap() % 4000 - 2000) as i16);
            for (a, b) in inverse_wht(&forward_wht(&input)).iter().zip(input) {
                assert!((a - b).abs() <= 1);
            }
        }
    }
}
