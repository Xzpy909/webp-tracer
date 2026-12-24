//! The reversible transforms that make the pixels cheaper to code.

use crate::histogram::{entropy_bits, n_log_n};
use crate::pixel::{alpha, average, blue, distance, green, map3, red, sub, OPAQUE_BLACK};

// The numbers that stand for the transforms in the file.
pub const PREDICTOR_TRANSFORM: u32 = 0;
pub const COLOR_TRANSFORM: u32 = 1;
pub const SUBTRACT_GREEN_TRANSFORM: u32 = 2;
pub const PALETTE_TRANSFORM: u32 = 3;

/// Subtracts the green value from red and blue.
pub fn subtract_green(pixels: &mut [u32]) {
    for p in pixels {
        let g = green(*p) as u32;
        *p = sub(*p, g << 16 | g);
    }
}

/// One number per square tile, stored as a small image.
#[derive(Clone)]
pub struct TileMap {
    pub tile_bits: u32,
    pub width: usize,
    pub values: Vec<u32>,
}

/// Counts of the four channels of the residuals.
type Channels = [[u32; 256]; 4];

/// The bits for a tile's residuals, judged by the tile alone and with all the tiles before it.
struct TileCost {
    counts: Box<Channels>,
    touched: Vec<(u8, u8)>,
}

impl TileCost {
    fn new() -> Self {
        TileCost {
            counts: Box::new([[0; 256]; 4]),
            touched: Vec::new(),
        }
    }

    #[inline]
    fn add(&mut self, residual: u32) {
        for (channel, value) in residual.to_le_bytes().into_iter().enumerate() {
            let count = &mut self.counts[channel][usize::from(value)];
            if *count == 0 {
                self.touched.push((channel as u8, value));
            }
            *count += 1;
        }
    }

    /// Returns the cost, up to a constant that is the same for every choice, and starts over.
    fn finish(&mut self, so_far: &Channels) -> f64 {
        let mut cost = 0.0;
        for (channel, value) in self.touched.drain(..) {
            let count = &mut self.counts[usize::from(channel)][usize::from(value)];
            let before = so_far[usize::from(channel)][usize::from(value)];
            cost -= n_log_n(*count) + n_log_n(before + *count) - n_log_n(before);
            *count = 0;
        }
        cost
    }
}

const PREDICTORS: u32 = 14;

/// Predicts a pixel from its neighbours: left, top, top right and top left.
#[inline(always)]
pub fn predict(mode: u32, l: u32, t: u32, tr: u32, tl: u32) -> u32 {
    match mode {
        0 => OPAQUE_BLACK,
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => average(average(l, tr), t),
        6 => average(l, tl),
        7 => average(l, t),
        8 => average(tl, t),
        9 => average(t, tr),
        10 => average(average(l, tl), average(t, tr)),
        // The gradient l + t - tl is as far from l as t is from tl, and the other way round.
        11 if distance(t, tl) < distance(l, tl) => l,
        11 => t,
        12 => map3(l, t, tl, |l, t, tl| l + t - tl),
        _ => map3(average(l, t), tl, 0, |a, b, _| a + (a - b) / 2),
    }
}

/// Calls `f` with the position and residual of each pixel in part of a row.
#[inline]
fn residuals(
    pixels: &[u32],
    width: usize,
    y: usize,
    columns: std::ops::Range<usize>,
    mode: u32,
    mut f: impl FnMut(usize, u32),
) {
    let row = y * width;
    let mut start = columns.start;
    if start == 0 {
        // The first column is always predicted from above.
        let above = if y == 0 {
            OPAQUE_BLACK
        } else {
            pixels[row - width]
        };
        f(row, sub(pixels[row], above));
        start = 1;
    }
    if start >= columns.end {
        return;
    }
    let current = &pixels[row + start - 1..row + columns.end];
    if y == 0 {
        for (i, pair) in current.windows(2).enumerate() {
            f(row + start + i, sub(pair[1], pair[0]));
        }
        return;
    }
    // In the last column, the top right neighbour is the first pixel of the current row.
    let above = &pixels[row - width + start - 1..row - width + columns.end + 1];
    for (i, (c, a)) in current.windows(2).zip(above.windows(3)).enumerate() {
        let predicted = predict(mode, c[0], a[1], a[2], a[0]);
        f(row + start + i, sub(c[1], predicted));
    }
}

/// Picks a predictor for each tile, and replaces the pixels with what is left to code.
pub fn predict_spatially(
    pixels: &mut [u32],
    width: usize,
    tile_bits: u32,
    modes: &[u32],
) -> TileMap {
    debug_assert!(modes.iter().all(|&m| m < PREDICTORS));
    let tile = 1usize << tile_bits;
    let tiles_wide = width.div_ceil(tile);
    let mut values: Vec<u32> = Vec::new();
    let mut so_far: Box<Channels> = Box::new([[0; 256]; 4]);
    let mut tile_cost = TileCost::new();
    // A small preference for the mode of a neighbouring tile keeps the map cheap.
    const SAME_MODE_BONUS: f64 = 6.0;

    // The original pixels of a row of tiles, after the last row of the tiles above them.
    let mut original: Vec<u32> = Vec::new();
    for (row, changed) in pixels.chunks_mut(width * tile).enumerate() {
        original.drain(..original.len().saturating_sub(width));
        let rows_above = original.len() / width;
        original.extend_from_slice(changed);
        let rows = rows_above..original.len() / width;
        for left in (0..width).step_by(tile) {
            let columns = left..(left + tile).min(width);
            let index = values.len();
            let neighbours = [
                (left > 0).then(|| values[index - 1]),
                (row > 0).then(|| values[index - tiles_wide]),
            ];
            let mut best = (f64::INFINITY, modes[0]);
            for &mode in modes {
                for y in rows.clone() {
                    residuals(&original, width, y, columns.clone(), mode, |_, r| {
                        tile_cost.add(r)
                    });
                }
                let mut cost = tile_cost.finish(&so_far);
                if neighbours.contains(&Some(mode << 8 | OPAQUE_BLACK)) {
                    cost -= SAME_MODE_BONUS;
                }
                if cost < best.0 {
                    best = (cost, mode);
                }
            }
            for y in rows.clone() {
                residuals(&original, width, y, columns.clone(), best.1, |at, r| {
                    changed[at - rows_above * width] = r;
                    for (channel, value) in r.to_le_bytes().into_iter().enumerate() {
                        so_far[channel][usize::from(value)] += 1;
                    }
                });
            }
            values.push(best.1 << 8 | OPAQUE_BLACK);
        }
    }
    TileMap {
        tile_bits,
        width: tiles_wide,
        values,
    }
}

/// The part of a channel that is explained by another one, for a signed multiplier.
#[inline]
pub fn color_delta(multiplier: i8, value: u8) -> u8 {
    ((i32::from(multiplier) * i32::from(value as i8)) >> 5) as u8
}

/// The bits for one channel of a tile, comparable between multipliers.
fn channel_cost(values: impl Iterator<Item = u8>, so_far: &[u32; 256]) -> f64 {
    let mut counts = [0; 256];
    values.for_each(|v| counts[usize::from(v)] += 1);
    let with_others: f64 = counts
        .iter()
        .zip(so_far)
        .filter(|(&c, _)| c > 0)
        .map(|(&c, &before)| n_log_n(before) - n_log_n(before + c))
        .sum();
    entropy_bits(&counts) + with_others
}

/// Tries smaller and smaller steps away from zero, keeping those that lower the cost.
fn search_multipliers<const N: usize>(cost: impl Fn([i8; N]) -> f64) -> [i8; N] {
    let mut best = [0i8; N];
    // A tile without any multipliers is cheaper to describe.
    const BONUS_FOR_ZERO: f64 = 4.0;
    let mut best_cost = cost(best) - BONUS_FOR_ZERO;
    for step in [16i8, 8, 4, 2, 1] {
        for i in 0..N {
            let center = best[i];
            for value in [center.saturating_sub(step), center.saturating_add(step)] {
                let mut trial = best;
                trial[i] = value;
                let trial_cost = cost(trial);
                if trial_cost < best_cost {
                    best_cost = trial_cost;
                    best = trial;
                }
            }
        }
    }
    best
}

/// Subtracts what green tells about red, and what green and red tell about blue.
///
/// Returns `None` when no tile gains from it.
pub fn decorrelate_colors(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    tile_bits: u32,
) -> Option<TileMap> {
    let tile = 1usize << tile_bits;
    let mut values = Vec::new();
    let mut red_so_far = [0u32; 256];
    let mut blue_so_far = [0u32; 256];
    let mut block: Vec<[u8; 3]> = Vec::with_capacity(tile * tile);

    for top in (0..height).step_by(tile) {
        for left in (0..width).step_by(tile) {
            let right = (left + tile).min(width);
            let rows = (top..(top + tile).min(height)).map(|y| y * width + left..y * width + right);
            block.clear();
            for row in rows.clone() {
                block.extend(
                    pixels[row]
                        .iter()
                        .map(|&p| [red(p) as u8, green(p) as u8, blue(p) as u8]),
                );
            }
            let new_red =
                |[r, g, _]: [u8; 3], green_to_red| r.wrapping_sub(color_delta(green_to_red, g));
            let new_blue = |[r, g, b]: [u8; 3], [green_to_blue, red_to_blue]: [i8; 2]| {
                b.wrapping_sub(color_delta(green_to_blue, g))
                    .wrapping_sub(color_delta(red_to_blue, r))
            };
            let gray = block.iter().all(|&[r, _, b]| r == 0 && b == 0);
            let (mut to_red, mut to_blue) = ([0], [0, 0]);
            if !gray {
                to_red = search_multipliers(|[m]| {
                    channel_cost(block.iter().map(|&p| new_red(p, m)), &red_so_far)
                });
                to_blue = search_multipliers(|m| {
                    channel_cost(block.iter().map(|&p| new_blue(p, m)), &blue_so_far)
                });
            }

            for p in rows.flat_map(|row| row.into_iter()) {
                let color = pixels[p];
                let channels = [red(color) as u8, green(color) as u8, blue(color) as u8];
                let (r, b) = (new_red(channels, to_red[0]), new_blue(channels, to_blue));
                red_so_far[usize::from(r)] += 1;
                blue_so_far[usize::from(b)] += 1;
                pixels[p] = u32::from_be_bytes([alpha(color) as u8, r, channels[1], b]);
            }
            let [green_to_blue, red_to_blue] = to_blue.map(|m| m as u8);
            values.push(u32::from_be_bytes([
                255,
                red_to_blue,
                green_to_blue,
                to_red[0] as u8,
            ]));
        }
    }
    values.iter().any(|&v| v != OPAQUE_BLACK).then(|| TileMap {
        tile_bits,
        width: width.div_ceil(tile),
        values,
    })
}
