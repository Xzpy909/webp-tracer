//! The reversible transforms that make the pixels cheaper to code.

use crate::histogram::{entropy_bits, n_log_n};
use crate::pixel::{average, green, sub, Wide, OPAQUE_BLACK};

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

/// One number for each value of each of the four channels of a pixel.
type PerValue<T> = [T; 4 * 256];

/// Where the values of a pixel's channels are in a [`PerValue`].
#[inline(always)]
fn places(pixel: u32) -> [usize; 4] {
    let [blue, green, red, alpha] = pixel.to_le_bytes().map(usize::from);
    [blue, 256 + green, 512 + red, 768 + alpha]
}

/// Counts of the residuals of all the tiles so far.
struct SoFar {
    counts: Box<PerValue<u32>>,
    /// `n_log_n` of the counts.
    logs: Box<PerValue<f64>>,
}

impl SoFar {
    fn new() -> Self {
        SoFar {
            counts: Box::new([0; 4 * 256]),
            logs: Box::new([0.0; 4 * 256]),
        }
    }

    fn add(&mut self, residuals: &[u32]) {
        for &residual in residuals {
            for place in places(residual) {
                self.counts[place] += 1;
            }
        }
        for (log, &count) in self.logs.iter_mut().zip(self.counts.iter()) {
            *log = n_log_n(count);
        }
    }
}

/// Finds the bits for a tile's residuals, judged by the tile alone and with all the tiles
/// before it.
struct TileCost {
    counts: Box<PerValue<u32>>,
    /// The places of the values that the tile has, at the start of the list.
    used: Box<PerValue<u16>>,
}

impl TileCost {
    fn new() -> Self {
        TileCost {
            counts: Box::new([0; 4 * 256]),
            used: Box::new([0; 4 * 256]),
        }
    }

    /// Returns the cost, up to a constant that is the same for every choice.
    fn of(&mut self, residuals: &[u32], so_far: &SoFar) -> f64 {
        let mut used = 0;
        for &residual in residuals {
            for place in places(residual) {
                let count = &mut self.counts[place];
                // Written every time, because a branch would be hard to guess.
                self.used[used % (4 * 256)] = place as u16;
                used += usize::from(*count == 0);
                *count += 1;
            }
        }
        let mut cost = 0.0;
        for &place in &self.used[..used] {
            let place = usize::from(place) % (4 * 256);
            let count = std::mem::take(&mut self.counts[place]);
            let with_others = n_log_n(so_far.counts[place] + count);
            cost -= n_log_n(count) + with_others - so_far.logs[place];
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
        _ => predict_wide(mode, Wide::new(l), Wide::new(t), Wide::new(tl)).pack(),
    }
}

/// Does the same as [`predict`] for the modes from 11 on, which have no use for the top right.
#[inline(always)]
pub fn predict_wide(mode: u32, l: Wide, t: Wide, tl: Wide) -> Wide {
    match mode {
        // The gradient l + t - tl is as far from l as t is from tl, and the other way round.
        11 => l.if_or(t.distance(tl) < l.distance(tl), t),
        12 => l.gradient(t, tl),
        _ => l.average(t).half_gradient(tl),
    }
}

/// Appends the residuals of part of a row.
fn push_residuals(
    pixels: &[u32],
    width: usize,
    y: usize,
    columns: std::ops::Range<usize>,
    mode: u32,
    out: &mut Vec<u32>,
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
        out.push(sub(pixels[row], above));
        start = 1;
    }
    if start >= columns.end {
        return;
    }
    let current = &pixels[row + start - 1..row + columns.end];
    let done = out.len();
    out.resize(done + columns.end - start, 0);
    let out = &mut out[done..];
    if y == 0 {
        for (out, pair) in out.iter_mut().zip(current.windows(2)) {
            *out = sub(pair[1], pair[0]);
        }
        return;
    }
    // In the last column, the top right neighbour is the first pixel of the current row.
    let above = &pixels[row - width + start - 1..row - width + columns.end + 1];
    // One loop for every mode, so that the compiler can work on several pixels at once.
    macro_rules! loops {
        ($($mode:literal)*) => {
            match mode {
                $($mode => subtract_predictions::<$mode>(current, above, out),)*
                _ => {}
            }
        };
    }
    loops!(0 1 2 3 4 5 6 7 8 9 10 11 12 13)
}

/// Predicts all pixels of `current` but the first one, which has the first of `above` over it.
#[inline(never)]
fn subtract_predictions<const MODE: u32>(current: &[u32], above: &[u32], out: &mut [u32]) {
    let n = out.len();
    let (left, now) = (&current[..n], &current[1..][..n]);
    let (top_left, top, top_right) = (&above[..n], &above[1..][..n], &above[2..][..n]);
    for i in 0..n {
        let predicted = predict(MODE, left[i], top[i], top_right[i], top_left[i]);
        out[i] = sub(now[i], predicted);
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
    let mut so_far = SoFar::new();
    let mut residuals = Vec::new();
    let mut best_residuals = Vec::new();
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
                residuals.clear();
                for y in rows.clone() {
                    push_residuals(&original, width, y, columns.clone(), mode, &mut residuals);
                }
                let mut cost = tile_cost.of(&residuals, &so_far);
                if neighbours.contains(&Some(mode << 8 | OPAQUE_BLACK)) {
                    cost -= SAME_MODE_BONUS;
                }
                if cost < best.0 {
                    best = (cost, mode);
                    std::mem::swap(&mut residuals, &mut best_residuals);
                }
            }
            so_far.add(&best_residuals);
            let new_rows = best_residuals.chunks_exact(columns.len());
            for (changed, new) in changed.chunks_mut(width).zip(new_rows) {
                changed[columns.clone()].copy_from_slice(new);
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

/// Subtracts from each value what others explain of it.
fn subtract_deltas(values: &mut [u8], multiplier: i8, others: &[u8]) {
    for (value, &other) in values.iter_mut().zip(others) {
        let delta = (i16::from(multiplier) * i16::from(other as i8)) >> 5;
        *value = value.wrapping_sub(delta as u8);
    }
}

/// How often each value is there.
fn count_values(values: &[u8]) -> [u32; 256] {
    // The same count twice in a row makes the processor wait, so there are four of each.
    let mut parts = [[0; 256]; 4];
    let chunks = values.chunks_exact(4);
    for &value in chunks.remainder() {
        parts[0][usize::from(value)] += 1;
    }
    for chunk in chunks {
        for (part, &value) in parts.iter_mut().zip(chunk) {
            part[usize::from(value)] += 1;
        }
    }
    let [mut counts, others @ ..] = parts;
    for other in others {
        for (count, other) in counts.iter_mut().zip(other) {
            *count += other;
        }
    }
    counts
}

/// The bits for one channel of a tile, comparable between multipliers.
fn channel_cost(values: &[u8], so_far: &[u32; 256]) -> f64 {
    let counts = count_values(values);
    let with_others: f64 = counts
        .iter()
        .zip(so_far)
        .filter(|(&c, _)| c > 0)
        .map(|(&c, &before)| n_log_n(before) - n_log_n(before + c))
        .sum();
    entropy_bits(&counts) + with_others
}

/// Tries smaller and smaller steps away from zero, keeping those that lower the cost.
fn search_multipliers<const N: usize>(mut cost: impl FnMut([i8; N]) -> f64) -> [i8; N] {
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
    // The channels of the tile, and one of them after a change.
    let [mut reds, mut greens, mut blues, mut changed] =
        [0; 4].map(|_| Vec::<u8>::with_capacity(tile * tile));

    for top in (0..height).step_by(tile) {
        for left in (0..width).step_by(tile) {
            let right = (left + tile).min(width);
            let rows = (top..(top + tile).min(height)).map(|y| y * width + left..y * width + right);
            for (channel, shift) in [(&mut reds, 16), (&mut greens, 8), (&mut blues, 0)] {
                channel.clear();
                for row in rows.clone() {
                    channel.extend(pixels[row].iter().map(|&p| (p >> shift) as u8));
                }
            }
            let is_gray = reds.iter().chain(&blues).all(|&v| v == 0);
            let (mut to_red, mut to_blue) = ([0], [0, 0]);
            if !is_gray {
                to_red = search_multipliers(|[green_to_red]| {
                    changed.clone_from(&reds);
                    subtract_deltas(&mut changed, green_to_red, &greens);
                    channel_cost(&changed, &red_so_far)
                });
                to_blue = search_multipliers(|[green_to_blue, red_to_blue]| {
                    changed.clone_from(&blues);
                    subtract_deltas(&mut changed, green_to_blue, &greens);
                    subtract_deltas(&mut changed, red_to_blue, &reds);
                    channel_cost(&changed, &blue_so_far)
                });
            }

            subtract_deltas(&mut blues, to_blue[0], &greens);
            subtract_deltas(&mut blues, to_blue[1], &reds);
            subtract_deltas(&mut reds, to_red[0], &greens);
            let mut new = reds.iter().zip(&blues);
            for (p, (&r, &b)) in rows.flatten().zip(&mut new) {
                red_so_far[usize::from(r)] += 1;
                blue_so_far[usize::from(b)] += 1;
                pixels[p] = pixels[p] & 0xff00_ff00 | u32::from(r) << 16 | u32::from(b);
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
