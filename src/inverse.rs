//! Undoing the transforms, to get the pixels of the image back.

use crate::palette::packing_bits;
use crate::pixel::{add, green, Wide, OPAQUE_BLACK};
use crate::transform::{predict, predict_wide, TileMap};

/// Adds the green value back to red and blue.
pub fn add_green(pixels: &mut [u32]) {
    for p in pixels {
        let g = green(*p) as u32;
        *p = add(*p, g << 16 | g);
    }
}

/// Splits row `y` into its tiles: the range of columns and the map value of each.
fn tiles(
    map: &TileMap,
    width: usize,
    y: usize,
) -> impl Iterator<Item = (std::ops::Range<usize>, u32)> + '_ {
    let row = (y >> map.tile_bits) * map.width;
    let tile = 1 << map.tile_bits;
    map.values[row..row + map.width]
        .iter()
        .zip((0..width).step_by(tile))
        .map(move |(&value, start)| (start..(start + tile).min(width), value))
}

/// Adds the predictions back to the residuals.
pub fn add_predictions(pixels: &mut [u32], width: usize, map: &TileMap) {
    // The first pixel is predicted as black, and the rest of its row from the left.
    let mut left = OPAQUE_BLACK;
    for p in &mut pixels[..width] {
        left = add(*p, left);
        *p = left;
    }
    for y in 1..pixels.len() / width {
        let (done, rest) = pixels.split_at_mut(y * width);
        let above = &done[(y - 1) * width..];
        let row = &mut rest[..width];
        // The first column is predicted from above.
        row[0] = add(row[0], above[0]);
        for (columns, value) in tiles(map, width, y) {
            let start = columns.start.max(1);
            // The last column takes the first pixel of its own row as its top right one.
            let inner_end = columns.end.min(width - 1).max(start);
            add_span(row, above, start..inner_end, value >> 8 & 0xf);
            if columns.end == width && width > 1 {
                let x = width - 1;
                let mode = value >> 8 & 0xf;
                let predicted = predict(mode, row[x - 1], above[x], row[0], above[x - 1]);
                row[x] = add(row[x], predicted);
            }
        }
    }
}

/// Handles columns that have a pixel on every side in the row above.
fn add_span(row: &mut [u32], above: &[u32], columns: std::ops::Range<usize>, mode: u32) {
    // Naming the mode here lets the compiler make a separate loop for each one.
    macro_rules! with_constant_mode {
        ($($constant:literal)*) => {
            match mode {
                $($constant => add_span_with(row, above, columns, |l, t, tr, tl| {
                    predict($constant, l, t, tr, tl)
                }),)*
                11 => add_span_wide(row, above, columns, |l, t, tl| predict_wide(11, l, t, tl)),
                12 => add_span_wide(row, above, columns, |l, t, tl| predict_wide(12, l, t, tl)),
                13 => add_span_wide(row, above, columns, |l, t, tl| predict_wide(13, l, t, tl)),
                // The two unused modes predict black, as they do in libwebp.
                _ => add_span_with(row, above, columns, |_, _, _, _| OPAQUE_BLACK),
            }
        };
    }
    with_constant_mode!(0 1 2 3 4 5 6 7 8 9 10);
}

#[inline(always)]
fn add_span_with(
    row: &mut [u32],
    above: &[u32],
    columns: std::ops::Range<usize>,
    predict: impl Fn(u32, u32, u32, u32) -> u32,
) {
    if columns.is_empty() {
        return;
    }
    let mut left = row[columns.start - 1];
    let above = &above[columns.start - 1..columns.end + 1];
    for (p, a) in row[columns].iter_mut().zip(above.windows(3)) {
        left = add(*p, predict(left, a[1], a[2], a[0]));
        *p = left;
    }
}

/// Like [`add_span_with`], but keeps the pixels unpacked from one to the next.
#[inline(always)]
fn add_span_wide(
    row: &mut [u32],
    above: &[u32],
    columns: std::ops::Range<usize>,
    predict: impl Fn(Wide, Wide, Wide) -> Wide,
) {
    if columns.is_empty() {
        return;
    }
    let mut left = Wide::new(row[columns.start - 1]);
    let mut top_left = Wide::new(above[columns.start - 1]);
    let above = &above[columns.clone()];
    for (p, &a) in row[columns].iter_mut().zip(above) {
        let top = Wide::new(a);
        left = Wide::new(*p).add(predict(left, top, top_left));
        *p = left.pack();
        top_left = top;
    }
}

/// Adds back what green told about red, and what green and red told about blue.
pub fn correlate_colors(pixels: &mut [u32], width: usize, map: &TileMap) {
    for (y, row) in pixels.chunks_exact_mut(width).enumerate() {
        for (columns, value) in tiles(map, width, y) {
            let multipliers = value.to_be_bytes().map(|m| m as i8);
            let mut parts = row[columns].chunks_exact_mut(CORRELATED_AT_ONCE);
            for part in &mut parts {
                if let Ok(part) = part.try_into() {
                    correlate(part, multipliers);
                }
            }
            let rest = parts.into_remainder();
            let mut part = [0; CORRELATED_AT_ONCE];
            part[..rest.len()].copy_from_slice(rest);
            correlate(&mut part, multipliers);
            rest.copy_from_slice(&part[..rest.len()]);
        }
    }
}

const CORRELATED_AT_ONCE: usize = 8;

/// Not inlined, because the compiler finds better vector instructions for it on its own.
#[inline(never)]
fn correlate(pixels: &mut [u32; CORRELATED_AT_ONCE], multipliers: [i8; 4]) {
    let [_, red_to_blue, green_to_blue, green_to_red] = multipliers.map(i32::from);
    // Taking the values from the top byte of a number keeps their sign.
    let delta = |multiplier: i32, value: u32| ((multiplier * (value as i32 >> 24)) >> 5) as u32;
    for p in pixels {
        let green = *p << 16;
        let red = (*p >> 16).wrapping_add(delta(green_to_red, green)) & 0xff;
        let blue = p
            .wrapping_add(delta(green_to_blue, green))
            .wrapping_add(delta(red_to_blue, red << 24));
        *p = *p & 0xff00_ff00 | red << 16 | blue & 0xff;
    }
}

/// Replaces palette indices, which may be packed, with their colors.
pub fn look_up_colors(packed: &[u32], width: usize, palette: &[u32]) -> Vec<u32> {
    // An index outside the palette stands for transparent black.
    let mut colors = [0; 256];
    colors[..palette.len()].copy_from_slice(palette);
    let packing = packing_bits(palette.len());
    let index_bits = 8 >> packing;
    let mask = (1 << index_bits) - 1;
    let packed_width = width.div_ceil(1 << packing);
    let mut output = vec![0; packed.len() / packed_width * width];
    let rows = output.chunks_exact_mut(width);
    for (out, row) in rows.zip(packed.chunks_exact(packed_width)) {
        if packing == 0 {
            for (out, &p) in out.iter_mut().zip(row) {
                *out = colors[green(p)];
            }
            continue;
        }
        for (out, &p) in out.chunks_mut(1 << packing).zip(row) {
            let mut indices = green(p);
            for out in out {
                *out = colors[indices & mask];
                indices >>= index_bits;
            }
        }
    }
    output
}
