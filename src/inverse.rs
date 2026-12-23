//! Undoing the transforms, to get the pixels of the image back.

use crate::palette::packing_bits;
use crate::pixel::{add, green, OPAQUE_BLACK};
use crate::transform::{color_delta, predict, TileMap};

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
                // The two unused modes predict black, as they do in libwebp.
                _ => add_span_with(row, above, columns, |_, _, _, _| OPAQUE_BLACK),
            }
        };
    }
    with_constant_mode!(0 1 2 3 4 5 6 7 8 9 10 11 12 13);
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

/// Adds back what green told about red, and what green and red told about blue.
pub fn correlate_colors(pixels: &mut [u32], width: usize, map: &TileMap) {
    for (y, row) in pixels.chunks_exact_mut(width).enumerate() {
        for (columns, value) in tiles(map, width, y) {
            let [_, red_to_blue, green_to_blue, green_to_red] =
                value.to_be_bytes().map(|m| m as i8);
            for p in &mut row[columns] {
                let [a, r, g, b] = p.to_be_bytes();
                let r = r.wrapping_add(color_delta(green_to_red, g));
                let b = b
                    .wrapping_add(color_delta(green_to_blue, g))
                    .wrapping_add(color_delta(red_to_blue, r));
                *p = u32::from_be_bytes([a, r, g, b]);
            }
        }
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
    let mut output = Vec::with_capacity(packed.len() / packed_width * width);
    for row in packed.chunks_exact(packed_width) {
        let end = output.len() + width;
        for &p in row {
            let byte = green(p);
            let count = (end - output.len()).min(1 << packing);
            output.extend((0..count).map(|i| colors[byte >> (i * index_bits) & mask]));
        }
    }
    output
}
