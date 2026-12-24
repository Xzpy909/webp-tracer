//! Replacing the colors of an image with their index in a palette.

use crate::pixel::{distance, sub, OPAQUE_BLACK};
use std::collections::HashSet;

/// The distinct colors of the image in ascending order, or `None` if there are more than 256.
pub fn collect(pixels: impl Iterator<Item = u32>) -> Option<Vec<u32>> {
    let mut seen = HashSet::new();
    let mut previous = None;
    for color in pixels {
        if previous != Some(color) && seen.insert(color) && seen.len() > 256 {
            return None;
        }
        previous = Some(color);
    }
    let mut palette: Vec<u32> = seen.into_iter().collect();
    palette.sort_unstable();
    Some(palette)
}

/// Orders the colors so that each one is close to the one before it.
pub fn sort_by_similarity(palette: &mut [u32]) {
    let mut previous = 0;
    for i in 0..palette.len() {
        let nearest = (i..palette.len())
            .min_by_key(|&j| distance(palette[j], previous))
            .unwrap_or(i);
        palette.swap(i, nearest);
        previous = palette[i];
    }
}

/// The palette as it is stored: each color as its difference from the one before.
pub fn deltas(palette: &[u32]) -> Vec<u32> {
    let before = std::iter::once(0).chain(palette.iter().copied());
    palette
        .iter()
        .zip(before)
        .map(|(&c, b)| sub(c, b))
        .collect()
}

/// How many pixels share one stored pixel, as a power of two.
pub fn packing_bits(colors: usize) -> u32 {
    match colors {
        0..=2 => 3,
        3..=4 => 2,
        5..=16 => 1,
        _ => 0,
    }
}

/// Stores the palette index of each pixel in the green channel, packed when they are small.
pub fn apply(pixels: &[u32], width: usize, palette: &[u32]) -> Vec<u32> {
    let mut sorted: Vec<(u32, u32)> = palette.iter().copied().zip(0..).collect();
    sorted.sort_unstable();
    let mut last = sorted[0];
    let mut index_of = |color: u32| {
        if color != last.0 {
            // Every color of the image is in the palette.
            let found = sorted.partition_point(|entry| entry.0 < color);
            last = sorted[found];
        }
        last.1
    };
    let packing = packing_bits(palette.len());
    let index_bits = 8 >> packing;
    let mut packed = Vec::with_capacity(pixels.len().div_ceil(1 << packing));
    for row in pixels.chunks_exact(width) {
        packed.extend(row.chunks(1 << packing).map(|chunk| {
            let byte = (0..)
                .step_by(index_bits)
                .zip(chunk)
                .fold(0, |byte, (shift, &color)| byte | index_of(color) << shift);
            OPAQUE_BLACK | byte << 8
        }));
    }
    packed
}
