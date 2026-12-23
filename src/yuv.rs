//! Turning luma and half-size chroma planes into RGB, with the same rounding as libwebp.

use crate::vp8::Plane;

/// A color as a multiple of 1/64, limited to a byte.
#[inline]
fn to_byte(x: i32) -> u8 {
    (x >> 6).clamp(0, 255) as u8
}

#[inline]
fn to_rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let scale = |x: u8, factor: i32| (i32::from(x) * factor) >> 8;
    let y = scale(y, 19077);
    [
        to_byte(y + scale(v, 26149) - 14234),
        to_byte(y - scale(u, 6419) - scale(v, 13320) + 8708),
        to_byte(y + scale(u, 33050) - 17685),
    ]
}

/// Doubles the width of a chroma row, blended with the next closest row at a ratio of 3 to 1.
fn upsample(near: &[u8], far: &[u8], out: &mut [u8]) {
    let blend = |near: u8, far: u8| ((3 * u32::from(near) + u32::from(far) + 2) >> 2) as u8;
    let last = near.len() - 1;
    out[0] = blend(near[0], far[0]);
    let pairs = near.windows(2).zip(far.windows(2));
    for ((near, far), out) in pairs.zip(out[1..].chunks_mut(2)) {
        let [a, b, c, d] = [near[0], near[1], far[0], far[1]].map(u32::from);
        // Weights of 9, 3, 3 and 1 sixteenths, rounded in two steps.
        let sum = a + b + c + d + 8;
        let across = (sum + 2 * (b + c)) >> 3;
        let along = (sum + 2 * (a + d)) >> 3;
        out[0] = ((across + a) >> 1) as u8;
        if let Some(out) = out.get_mut(1) {
            *out = ((along + b) >> 1) as u8;
        }
    }
    if out.len() % 2 == 0 {
        out[2 * last + 1] = blend(near[last], far[last]);
    }
}

/// Converts the top left `width` x `height` pixels. The last byte of an RGBA pixel is left alone.
pub fn write_rgb(
    planes: &[Plane; 3],
    width: usize,
    height: usize,
    out: &mut [u8],
    bytes_per_pixel: usize,
) {
    let chroma_width = width.div_ceil(2);
    let chroma_height = height.div_ceil(2);
    let mut chroma = [vec![0; width], vec![0; width]];
    for (y, out) in out.chunks_exact_mut(width * bytes_per_pixel).enumerate() {
        let near = y / 2;
        let far = if y % 2 == 0 {
            near.saturating_sub(1)
        } else {
            (near + 1).min(chroma_height - 1)
        };
        for (row, plane) in chroma.iter_mut().zip(&planes[1..]) {
            let line = |y: usize| &plane.pixels[y * plane.stride..][..chroma_width];
            upsample(line(near), line(far), row);
        }
        let luma = &planes[0].pixels[y * planes[0].stride..][..width];
        let colors = luma.iter().zip(&chroma[0]).zip(&chroma[1]);
        let colors = colors.map(|((&y, &u), &v)| to_rgb(y, u, v));
        // Separate loops for the two sizes, as the compiler makes them much faster.
        if bytes_per_pixel == 3 {
            for (out, rgb) in out.chunks_exact_mut(3).zip(colors) {
                out.copy_from_slice(&rgb);
            }
        } else {
            for (out, rgb) in out.chunks_exact_mut(4).zip(colors) {
                out[..3].copy_from_slice(&rgb);
            }
        }
    }
}

/// Turns the pixels of an image into planes, repeating the last ones up to whole macroblocks.
///
/// The color of fully transparent pixels does not matter, so they get one that is easy to code.
pub fn from_rgb(pixels: &[u8], width: usize, height: usize, bytes_per_pixel: usize) -> [Plane; 3] {
    let mbs_wide = width.div_ceil(16);
    let mbs_high = height.div_ceil(16);
    let mut planes = [16, 8, 8].map(|size| Plane {
        pixels: vec![0; mbs_wide * size * mbs_high * size],
        stride: mbs_wide * size,
    });
    let pixel = |x: usize, y: usize| {
        let at = (y.min(height - 1) * width + x.min(width - 1)) * bytes_per_pixel;
        &pixels[at..at + bytes_per_pixel]
    };
    let alpha = |p: &[u8]| p.get(3).copied().unwrap_or(255);
    // The weights are those of BT.601, for luma from 16 to 235 and chroma from 16 to 240.
    let weigh = |rgb: [f32; 3], weights: [f32; 3], offset: f32| {
        let sum: f32 = rgb.iter().zip(weights).map(|(c, w)| c * w).sum();
        (sum + offset + 0.5) as u8
    };

    let stride = planes[0].stride;
    for (y, row) in planes[0].pixels.chunks_exact_mut(stride).enumerate() {
        for (x, out) in row.iter_mut().enumerate() {
            let p = pixel(x, y);
            let rgb = [p[0], p[1], p[2]].map(f32::from);
            *out = weigh(rgb, [0.256_788, 0.504_129, 0.097_906], 16.0);
        }
    }
    let stride = planes[1].stride;
    let [_, u, v] = &mut planes;
    let rows = u
        .pixels
        .chunks_exact_mut(stride)
        .zip(v.pixels.chunks_exact_mut(stride));
    for (y, (u, v)) in rows.enumerate() {
        for (x, (u, v)) in u.iter_mut().zip(v).enumerate() {
            let mut sum = [0u32; 3];
            let mut total = 0;
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let p = pixel(2 * x + dx, 2 * y + dy);
                // What shows less counts less.
                let weight = u32::from(alpha(p));
                total += weight;
                for (sum, &c) in sum.iter_mut().zip(p) {
                    *sum += weight * u32::from(c);
                }
            }
            let rgb = sum.map(|c| c as f32 / total.max(1) as f32);
            *u = weigh(rgb, [-0.148_223, -0.290_993, 0.439_216], 128.0);
            *v = weigh(rgb, [0.439_216, -0.367_788, -0.071_427], 128.0);
        }
    }
    if bytes_per_pixel == 4 {
        for (channel, plane) in planes.iter_mut().enumerate() {
            let scale = if channel == 0 { 1 } else { 2 };
            flatten_hidden(plane, 16 / scale, |x, y| {
                (0..scale)
                    .any(|dy| (0..scale).any(|dx| alpha(pixel(x * scale + dx, y * scale + dy)) > 0))
            });
        }
    }
    planes
}

/// Gives the hidden pixels of each block the average of the visible ones.
fn flatten_hidden(plane: &mut Plane, size: usize, is_visible: impl Fn(usize, usize) -> bool) {
    let stride = plane.stride;
    let mut fill = 128u32;
    for top in (0..plane.pixels.len() / stride).step_by(size) {
        for left in (0..stride).step_by(size) {
            let places = (top..top + size).flat_map(|y| (left..left + size).map(move |x| (x, y)));
            let (mut sum, mut count) = (0, 0);
            for (x, y) in places.clone().filter(|&(x, y)| is_visible(x, y)) {
                sum += u32::from(plane.pixels[y * stride + x]);
                count += 1;
            }
            if count as usize == size * size {
                continue;
            }
            // A block without any visible pixels continues the one before.
            fill = (sum + count / 2).checked_div(count).unwrap_or(fill);
            for (x, y) in places.filter(|&(x, y)| !is_visible(x, y)) {
                plane.pixels[y * stride + x] = fill as u8;
            }
        }
    }
}
