//! Turning luma and half-size chroma planes into RGB, with the same rounding as libwebp.

use crate::vp8::Plane;

/// Converts a color. All the steps fit in 16 bits, which lets vector instructions do many at once.
#[inline(always)]
fn to_rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let scale = |x: u8, factor: u16| {
        let x = u16::from(x) << 8;
        ((u32::from(x) * u32::from(factor)) >> 16) as u16
    };
    // The sums are multiples of 1/64. Subtracting last keeps them from going below zero.
    let to_byte = |sum: u16, offset: u16| (sum.saturating_sub(offset) >> 6).min(255) as u8;
    let y = scale(y, 19077);
    [
        to_byte(y + scale(v, 26149), 14234),
        to_byte(y + 8708, scale(u, 6419) + scale(v, 13320)),
        to_byte(y + scale(u, 33050), 17685),
    ]
}

/// Doubles the width of a chroma row, blended with the next closest row at a ratio of 3 to 1.
fn upsample(near: &[u8], far: &[u8], out: &mut [u8]) {
    let blend = |near: u8, far: u8| ((3 * u16::from(near) + u16::from(far) + 2) >> 2) as u8;
    let last = near.len() - 1;
    out[0] = blend(near[0], far[0]);
    // Weights of 9, 3, 3 and 1 sixteenths, rounded in two steps.
    let between = |a: u8, b: u8, c: u8, d: u8| {
        let [a, b, c, d] = [a, b, c, d].map(u16::from);
        let sum = a + b + c + d + 8;
        let across = (sum + 2 * (b + c)) >> 3;
        let along = (sum + 2 * (a + d)) >> 3;
        [((across + a) >> 1) as u8, ((along + b) >> 1) as u8]
    };
    let lefts = near.iter().zip(far);
    let rights = near[1..].iter().zip(&far[1..]);
    let pairs = out[1..].chunks_exact_mut(2);
    for ((out, (&a, &c)), (&b, &d)) in pairs.zip(lefts).zip(rights) {
        out.copy_from_slice(&between(a, b, c, d));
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
        // Separate loops for the two sizes, as the compiler makes them much faster.
        if bytes_per_pixel == 3 {
            write_row::<3>(luma, &chroma, out);
        } else {
            write_row::<4>(luma, &chroma, out);
        }
    }
}

#[inline]
fn write_row<const N: usize>(luma: &[u8], chroma: &[Vec<u8>; 2], out: &mut [u8]) {
    const AT_ONCE: usize = 32;
    let chroma = chroma[0].chunks(AT_ONCE).zip(chroma[1].chunks(AT_ONCE));
    let blocks = luma.chunks(AT_ONCE).zip(chroma);
    for ((luma, (u, v)), out) in blocks.zip(out.chunks_mut(AT_ONCE * N)) {
        // Arrays of a fixed size, because the compiler does better with them.
        let [y, u, v] = [luma, u, v].map(|part| {
            let mut whole = [0; AT_ONCE];
            whole[..part.len()].copy_from_slice(part);
            whole
        });
        let (mut red, mut green, mut blue) = ([0; AT_ONCE], [0; AT_ONCE], [0; AT_ONCE]);
        for i in 0..AT_ONCE {
            [red[i], green[i], blue[i]] = to_rgb(y[i], u[i], v[i]);
        }
        let colors = red.iter().zip(&green).zip(&blue);
        for (out, ((&r, &g), &b)) in out.chunks_exact_mut(N).zip(colors) {
            (out[0], out[1], out[2]) = (r, g, b);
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
