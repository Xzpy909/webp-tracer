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
