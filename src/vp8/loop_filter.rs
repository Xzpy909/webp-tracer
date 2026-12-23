//! Smoothing the edges between blocks.

use super::Plane;

/// How strongly to filter the edges of a macroblock.
#[derive(Clone, Copy, Default)]
pub struct Strength {
    /// The overall level. Zero turns the filter off.
    pub level: u8,
    /// The largest difference between neighbours inside a block that still counts as smooth.
    pub interior: u8,
    /// Whether to filter the edges of the 4x4 blocks inside as well.
    pub inner_edges: bool,
}

/// The thresholds for one kind of edge.
#[derive(Clone, Copy)]
struct Limits {
    edge: i32,
    interior: i32,
    /// A step above this next to the edge counts as detail that has to stay.
    detail: i32,
}

/// Limits the value to the range of a signed byte.
#[inline]
fn signed(x: i32) -> i32 {
    x.clamp(-128, 127)
}

#[inline]
fn pixel(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

#[inline]
fn is_step_small(p1: i32, p0: i32, q0: i32, q1: i32, limits: Limits) -> bool {
    4 * (p0 - q0).abs() + (p1 - q1).abs() <= limits.edge
}

/// Changes only the two pixels at the edge.
#[inline]
fn filter_narrow(p1: i32, p0: i32, q0: i32, q1: i32) -> [u8; 2] {
    let a = 3 * (q0 - p0) + signed(p1 - q1);
    let to_q = ((a + 4) >> 3).clamp(-16, 15);
    let to_p = ((a + 3) >> 3).clamp(-16, 15);
    [pixel(p0 + to_p), pixel(q0 - to_q)]
}

/// Filters across an edge, given four pixels on each side of it. Returns the middle six.
#[inline]
fn filter_normal(pixels: [u8; 8], limits: Limits, is_outer: bool) -> Option<[u8; 6]> {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = pixels.map(i32::from);
    let is_smooth = [p3 - p2, p2 - p1, p1 - p0, q3 - q2, q2 - q1, q1 - q0]
        .iter()
        .all(|d| d.abs() <= limits.interior);
    if !is_smooth || !is_step_small(p1, p0, q0, q1, limits) {
        return None;
    }
    let mut out = [
        pixels[1], pixels[2], pixels[3], pixels[4], pixels[5], pixels[6],
    ];
    if (p1 - p0).abs() > limits.detail || (q1 - q0).abs() > limits.detail {
        [out[2], out[3]] = filter_narrow(p1, p0, q0, q1);
    } else if is_outer {
        let a = signed(3 * (q0 - p0) + signed(p1 - q1));
        let near = (27 * a + 63) >> 7;
        let middle = (18 * a + 63) >> 7;
        let far = (9 * a + 63) >> 7;
        out = [
            pixel(p2 + far),
            pixel(p1 + middle),
            pixel(p0 + near),
            pixel(q0 - near),
            pixel(q1 - middle),
            pixel(q2 - far),
        ];
    } else {
        let a = 3 * (q0 - p0);
        let to_q = ((a + 4) >> 3).clamp(-16, 15);
        let to_p = ((a + 3) >> 3).clamp(-16, 15);
        let outside = (to_q + 1) >> 1;
        out[1] = pixel(p1 + outside);
        out[2] = pixel(p0 + to_p);
        out[3] = pixel(q0 - to_q);
        out[4] = pixel(q1 - outside);
    }
    Some(out)
}

/// Filters the edge to the left of `x`, for `length` rows from `y`.
fn vertical_edge(
    plane: &mut Plane,
    (x, y): (usize, usize),
    length: usize,
    limits: Limits,
    is_outer: bool,
) {
    let start = y * plane.stride + x - 4;
    for row in plane.pixels[start..].chunks_mut(plane.stride).take(length) {
        if let Some(pixels) = row.first_chunk_mut::<8>() {
            if let Some(out) = filter_normal(*pixels, limits, is_outer) {
                pixels[1..7].copy_from_slice(&out);
            }
        }
    }
}

/// Splits off `N` rows of `length` pixels, the first of which starts at `start`.
fn rows_from<const N: usize>(plane: &mut Plane, start: usize, length: usize) -> [&mut [u8]; N] {
    let mut rows = plane.pixels[start..].chunks_mut(plane.stride);
    std::array::from_fn(|_| match rows.next() {
        Some(row) => &mut row[..length],
        None => &mut [],
    })
}

/// Filters the edge above `y`, for `length` columns from `x`.
fn horizontal_edge(
    plane: &mut Plane,
    (x, y): (usize, usize),
    length: usize,
    limits: Limits,
    is_outer: bool,
) {
    let start = (y - 4) * plane.stride + x;
    let rows: [&mut [u8]; 8] = rows_from(plane, start, length);
    #[allow(clippy::needless_range_loop)] // `i` is a column of all the rows.
    for i in 0..length {
        let pixels = std::array::from_fn(|r| rows[r][i]);
        if let Some(out) = filter_normal(pixels, limits, is_outer) {
            for (r, p) in out.into_iter().enumerate() {
                rows[r + 1][i] = p;
            }
        }
    }
}

/// Filters all the edges of a macroblock in the three planes.
pub fn filter_normally(planes: &mut [Plane; 3], mb_x: usize, mb_y: usize, strength: Strength) {
    let level = i32::from(strength.level);
    let inner = Limits {
        edge: 2 * (2 * level + i32::from(strength.interior)) + 1,
        interior: strength.interior.into(),
        detail: match level {
            40.. => 2,
            15.. => 1,
            _ => 0,
        },
    };
    let outer = Limits {
        edge: inner.edge + 8,
        ..inner
    };
    let sizes = [16, 8, 8];
    let each = |planes: &mut [Plane; 3], f: &dyn Fn(&mut Plane, usize, usize, usize)| {
        for (plane, size) in planes.iter_mut().zip(sizes) {
            f(plane, mb_x * size, mb_y * size, size);
        }
    };
    if mb_x > 0 {
        each(planes, &|p, x, y, size| {
            vertical_edge(p, (x, y), size, outer, true)
        });
    }
    if strength.inner_edges {
        each(planes, &|p, x, y, size| {
            for offset in (4..size).step_by(4) {
                vertical_edge(p, (x + offset, y), size, inner, false);
            }
        });
    }
    if mb_y > 0 {
        each(planes, &|p, x, y, size| {
            horizontal_edge(p, (x, y), size, outer, true)
        });
    }
    if strength.inner_edges {
        each(planes, &|p, x, y, size| {
            for offset in (4..size).step_by(4) {
                horizontal_edge(p, (x, y + offset), size, inner, false);
            }
        });
    }
}

/// Filters the edges of a macroblock in the luma plane only, with a simpler rule.
pub fn filter_simply(luma: &mut Plane, mb_x: usize, mb_y: usize, strength: Strength) {
    let inner = Limits {
        edge: 2 * (2 * i32::from(strength.level) + i32::from(strength.interior)) + 1,
        interior: 0,
        detail: 0,
    };
    let outer = Limits {
        edge: inner.edge + 8,
        ..inner
    };
    let (x, y) = (mb_x * 16, mb_y * 16);
    let filter = |pixels: [u8; 4], limits: Limits| {
        let [p1, p0, q0, q1] = pixels.map(i32::from);
        is_step_small(p1, p0, q0, q1, limits).then(|| filter_narrow(p1, p0, q0, q1))
    };
    let vertical = |luma: &mut Plane, x: usize, limits: Limits| {
        let start = y * luma.stride + x - 2;
        for row in luma.pixels[start..].chunks_mut(luma.stride).take(16) {
            if let Some(pixels) = row.first_chunk_mut::<4>() {
                if let Some(out) = filter(*pixels, limits) {
                    pixels[1..3].copy_from_slice(&out);
                }
            }
        }
    };
    let horizontal = |luma: &mut Plane, y: usize, limits: Limits| {
        let start = (y - 2) * luma.stride + x;
        let rows: [&mut [u8]; 4] = rows_from(luma, start, 16);
        #[allow(clippy::needless_range_loop)] // `i` is a column of all the rows.
        for i in 0..16 {
            if let Some([p, q]) = filter(std::array::from_fn(|r| rows[r][i]), limits) {
                rows[1][i] = p;
                rows[2][i] = q;
            }
        }
    };
    if mb_x > 0 {
        vertical(luma, x, outer);
    }
    if strength.inner_edges {
        for offset in [4, 8, 12] {
            vertical(luma, x + offset, inner);
        }
    }
    if mb_y > 0 {
        horizontal(luma, y, outer);
    }
    if strength.inner_edges {
        for offset in [4, 8, 12] {
            horizontal(luma, y + offset, inner);
        }
    }
}
