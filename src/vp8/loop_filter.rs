//! Smoothing the edges between blocks.

use super::lanes::interleave;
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

/// How many places along an edge are filtered at once.
const N: usize = 16;

/// Pixels in a line parallel to an edge.
type Line = [u8; N];

/// The thresholds for one kind of edge.
#[derive(Clone, Copy)]
struct Limits {
    edge: u8,
    interior: u8,
    /// A step above this next to the edge counts as detail that has to stay.
    detail: u8,
}

/// Whether the step at the edge is small enough to come from the compression.
#[inline(always)]
fn is_step_small(p1: u8, p0: u8, q0: u8, q1: u8, limits: Limits) -> bool {
    let twice = p0.abs_diff(q0).saturating_mul(2);
    twice.saturating_add(p1.abs_diff(q1) / 2) <= limits.edge
}

/// Moves the range of a pixel to that of a signed byte.
#[inline(always)]
fn signed(p: u8) -> i8 {
    (p ^ 0x80) as i8
}

#[inline(always)]
fn unsigned(x: i8) -> u8 {
    x as u8 ^ 0x80
}

/// Adds three times the step at the edge.
#[inline(always)]
fn add_steps(a: i8, p0: i8, q0: i8) -> i8 {
    let step = q0.saturating_sub(p0);
    a.saturating_add(step)
        .saturating_add(step)
        .saturating_add(step)
}

/// How far to move the pixel after the edge back, and the one before it forward.
#[inline(always)]
fn narrow_steps(a: i8) -> (i8, i8) {
    (a.saturating_add(4) >> 3, a.saturating_add(3) >> 3)
}

/// All bits set if the condition holds. Masks let the compiler use vector instructions.
#[inline(always)]
fn mask(condition: bool) -> i8 {
    -i8::from(condition)
}

/// Filters across an edge, given the lines of pixels parallel to it: four on each side. The first
/// and the last line never change.
///
/// Everything is computed for every place and then selected. Bytes are enough for that, if sums
/// stop at their limits.
#[inline]
fn filter_normal<const IS_OUTER: bool>(lines: &mut [Line; 8], limits: Limits) {
    let [l0, l1, l2, l3, l4, l5, l6, l7] = lines;
    let mut smooth = [0i8; N];
    let mut detail = [0i8; N];
    for i in 0..N {
        let (p3, p2, p1, p0) = (l0[i], l1[i], l2[i], l3[i]);
        let (q0, q1, q2, q3) = (l4[i], l5[i], l6[i], l7[i]);
        let inner = p1.abs_diff(p0).max(q1.abs_diff(q0));
        let outer = p3.abs_diff(p2).max(p2.abs_diff(p1));
        let outer = outer.max(q3.abs_diff(q2)).max(q2.abs_diff(q1));
        smooth[i] =
            mask(inner.max(outer) <= limits.interior) & mask(is_step_small(p1, p0, q0, q1, limits));
        detail[i] = mask(inner > limits.detail);
    }
    for i in 0..N {
        let [p2, p1, p0] = [l1[i], l2[i], l3[i]].map(signed);
        let [q0, q1, q2] = [l4[i], l5[i], l6[i]].map(signed);
        let sides = p1.saturating_sub(q1);
        if IS_OUTER {
            let a = add_steps(sides, p0, q0) & smooth[i];
            // Next to details, only the two pixels at the edge change.
            let (narrow_q, narrow_p) = narrow_steps(a & detail[i]);
            let a = i16::from(a & !detail[i]);
            // How much to move the three pixels on each side, from the edge outwards.
            let [first, second, third] = [27, 18, 9].map(|weight| ((weight * a + 63) >> 7) as i8);
            l1[i] = unsigned(p2.saturating_add(third));
            l2[i] = unsigned(p1.saturating_add(second));
            l3[i] = unsigned(p0.saturating_add(narrow_p).saturating_add(first));
            l4[i] = unsigned(q0.saturating_sub(narrow_q).saturating_sub(first));
            l5[i] = unsigned(q1.saturating_sub(second));
            l6[i] = unsigned(q2.saturating_sub(third));
        } else {
            let a = add_steps(sides & detail[i], p0, q0) & smooth[i];
            let (to_q, to_p) = narrow_steps(a);
            // Next to details, the pixels further away stay as they are.
            let outside = ((to_q + 1) >> 1) & !detail[i];
            l2[i] = unsigned(p1.saturating_add(outside));
            l3[i] = unsigned(p0.saturating_add(to_p));
            l4[i] = unsigned(q0.saturating_sub(to_q));
            l5[i] = unsigned(q1.saturating_sub(outside));
        }
    }
}

/// Like [`filter_normal`], but with a simpler rule, two lines on each side and changes to the
/// two lines at the edge only.
#[inline]
fn filter_simple(lines: &mut [Line; 4], limits: Limits) {
    let [l0, l1, l2, l3] = lines;
    for i in 0..N {
        let smooth = mask(is_step_small(l0[i], l1[i], l2[i], l3[i], limits));
        let [p1, p0, q0, q1] = [l0[i], l1[i], l2[i], l3[i]].map(signed);
        let (to_q, to_p) = narrow_steps(add_steps(p1.saturating_sub(q1), p0, q0) & smooth);
        l1[i] = unsigned(p0.saturating_add(to_p));
        l2[i] = unsigned(q0.saturating_sub(to_q));
    }
}

/// Runs a filter over lines of `L` pixels across vertical edges, from `x` on, for 16 rows from `y`.
///
/// With two planes, the first one has the first eight rows, and the second one the others.
#[inline(always)]
fn filter_columns<const L: usize, const PLANES: usize>(
    planes: &mut [Plane; PLANES],
    (x, y): (usize, usize),
    filter: impl Fn(&mut [Line; L]),
) {
    let rows_each = N / PLANES;
    let mut lines = [[0; N]; L];
    let parts = lines.as_flattened_mut().chunks_exact_mut(rows_each * L);
    for (plane, part) in planes.iter().zip(parts) {
        for (row, to) in part.chunks_exact_mut(L).enumerate() {
            to.copy_from_slice(&plane.pixels[(y + row) * plane.stride + x..][..L]);
        }
    }
    for _ in 0..N.ilog2() {
        lines = interleave(&lines);
    }
    filter(&mut lines);
    for _ in 0..L.ilog2() {
        lines = interleave(&lines);
    }
    let parts = lines.as_flattened().chunks_exact(rows_each * L);
    for (plane, part) in planes.iter_mut().zip(parts) {
        for (row, from) in part.chunks_exact(L).enumerate() {
            plane.pixels[(y + row) * plane.stride + x..][..L].copy_from_slice(from);
        }
    }
}

/// Runs a filter over the edge above `y`, with `L / 2` pixels on each side, for 16 columns from
/// `x`.
///
/// With two planes, the first one has the first eight columns, and the second one the others.
#[inline(always)]
fn filter_rows<const L: usize, const PLANES: usize>(
    planes: &mut [Plane; PLANES],
    (x, y): (usize, usize),
    filter: impl Fn(&mut [Line; L]),
) {
    let width = N / PLANES;
    let mut lines = [[0; N]; L];
    for (i, plane) in planes.iter().enumerate() {
        for (row, line) in (y - L / 2..).zip(&mut lines) {
            let from = &plane.pixels[row * plane.stride + x..][..width];
            line[i * width..][..width].copy_from_slice(from);
        }
    }
    filter(&mut lines);
    for (i, plane) in planes.iter_mut().enumerate() {
        // The first and the last line never change.
        for (row, line) in (y - L / 2..).zip(&lines).take(L - 1).skip(1) {
            let to = &mut plane.pixels[row * plane.stride + x..][..width];
            to.copy_from_slice(&line[i * width..][..width]);
        }
    }
}

/// The thresholds inside a macroblock and at its sides.
fn limits(strength: Strength) -> (Limits, Limits) {
    let inner = Limits {
        edge: 2 * strength.level + strength.interior,
        interior: strength.interior,
        detail: match strength.level {
            40.. => 2,
            15.. => 1,
            _ => 0,
        },
    };
    let outer = Limits {
        edge: inner.edge + 4,
        ..inner
    };
    (inner, outer)
}

/// Filters all the edges of a macroblock in the three planes.
pub fn filter_normally(planes: &mut [Plane; 3], mb_x: usize, mb_y: usize, strength: Strength) {
    let (inner, outer) = limits(strength);
    let [luma, chroma @ ..] = planes;
    let luma = std::array::from_mut(luma);
    let (x, y) = (mb_x * 16, mb_y * 16);
    if mb_x > 0 {
        filter_columns(luma, (x - 4, y), |l| filter_normal::<true>(l, outer));
        filter_columns(chroma, (x / 2 - 4, y / 2), |l| {
            filter_normal::<true>(l, outer)
        });
    }
    if strength.inner_edges {
        filter_columns::<16, 1>(luma, (x, y), |lines| {
            for start in [0, 4, 8] {
                if let Some(lines) = lines[start..].first_chunk_mut() {
                    filter_normal::<false>(lines, inner);
                }
            }
        });
        filter_columns(chroma, (x / 2, y / 2), |l| filter_normal::<false>(l, inner));
    }
    if mb_y > 0 {
        filter_rows(luma, (x, y), |l| filter_normal::<true>(l, outer));
        filter_rows(chroma, (x / 2, y / 2), |l| filter_normal::<true>(l, outer));
    }
    if strength.inner_edges {
        for offset in [4, 8, 12] {
            filter_rows(luma, (x, y + offset), |l| filter_normal::<false>(l, inner));
        }
        filter_rows(chroma, (x / 2, y / 2 + 4), |l| {
            filter_normal::<false>(l, inner)
        });
    }
}

/// Filters the edges of a macroblock in the luma plane only, with a simpler rule.
pub fn filter_simply(luma: &mut Plane, mb_x: usize, mb_y: usize, strength: Strength) {
    let (inner, outer) = limits(strength);
    let luma = std::array::from_mut(luma);
    let (x, y) = (mb_x * 16, mb_y * 16);
    if mb_x > 0 {
        filter_columns(luma, (x - 2, y), |l| filter_simple(l, outer));
    }
    if strength.inner_edges {
        for offset in [4, 8, 12] {
            filter_columns(luma, (x + offset - 2, y), |l| filter_simple(l, inner));
        }
    }
    if mb_y > 0 {
        filter_rows(luma, (x, y), |l| filter_simple(l, outer));
    }
    if strength.inner_edges {
        for offset in [4, 8, 12] {
            filter_rows(luma, (x, y + offset), |l| filter_simple(l, inner));
        }
    }
}
