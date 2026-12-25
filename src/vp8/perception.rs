//! What people notice in a picture, to spend bits where they show.
//!
//! The formulas have the shape of those in ColorVideoVDP, a model of human vision. The numbers
//! were then adjusted until pictures got the best scores for their size.

use super::{Plane, AC_STEPS};
use crate::yuv::{colors, light, slope};

/// How visible errors are in a macroblock.
pub struct Visibility {
    /// How much larger an error has to be to show as much as in a flat gray area.
    pub threshold: f32,
    /// How much a squared error in each 4x4 block of luma counts, compared to the average.
    pub blocks: [f32; 16],
    /// How much a squared error in U and in V counts, compared to luma.
    pub chroma: [f32; 2],
    /// How much it matters to keep the exact tint, from 0 to 1.
    pub tint: f32,
    /// How much of the rounding errors in the tint around it to make up for, from 0 to 1.
    pub spread: f32,
}

/// A value for each pixel, or for each small group of them.
struct Picture {
    values: Vec<f32>,
    width: usize,
}

impl Picture {
    /// Half the size of a plane, and a bit blurred.
    fn half_size(plane: &Plane) -> Self {
        // Every value blends 4x4 pixels, with these weights in both directions.
        let blend = |[a, b, c, d]: [u16; 4]| a + 3 * (b + c) + d;
        let stride = plane.stride;
        let last = plane.pixels.len() / stride - 1;
        let mut values = Vec::with_capacity(plane.pixels.len() / 4);
        let mut sums = vec![0; stride + 2];
        for y in (0..=last).step_by(2) {
            let row = |y: usize| &plane.pixels[y.min(last) * stride..][..stride];
            let (a, b, c, d) = (row(y.saturating_sub(1)), row(y), row(y + 1), row(y + 2));
            for x in 0..stride {
                sums[x + 1] = blend([a[x], b[x], c[x], d[x]].map(u16::from));
            }
            sums[0] = sums[1];
            sums[stride + 1] = sums[stride];
            let windows = sums.windows(4).step_by(2);
            values.extend(windows.map(|w| f32::from(blend([w[0], w[1], w[2], w[3]])) / 64.0));
        }
        Picture {
            values,
            width: stride / 2,
        }
    }

    /// Blends every value with two on each side, first in its row and then in its column.
    fn blur(&self) -> Self {
        let blend = |a: f32, b: f32, c: f32, d: f32, e: f32| {
            0.0625 * a + 0.25 * b + 0.375 * c + 0.25 * d + 0.0625 * e
        };
        let width = self.width;
        let mut rows = Vec::with_capacity(self.values.len());
        let mut padded = vec![0.0; width + 4];
        for row in self.values.chunks_exact(width) {
            padded[..2].fill(row[0]);
            padded[2..width + 2].copy_from_slice(row);
            padded[width + 2..].fill(row[width - 1]);
            let windows = padded.windows(5);
            rows.extend(windows.map(|w| blend(w[0], w[1], w[2], w[3], w[4])));
        }
        let last = rows.len() / width - 1;
        let row = |y: usize| &rows[y.min(last) * width..][..width];
        let mut values = Vec::with_capacity(rows.len());
        for y in 0..=last {
            let (a, b, c) = (row(y.saturating_sub(2)), row(y.saturating_sub(1)), row(y));
            let (d, e) = (row(y + 1), row(y + 2));
            values.extend((0..width).map(|x| blend(a[x], b[x], c[x], d[x], e[x])));
        }
        Picture { values, width }
    }

    /// Averages of 2x2 values.
    fn halve(&self) -> Self {
        let mut values = Vec::with_capacity(self.values.len() / 4);
        for rows in self.values.chunks_exact(2 * self.width) {
            let (upper, lower) = rows.split_at(self.width);
            let pairs = upper.chunks_exact(2).zip(lower.chunks_exact(2));
            values.extend(pairs.map(|(a, b)| (a[0] + a[1] + b[0] + b[1]) / 4.0));
        }
        Picture {
            values,
            width: self.width / 2,
        }
    }
}

/// Finds out how visible errors are in each macroblock.
pub fn measure(planes: &[Plane; 3]) -> Vec<Visibility> {
    /// For details of a few pixels, and for those of twice that size: how strong they look, and
    /// how much of the errors that people see are of that size.
    const BANDS: [(f32, f32); 2] = [(0.76, 0.6), (1.06, 0.4)];

    let luma = &planes[0];
    let mbs_wide = luma.stride / 16;
    // The same step of luma shows more in dark places than in bright ones.
    let sensitivity = |luma: f32| 1.17 - luma * (1.17 / 750.0);
    let mut picture = Picture::half_size(luma);
    // For every 4x4 block, how much of an error can be seen.
    let mut visible = vec![[0.0f32; 16]; luma.pixels.len() / 256];
    for (band, (scale, share)) in BANDS.into_iter().enumerate() {
        let blurred = picture.blur();
        let details = picture.values.iter().zip(&blurred.values);
        let details = Picture {
            values: details
                .map(|(v, b)| (v - b).abs() * scale * sensitivity(*b))
                .collect(),
            width: picture.width,
        };
        // Details hide errors around them as well.
        let details = details.halve().blur();
        picture = blurred.halve();
        for (i, blocks) in visible.iter_mut().enumerate() {
            let (left, top) = (i % mbs_wide * 4, i / mbs_wide * 4);
            for (block, visible) in blocks.iter_mut().enumerate() {
                // A value now stands for 4x4 pixels, and in the next band for 8x8.
                let (x, y) = ((left + block % 4) >> band, (top + block / 4) >> band);
                let at = y * picture.width + x;
                let masked = 1.0 + 0.877 * details.values[at].powf(1.3);
                *visible += share * masked.powf(-1.325) * sensitivity(picture.values[at]).powf(1.2);
            }
        }
    }
    let summarize = |(i, blocks): (usize, &[f32; 16])| {
        let average = blocks.iter().sum::<f32>() / 16.0;
        let threshold = average.powf(-1.0 / 3.0);
        // Even the busiest places do not hide everything.
        let threshold = threshold * (1.0 + (threshold / 3.6).powi(4)).powf(-0.25);
        let color = average_color(planes, i);
        let chroma = chroma_visibility(color);
        let tint = tint_visibility(color, threshold);
        // Blocks with different errors can look uneven, but where all is flat, they would all
        // round a faint tint the same way and lose it.
        let spread = tint * (0.75 + 0.19 * threshold.powi(-6).min(1.0));
        Visibility {
            threshold,
            blocks: blocks.map(|v| (v / average).powf(0.4).clamp(0.25, 4.0)),
            chroma: chroma.map(|v| (v * threshold * threshold).clamp(0.3, 6.0)),
            tint,
            spread,
        }
    };
    visible.iter().enumerate().map(summarize).collect()
}

/// The average luma, U and V of a macroblock.
fn average_color(planes: &[Plane; 3], index: usize) -> [f32; 3] {
    let mut sizes = [16, 8, 8].into_iter();
    planes.each_ref().map(|plane| {
        let size = sizes.next().unwrap();
        let mbs_wide = plane.stride / size;
        let start = (index / mbs_wide * plane.stride + index % mbs_wide) * size;
        let rows = plane.pixels[start..].chunks(plane.stride).take(size);
        let sum: u32 = rows
            .flat_map(|row| &row[..size])
            .map(|&p| u32::from(p))
            .sum();
        sum as f32 / (size * size) as f32
    })
}

/// How visible squared errors in U and V are for a color, compared to luma in a flat gray area.
fn chroma_visibility([luma, u, v]: [f32; 3]) -> [f32; 2] {
    /// The two ways in which the eye compares colors: red to green, and blue to yellow.
    const OPPONENTS: [[f32; 3]; 2] = [[31.0, -21.2, -8.9], [-7.5, -21.9, 29.8]];
    let rgb = colors(luma, u - 128.0, v - 128.0);
    let [r, g, b] = rgb.map(light);
    // A display is never entirely dark.
    let brightness = 0.233 * r + 0.729 * g + 0.089 * b + 0.003;
    let sensitivity = 1.0 / ((1.0 + (0.445 / brightness).powf(0.49)) * brightness);
    let [r, g, b] = rgb.map(|c| sensitivity * slope(c));
    // How much a step of U and one of V change the light of each color.
    [[0.0, -0.391 * g, 2.018 * b], [1.596 * r, -0.813 * g, 0.0]].map(|change| {
        let seen = OPPONENTS.map(|weights| {
            let sum: f32 = weights.iter().zip(change).map(|(w, c)| w * c).sum();
            sum * sum
        });
        seen[0] + seen[1]
    })
}

/// How much it matters to keep the exact tint of a macroblock, from 0 to 1.
///
/// It takes bits that are missing elsewhere, so it has to be worth it. A small change shows most
/// next to gray, and less in strong colors. Dark places hide it, unless they are flat.
fn tint_visibility([luma, u, v]: [f32; 3], threshold: f32) -> f32 {
    let bright = luma / (luma + 20.0);
    let flat = (0.9 / threshold).powi(2).min(1.0);
    let strength = ((u - 128.0).powi(2) + (v - 128.0).powi(2)) / 32.0f32.powi(2);
    (bright + (1.0 - bright) * flat) / (1.0 + strength)
}

/// The parts of a picture that are coded with different quality.
pub struct Segments {
    /// The segment of each macroblock.
    pub map: Vec<u8>,
    /// The quantizer of each segment, up to four, from fine to coarse.
    pub quantizers: Vec<i32>,
}

impl Segments {
    /// Groups the macroblocks by the step size that they should have.
    pub fn new(steps: &[f32], count: usize) -> Self {
        let wanted: Vec<f32> = steps.iter().map(|step| step.ln()).collect();
        let mut sorted = wanted.clone();
        sorted.sort_by(f32::total_cmp);
        let mut centers: Vec<f32> = (0..count)
            .map(|i| sorted[(2 * i + 1) * sorted.len() / (2 * count)])
            .collect();
        let nearest = |centers: &[f32], step: f32| {
            let distances = centers.iter().map(|center| (center - step).abs());
            let closest = distances.enumerate().min_by(|a, b| a.1.total_cmp(&b.1));
            closest.map_or(0, |(i, _)| i)
        };
        // Each center moves to the average of its group, which changes the groups.
        for _ in 0..10 {
            let mut groups = vec![(0.0, 0.0); count];
            for &step in &wanted {
                let (sum, size) = &mut groups[nearest(&centers, step)];
                *sum += step;
                *size += 1.0;
            }
            for (center, (sum, size)) in centers.iter_mut().zip(groups) {
                if size > 0.0 {
                    *center = sum / size;
                }
            }
        }
        let quantizers = centers.iter().map(|center| quantizer_for(center.exp()));
        let quantizers: Vec<i32> = quantizers.collect();
        // Telling apart segments with the same quantizer would only cost bits.
        let mut distinct = quantizers.clone();
        distinct.sort_unstable();
        distinct.dedup();
        let map = wanted.iter().map(|&step| {
            let quantizer = quantizers[nearest(&centers, step)];
            distinct.iter().position(|&q| q == quantizer).unwrap_or(0) as u8
        });
        Segments {
            map: map.collect(),
            quantizers: distinct,
        }
    }
}

/// The quantizer whose step size is closest.
fn quantizer_for(step: f32) -> i32 {
    let coarser = AC_STEPS.partition_point(|&s| f32::from(s) < step);
    let finer = coarser.saturating_sub(1);
    let coarser = coarser.min(AC_STEPS.len() - 1);
    // Halfway in proportion, not in size.
    let middle = (f32::from(AC_STEPS[finer]) * f32::from(AC_STEPS[coarser])).sqrt();
    (if step < middle { finer } else { coarser }) as i32
}

/// How much a squared error in each coefficient counts.
pub struct Weights {
    /// For each 4x4 block.
    pub luma: [[f32; 16]; 16],
    /// For the first coefficients of the luma blocks, after a transform of their own.
    pub luma_dc: [f32; 16],
    /// For U and V.
    pub chroma: [[f32; 16]; 2],
}

impl Weights {
    pub fn new(visibility: &Visibility) -> Self {
        /// How well the pattern of each coefficient can be seen, compared to a flat block.
        const LUMA: [f32; 16] = [
            1.00, 0.85, 0.54, 0.18, //
            0.85, 0.70, 0.42, 0.18, //
            0.54, 0.42, 0.20, 0.16, //
            0.18, 0.18, 0.16, 0.18,
        ];
        /// The same for chroma, already as weights for squared errors.
        const CHROMA: [f32; 16] = [
            0.37, 0.30, 0.18, 0.12, //
            0.29, 0.24, 0.18, 0.11, //
            0.18, 0.18, 0.14, 0.08, //
            0.12, 0.11, 0.08, 0.03,
        ];
        // Busy areas hide coarse patterns more than fine ones, so the weights are more even there.
        let power = 1.6 - 0.7 * (visibility.threshold / 1.5).ln();
        let luma = LUMA.map(|s| s.powf(power));
        // An error in a coefficient is twice the one in the pixels.
        let scale = 1.0 / (luma[0] + luma[1] + luma[4] + luma[5]);
        let [u, v] = visibility.chroma;
        let mut chroma = CHROMA;
        // The first coefficient is the average color.
        chroma[0] *= 1.0 + 1.3 * visibility.tint;
        Weights {
            luma: visibility
                .blocks
                .map(|block| luma.map(|weight| weight * scale * block)),
            luma_dc: [1.25 / 4.0 * luma[0] * scale; 16],
            chroma: [u, 0.85 * v].map(|channel| chroma.map(|weight| weight * channel)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A gray picture that is as wide as it is high.
    fn gray(size: usize, level: impl FnMut(usize) -> u8) -> [Plane; 3] {
        let chroma = || Plane {
            pixels: vec![128; size * size / 4],
            stride: size / 2,
        };
        let luma = Plane {
            pixels: (0..size * size).map(level).collect(),
            stride: size,
        };
        [luma, chroma(), chroma()]
    }

    #[test]
    fn errors_hide_in_busy_places() {
        let mut noise = 1u32;
        let picture = gray(256, |i| {
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let is_busy = i % 256 >= 136;
            128 + if is_busy { (noise >> 26) as u8 } else { 0 }
        });
        let visibility = measure(&picture);
        for (i, v) in visibility.iter().enumerate() {
            match i % 16 {
                0..=5 => assert!((0.9..1.1).contains(&v.threshold), "{i}: {}", v.threshold),
                10.. => assert!((1.5..4.0).contains(&v.threshold), "{i}: {}", v.threshold),
                _ => {}
            }
        }
        // The noise begins in the middle of this macroblock.
        let blocks = visibility[8].blocks;
        assert!(blocks[0] > 1.0 && blocks[3] < 1.0, "{blocks:?}");
    }

    #[test]
    fn errors_show_more_in_dark_places() {
        let [dark, bright] = [40, 200].map(|level| measure(&gray(32, |_| level))[0].threshold);
        assert!(dark < bright);
    }

    #[test]
    fn segments_hold_macroblocks_with_similar_steps() {
        let steps = [5.0, 40.0, 5.2, 100.0, 40.2, 4.9];
        let segments = Segments::new(&steps, 4);
        assert_eq!(segments.map, [0, 1, 0, 2, 1, 0]);
        let found: Vec<_> = segments
            .quantizers
            .iter()
            .map(|&q| AC_STEPS[q as usize])
            .collect();
        assert_eq!(found, [5, 40, 100]);
    }

    #[test]
    fn quantizers_have_the_closest_step() {
        for (quantizer, &step) in AC_STEPS.iter().enumerate() {
            assert_eq!(quantizer_for(step.into()), quantizer as i32);
        }
        assert_eq!(quantizer_for(1.0), 0);
        assert_eq!(quantizer_for(1000.0), 127);
    }
}
