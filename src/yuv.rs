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
        let [near, far] = chroma_rows(y, chroma_height);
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

/// The pixels of an image, with the last ones repeated beyond the edges.
struct Source<'a> {
    pixels: &'a [u8],
    width: usize,
    height: usize,
    bytes_per_pixel: usize,
}

impl Source<'_> {
    fn is_gray(&self) -> bool {
        let mut pixels = self.pixels.chunks_exact(self.bytes_per_pixel);
        pixels.all(|p| p[0] == p[1] && p[1] == p[2])
    }

    /// Row `y` of red, green, blue and alpha.
    fn load(&self, y: usize, rows: &mut [Vec<f32>; 4]) {
        let row_length = self.width * self.bytes_per_pixel;
        let row = &self.pixels[y.min(self.height - 1) * row_length..][..row_length];
        for (channel, values) in rows.iter_mut().enumerate().take(self.bytes_per_pixel) {
            let pixels = row.chunks_exact(self.bytes_per_pixel);
            for (value, pixel) in values.iter_mut().zip(pixels) {
                *value = pixel[channel].into();
            }
            let last = values[self.width - 1];
            values[self.width..].fill(last);
        }
    }
}

/// How much each color adds to the brightness.
const BRIGHTNESS: [f32; 3] = [0.2126, 0.7152, 0.0722];
/// How much a step of luma adds to each color.
const LUMA_SCALE: f32 = 1.164;

/// The light of a color from 0 to 255. This is close to the curve of sRGB and quick to work out.
#[inline(always)]
pub fn light(color: f32) -> f32 {
    let c = color.clamp(0.0, 255.0) * (1.0 / 255.0);
    ((0.305_306 * c + 0.682_171) * c + 0.012_523) * c
}

/// How much light a small step of a color adds. Beyond the limits, where a step adds nothing, this
/// is the value at the limit, so that dividing by it never goes too far.
#[inline(always)]
pub fn slope(color: f32) -> f32 {
    let c = color.clamp(0.0, 255.0) * (1.0 / 255.0);
    ((0.915_918 * c + 1.364_342) * c + 0.012_523) * (1.0 / 255.0)
}

/// Red, green and blue for luma, and for U and V around zero.
#[inline(always)]
pub fn colors(luma: f32, u: f32, v: f32) -> [f32; 3] {
    let gray = LUMA_SCALE * (luma - 16.0);
    [
        gray + 1.596 * v,
        gray - 0.391 * u - 0.813 * v,
        gray + 2.018 * u,
    ]
}

/// The luma of a color on its own, from 16 to 235 as BT.601 says.
#[inline(always)]
fn plain_luma([red, green, blue]: [f32; 3]) -> f32 {
    16.0 + 0.256_788 * red + 0.504_129 * green + 0.097_906 * blue
}

/// Moves luma towards what gives a pixel the brightness of its color, with this chroma.
#[inline(always)]
fn fit_luma(rgb: [f32; 3], luma: f32, u: f32, v: f32) -> f32 {
    let decoded = colors(luma, u, v);
    let mut missing = 0.0;
    let mut gain = 0.0;
    for c in 0..3 {
        missing += BRIGHTNESS[c] * (light(rgb[c]) - light(decoded[c]));
        gain += BRIGHTNESS[c] * slope(decoded[c]);
    }
    (luma + missing / (LUMA_SCALE * gain)).clamp(0.0, 255.0)
}

/// The rows of chroma for a row of pixels: the closest one, and the next one to blend it with.
fn chroma_rows(y: usize, chroma_height: usize) -> [usize; 2] {
    let near = y / 2;
    let far = if y % 2 == 0 {
        near.saturating_sub(1)
    } else {
        (near + 1).min(chroma_height - 1)
    };
    [near, far]
}

/// Doubles the width of a chroma row like `upsample`, but without rounding.
#[inline]
fn blend(near: impl Fn(usize) -> f32, far: impl Fn(usize) -> f32, out: &mut [f32]) {
    let last = out.len() / 2 - 1;
    let sample = |x: usize| 0.75 * near(x) + 0.25 * far(x);
    let mut before = sample(0);
    let mut own = before;
    for (x, out) in out.chunks_exact_mut(2).enumerate() {
        let after = sample((x + 1).min(last));
        out[0] = 0.75 * own + 0.25 * before;
        out[1] = 0.75 * own + 0.25 * after;
        (before, own) = (own, after);
    }
}

/// Chroma of half the size, with U and V around zero.
struct Chroma {
    planes: [Vec<f32>; 2],
    width: usize,
}

impl Chroma {
    fn load(planes: &[Plane]) -> Self {
        let load = |i: usize| planes[i].pixels.iter().map(|&p| f32::from(p) - 128.0);
        Chroma {
            planes: [0, 1].map(|i| load(i).collect()),
            width: planes[0].stride,
        }
    }

    fn height(&self) -> usize {
        self.planes[0].len() / self.width
    }

    /// The average colors of the pixels under each sample.
    fn average(source: &Source, width: usize, height: usize) -> Self {
        let mut chroma = Chroma {
            planes: [(); 2].map(|_| Vec::with_capacity(width * height)),
            width,
        };
        let mut rows = [(); 2].map(|_| [(); 4].map(|_| vec![255.0; 2 * width]));
        for y in 0..height {
            source.load(2 * y, &mut rows[0]);
            source.load(2 * y + 1, &mut rows[1]);
            for x in (0..2 * width).step_by(2) {
                let mut sums = [0.0; 4];
                for [red, green, blue, alpha] in &rows {
                    for x in [x, x + 1] {
                        // What shows less counts less.
                        sums[0] += alpha[x] * red[x];
                        sums[1] += alpha[x] * green[x];
                        sums[2] += alpha[x] * blue[x];
                        sums[3] += alpha[x];
                    }
                }
                let [r, g, b] = [0, 1, 2].map(|c| sums[c] / sums[3].max(1.0));
                let [u, v] = &mut chroma.planes;
                u.push(-0.148_223 * r - 0.290_993 * g + 0.439_216 * b);
                v.push(0.439_216 * r - 0.367_788 * g - 0.071_427 * b);
            }
        }
        chroma
    }

    /// Row `y` of the chroma that the decoder will have for the pixels.
    fn blend(&self, y: usize, rows: &mut [Vec<f32>; 2]) {
        let [near, far] = chroma_rows(y, self.height());
        for (row, plane) in rows.iter_mut().zip(&self.planes) {
            let [near, far] = [near, far].map(|y| &plane[y * self.width..][..self.width]);
            blend(|x| near[x], |x| far[x], row);
        }
    }

    /// Moves each sample so that the light of its pixels gets the right color.
    ///
    /// Next to a sharp edge between colors, the average of the pixels is far from that.
    fn improve(&self, source: &Source) -> Self {
        let width = self.width;
        let mut planes = self.planes.clone();
        let mut rgba = [(); 4].map(|_| vec![255.0; 2 * width]);
        let mut chroma = [(); 2].map(|_| vec![0.0; 2 * width]);
        // For the pixels of each sample: what is missing in red and in blue compared to green, and
        // how much light a step of each color adds.
        let mut sums = vec![[[0.0; 8]; 5]; width / 8];
        for y in 0..self.height() {
            sums.fill([[0.0; 8]; 5]);
            for y in [2 * y, 2 * y + 1] {
                source.load(y, &mut rgba);
                self.blend(y, &mut chroma);
                for (at, sums) in (0..2 * width).step_by(16).zip(&mut sums) {
                    let [red, green, blue, alpha] = rgba.each_ref().map(|row| sixteen(row, at));
                    let [u, v] = chroma.each_ref().map(|row| sixteen(row, at));
                    let mut terms = [[0.0; 16]; 5];
                    for i in 0..16 {
                        let rgb = [red[i], green[i], blue[i]];
                        let decoded = colors(plain_luma(rgb), u[i], v[i]);
                        let [sr, sg, sb] =
                            [slope(decoded[0]), slope(decoded[1]), slope(decoded[2])];
                        let mr = light(rgb[0]) - light(decoded[0]);
                        let mg = light(rgb[1]) - light(decoded[1]);
                        let mb = light(rgb[2]) - light(decoded[2]);
                        // Luma will take care of the brightness.
                        let step = (BRIGHTNESS[0] * mr + BRIGHTNESS[1] * mg + BRIGHTNESS[2] * mb)
                            / (BRIGHTNESS[0] * sr + BRIGHTNESS[1] * sg + BRIGHTNESS[2] * sb);
                        let missing = mg - step * sg;
                        terms[0][i] = mr - step * sr - missing;
                        terms[1][i] = mb - step * sb - missing;
                        terms[2][i] = sr;
                        terms[3][i] = sg;
                        terms[4][i] = sb;
                    }
                    for (sums, terms) in sums.iter_mut().zip(&terms) {
                        for i in 0..8 {
                            sums[i] +=
                                alpha[2 * i] * terms[2 * i] + alpha[2 * i + 1] * terms[2 * i + 1];
                        }
                    }
                }
            }
            for (block, [red, blue, r, g, b]) in sums.iter().enumerate() {
                let at = y * width + 8 * block;
                let [us, vs] = planes.each_mut().map(|plane| &mut plane[at..at + 8]);
                for i in 0..8 {
                    // Steps of U and V change red by a and b, and blue by c and d.
                    let (a, d) = (0.391 * g[i], 0.813 * g[i]);
                    let (b, c) = (1.596 * r[i] + d, 2.018 * b[i] + a);
                    // Zero only if none of the pixels show.
                    let determinant = (b * c - a * d).max(f32::MIN_POSITIVE);
                    let du = (b * blue[i] - d * red[i]) / determinant;
                    let dv = (c * red[i] - a * blue[i]) / determinant;
                    // A bit less than that, because the neighbours move as well.
                    us[i] = (us[i] + (0.9 * du).clamp(-32.0, 32.0)).clamp(-112.0, 112.0);
                    vs[i] = (vs[i] + (0.9 * dv).clamp(-32.0, 32.0)).clamp(-112.0, 112.0);
                }
            }
        }
        Chroma { planes, width }
    }
}

/// Sixteen values of a row. The compiler does better with arrays of a fixed size.
#[inline(always)]
fn sixteen(row: &[f32], at: usize) -> [f32; 16] {
    let mut values = [0.0; 16];
    values.copy_from_slice(&row[at..at + 16]);
    values
}

/// Turns the pixels of an image into planes, repeating the last ones up to whole macroblocks.
///
/// Chroma has half the size, so it cannot follow sharp edges between colors. Luma can still give
/// every pixel the right brightness, which is what the eye sees best.
///
/// The color of fully transparent pixels does not matter, so they get one that is easy to code.
pub fn from_rgb(pixels: &[u8], width: usize, height: usize, bytes_per_pixel: usize) -> [Plane; 3] {
    let source = Source {
        pixels,
        width,
        height,
        bytes_per_pixel,
    };
    let (w, h) = (width.div_ceil(16) * 8, height.div_ceil(16) * 8);
    let mut chroma = Chroma::average(&source, w, h);
    let is_gray = source.is_gray();
    if !is_gray {
        for _ in 0..2 {
            chroma = chroma.improve(&source);
        }
    }
    let [u, v] = chroma.planes.each_mut().map(|plane| {
        let pixels: Vec<u8> = plane.iter().map(|c| (c + 128.5) as u8).collect();
        for (value, &pixel) in plane.iter_mut().zip(&pixels) {
            *value = f32::from(pixel) - 128.0;
        }
        Plane { pixels, stride: w }
    });

    let mut luma = Vec::with_capacity(4 * w * h);
    let mut rgba = [(); 4].map(|_| vec![255.0; 2 * w]);
    let mut rows = [(); 2].map(|_| vec![0.0; 2 * w]);
    for y in 0..2 * h {
        source.load(y, &mut rgba);
        chroma.blend(y, &mut rows);
        for at in (0..2 * w).step_by(16) {
            let [red, green, blue, _] = rgba.each_ref().map(|row| sixteen(row, at));
            let [u, v] = rows.each_ref().map(|row| sixteen(row, at));
            let mut fitted = [0.0; 16];
            for i in 0..16 {
                let rgb = [red[i], green[i], blue[i]];
                let once = fit_luma(rgb, plain_luma(rgb), u[i], v[i]);
                fitted[i] = fit_luma(rgb, once, u[i], v[i]);
            }
            luma.extend(fitted.map(|value| (value + 0.5) as u8));
        }
    }
    let luma = Plane {
        pixels: luma,
        stride: 2 * w,
    };
    let mut planes = [luma, u, v];
    if bytes_per_pixel == 4 {
        let alpha = |x: usize, y: usize| {
            pixels[(y.min(height - 1) * width + x.min(width - 1)) * bytes_per_pixel + 3]
        };
        for (channel, plane) in planes.iter_mut().enumerate() {
            let scale = if channel == 0 { 1 } else { 2 };
            flatten_hidden(plane, 16 / scale, |x, y| {
                (0..scale).any(|dy| (0..scale).any(|dx| alpha(x * scale + dx, y * scale + dy) > 0))
            });
        }
    }
    planes
}

/// Moves luma so that errors in the chroma do not change how bright the pixels are.
pub fn compensate_luma(source: &[Plane; 3], decoded: &[Plane; 3]) -> Plane {
    let stride = source[0].stride;
    let [wanted, got] = [source, decoded].map(|planes| Chroma::load(&planes[1..]));
    let mut rows = [(); 2].map(|_| [(); 2].map(|_| vec![0.0; stride]));
    let mut pixels = Vec::with_capacity(source[0].pixels.len());
    for (y, luma) in source[0].pixels.chunks_exact(stride).enumerate() {
        wanted.blend(y, &mut rows[0]);
        got.blend(y, &mut rows[1]);
        for (at, luma) in (0..stride).step_by(16).zip(luma.chunks_exact(16)) {
            let [[u, v], [new_u, new_v]] = rows
                .each_ref()
                .map(|rows| rows.each_ref().map(|row| sixteen(row, at)));
            let mut fitted = [0; 16];
            for i in 0..16 {
                let luma = f32::from(luma[i]);
                let rgb = colors(luma, u[i], v[i]);
                fitted[i] = (fit_luma(rgb, luma, new_u[i], new_v[i]) + 0.5) as u8;
            }
            pixels.extend(fitted);
        }
    }
    Plane { pixels, stride }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The gray level that is as bright as a pixel.
    fn gray_level(pixel: &[u8]) -> f32 {
        let brightness: f32 = (0..3).map(|c| BRIGHTNESS[c] * light(pixel[c].into())).sum();
        let (mut low, mut high) = (0.0, 255.0);
        for _ in 0..12 {
            let middle = (low + high) / 2.0;
            if light(middle) < brightness {
                low = middle;
            } else {
                high = middle;
            }
        }
        low
    }

    /// The largest difference in brightness between an image and its planes.
    fn worst_error(pixels: &[u8], planes: &[Plane; 3], width: usize) -> f32 {
        let mut decoded = vec![0; pixels.len()];
        write_rgb(planes, width, pixels.len() / width / 3, &mut decoded, 3);
        let pairs = pixels.chunks_exact(3).zip(decoded.chunks_exact(3));
        let errors = pairs.map(|(a, b)| (gray_level(a) - gray_level(b)).abs());
        errors.fold(0.0, f32::max)
    }

    #[test]
    fn gray_stays_gray() {
        let level = |i: usize| ((i * 37) ^ (i / 64 * 11)) as u8;
        let pixels: Vec<u8> = (0..64 * 48).flat_map(|i| [level(i); 3]).collect();
        let planes = from_rgb(&pixels, 64, 48, 3);
        assert!(planes[1].pixels.iter().all(|&u| u == 128));
        assert!(planes[2].pixels.iter().all(|&v| v == 128));
        assert!(worst_error(&pixels, &planes, 64) < 1.5);
    }

    #[test]
    fn edges_between_colors_keep_their_brightness() {
        // Without black, as luma cannot go low enough to make it dark next to strong colors.
        let colors: Vec<[u8; 3]> = (1..27)
            .map(|i| [i % 3, i / 3 % 3, i / 9].map(|level| [0, 128, 255][level]))
            .collect();
        for a in &colors {
            for b in &colors {
                // Lines of one pixel, diagonal ones that are wider, and a corner.
                let is_first = |x: usize, y: usize| match (x / 16, y / 16) {
                    (0, 0) => x % 4 == 1,
                    (0, _) => y % 6 == 3,
                    (_, 0) => (x + y) % 8 < 3,
                    _ => x > 21 && y > 22,
                };
                let pixels: Vec<u8> = (0..32 * 32)
                    .flat_map(|i| if is_first(i % 32, i / 32) { *a } else { *b })
                    .collect();
                // With the usual formula for luma, this goes up to 75.
                let error = worst_error(&pixels, &from_rgb(&pixels, 32, 32, 3), 32);
                assert!(error < 40.0, "{a:?} {b:?}: {error}");
            }
        }
    }

    #[test]
    fn luma_makes_up_for_errors_in_chroma() {
        let color = |i: usize| [180 + (i % 32) as u8, 120, 40 + (i / 32) as u8];
        let pixels: Vec<u8> = (0..32 * 32).flat_map(color).collect();
        let source = from_rgb(&pixels, 32, 32, 3);
        let mut decoded = from_rgb(&pixels, 32, 32, 3);
        for plane in &mut decoded[1..] {
            plane.pixels.iter_mut().for_each(|value| *value -= 12);
        }
        let before = worst_error(&pixels, &decoded, 32);
        decoded[0] = compensate_luma(&source, &decoded);
        let after = worst_error(&pixels, &decoded, 32);
        assert!(before > 4.0 && after < 2.0, "{before} {after}");
    }

    #[test]
    fn colors_of_hidden_pixels_do_not_matter() {
        let planes = [[0, 0, 0], [255, 0, 90]].map(|hidden| {
            let pixel = |i: usize| match (i % 40, i / 40) {
                (x, y) if x + y > 45 => [hidden[0], hidden[1], hidden[2], 0],
                (x, y) => [x as u8 * 6, 200, y as u8 * 5, if x > 30 { 90 } else { 255 }],
            };
            let pixels: Vec<u8> = (0..40 * 40).flat_map(pixel).collect();
            from_rgb(&pixels, 40, 40, 4)
        });
        for (a, b) in planes[0].iter().zip(&planes[1]) {
            assert!(a.pixels == b.pixels);
        }
    }
}
