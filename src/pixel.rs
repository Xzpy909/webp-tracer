//! Arithmetic on pixels packed as `0xAARRGGBB`, one byte per channel.

pub const OPAQUE_BLACK: u32 = 0xff00_0000;

pub const fn alpha(p: u32) -> usize {
    (p >> 24) as usize
}
pub const fn red(p: u32) -> usize {
    (p >> 16 & 0xff) as usize
}
pub const fn green(p: u32) -> usize {
    (p >> 8 & 0xff) as usize
}
pub const fn blue(p: u32) -> usize {
    (p & 0xff) as usize
}

/// Subtracts each channel modulo 256.
#[inline]
pub const fn sub(a: u32, b: u32) -> u32 {
    // The ones placed between the channels absorb the borrows.
    let alpha_green = (a | 0x00ff_00ff).wrapping_sub(b & 0xff00_ff00) & 0xff00_ff00;
    let red_blue = (a | 0xff00_ff00).wrapping_sub(b & 0x00ff_00ff) & 0x00ff_00ff;
    alpha_green | red_blue
}

/// Adds each channel modulo 256.
#[inline]
pub const fn add(a: u32, b: u32) -> u32 {
    let alpha_green = (a & 0xff00_ff00).wrapping_add(b & 0xff00_ff00) & 0xff00_ff00;
    let red_blue = (a & 0x00ff_00ff).wrapping_add(b & 0x00ff_00ff) & 0x00ff_00ff;
    alpha_green | red_blue
}

/// Averages each channel, rounding down.
#[inline]
pub const fn average(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xfefe_fefe) >> 1) + (a & b)
}

/// The sum over the channels of the absolute differences.
#[inline]
pub fn distance(a: u32, b: u32) -> u32 {
    Wide::new(a).distance(Wide::new(b))
}

/// The four channels of a pixel with space above each of them, to work on all of them at once.
#[derive(Clone, Copy)]
pub struct Wide(u64);

/// The same value for all the channels of a [`Wide`].
const fn all(value: u64) -> u64 {
    value * 0x0001_0001_0001_0001
}

impl Wide {
    #[inline(always)]
    pub fn new(p: u32) -> Self {
        let p = u64::from(p);
        let halves = (p | p << 16) & 0x0000_ffff_0000_ffff;
        Wide((halves | halves << 8) & all(0xff))
    }

    #[inline(always)]
    pub fn pack(self) -> u32 {
        let halves = (self.0 | self.0 >> 8) & 0x0000_ffff_0000_ffff;
        (halves | halves >> 16) as u32
    }

    /// Adds each channel modulo 256.
    #[inline(always)]
    pub fn add(self, other: Wide) -> Self {
        Wide((self.0 + other.0) & all(0xff))
    }

    /// Averages each channel, rounding down.
    #[inline(always)]
    pub fn average(self, other: Wide) -> Self {
        Wide((self.0 + other.0) >> 1 & all(0xff))
    }

    /// The sum over the channels of the absolute differences.
    #[inline(always)]
    pub fn distance(self, other: Wide) -> u32 {
        let differences = self.0 + all(256) - other.0;
        let is_negative = !(differences >> 8) & all(1);
        let sizes = (differences & all(0xff) ^ (is_negative * 0xff)) + is_negative;
        // The highest channel of the product is the sum of all of them.
        (sizes.wrapping_mul(all(1)) >> 48) as u32
    }

    /// This pixel if the condition holds, and otherwise the other one.
    ///
    /// Without a branch, for conditions that are hard to guess.
    #[inline(always)]
    pub fn if_or(self, condition: bool, other: Wide) -> Self {
        let mask = u64::from(condition).wrapping_neg();
        Wide(other.0 ^ ((self.0 ^ other.0) & mask))
    }

    /// Subtracts 256 from each channel and clamps it to a byte. The channels have to be less
    /// than 768.
    #[inline(always)]
    fn clamp_above_256(self) -> Self {
        // From 256 to 511 the lowest byte is right, and from 512 on it has to be 255.
        let is_right = self.0 >> 8 & all(1);
        let is_large = self.0 >> 9 & all(1);
        Wide(self.0 & (is_right * 0xff) | (is_large * 0xff))
    }

    /// The sum of this pixel and `a` minus `b`, clamped for each channel.
    #[inline(always)]
    pub fn gradient(self, a: Wide, b: Wide) -> Self {
        Wide(self.0 + a.0 + all(256) - b.0).clamp_above_256()
    }

    /// This pixel plus half of what it differs from the other, clamped for each channel.
    ///
    /// The halves are rounded towards zero.
    #[inline(always)]
    pub fn half_gradient(self, other: Wide) -> Self {
        let differences = self.0 + all(256) - other.0;
        let is_negative = !(differences >> 8) & all(1);
        // Half of 256 and of the difference.
        let halves = (differences + is_negative) >> 1 & all(0x1ff);
        Wide(self.0 + halves + all(128)).clamp_above_256()
    }
}

/// Turns pixels into bytes of red, green and blue, for numbers with red in the lowest byte.
///
/// Only references to arrays of a fixed size, and no inlining, because then the compiler finds
/// good vector instructions. This goes for [`store_rgba`] as well.
#[inline(never)]
pub fn store_rgb(pixels: &[u32; 32], out: &mut [u8; 3 * 32]) {
    for (out, pixels) in out.chunks_exact_mut(12).zip(pixels.chunks_exact(4)) {
        // Four pixels at a time, which take three numbers of 32 bits without their alpha.
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| u64::from(pixels[i] & 0x00ff_ffff));
        out[..8].copy_from_slice(&(a | b << 24 | c << 48).to_le_bytes());
        out[8..].copy_from_slice(&((c >> 16 | d << 8) as u32).to_le_bytes());
    }
}

/// Turns pixels into bytes of red, green, blue and alpha, for numbers with red in the lowest byte.
#[inline(never)]
pub fn store_rgba(pixels: &[u32; 32], out: &mut [u8; 4 * 32]) {
    for (out, pixel) in out.chunks_exact_mut(4).zip(pixels) {
        out.copy_from_slice(&pixel.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks pixels made of every pair of values, with a third one that depends on them.
    fn check(result: impl Fn([Wide; 3]) -> Wide, expected: impl Fn(i32, i32, i32) -> i32) {
        for [a, b, c] in pixels() {
            let wanted = std::array::from_fn(|i| {
                expected(a[i].into(), b[i].into(), c[i].into()).clamp(0, 255) as u8
            });
            let result = result([a, b, c].map(|p| Wide::new(u32::from_le_bytes(p))));
            assert_eq!(result.pack().to_le_bytes(), wanted, "{a:?} {b:?} {c:?}");
        }
    }

    fn pixels() -> impl Iterator<Item = [[u8; 4]; 3]> {
        (0..1u32 << 16).map(|i| {
            [
                [i, i >> 8, !i, i.wrapping_mul(31)].map(|x| x as u8),
                [i >> 8, i, i.wrapping_mul(77) >> 3, i >> 4].map(|x| x as u8),
                [i >> 5, i.wrapping_mul(13) >> 4, 255, 0].map(|x| x as u8),
            ]
        })
    }

    #[test]
    fn channels_do_not_mix() {
        check(|[a, b, _]| a.add(b), |a, b, _| (a + b) % 256);
        check(|[a, b, _]| a.average(b), |a, b, _| (a + b) / 2);
        check(|[a, b, c]| a.gradient(b, c), |a, b, c| a + b - c);
        check(|[a, b, _]| a.half_gradient(b), |a, b, _| a + (a - b) / 2);
        check(|[a, b, _]| a.if_or(true, b), |a, _, _| a);
        check(|[a, b, _]| a.if_or(false, b), |_, b, _| b);
    }

    #[test]
    fn distances_count_all_channels() {
        for [a, b, _] in pixels() {
            let wanted: u32 = (0..4).map(|i| u32::from(a[i].abs_diff(b[i]))).sum();
            assert_eq!(
                distance(u32::from_le_bytes(a), u32::from_le_bytes(b)),
                wanted
            );
        }
    }
}
