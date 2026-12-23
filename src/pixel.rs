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
    let (a, b) = (a.to_le_bytes(), b.to_le_bytes());
    (0..4).map(|i| u32::from(a[i].abs_diff(b[i]))).sum()
}

/// Combines the channels of three pixels one by one, clamping each result to a byte.
#[inline]
pub fn map3(a: u32, b: u32, c: u32, f: impl Fn(i32, i32, i32) -> i32) -> u32 {
    let (a, b, c) = (a.to_le_bytes(), b.to_le_bytes(), c.to_le_bytes());
    u32::from_le_bytes(std::array::from_fn(|i| {
        f(a[i].into(), b[i].into(), c[i].into()).clamp(0, 255) as u8
    }))
}
