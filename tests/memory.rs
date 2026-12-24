//! Encoding must not take much memory. This test is on its own because it measures its process.

#![cfg(target_os = "linux")]

use webp_tracer::{decode, encode, encode_lossy, ColorType, Effort};

/// The most memory that this process has had so far, in bytes.
fn peak_memory() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"));
    let kilobytes = line.unwrap().trim().trim_end_matches(" kB");
    kilobytes.parse::<u64>().unwrap() * 1024
}

#[test]
fn encoding_takes_little_memory() {
    // Noise is the worst case, because every pixel is coded on its own.
    let (width, height) = (1500, 1400);
    let mut noise = 1u32;
    let pixels: Vec<u8> = (0..width * height * 3)
        .map(|_| {
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (noise >> 24) as u8
        })
        .collect();

    let before = peak_memory();
    let per_pixel = || (peak_memory() - before) / u64::from(width * height);
    // Lossy goes first because it takes less, and the peak never goes down.
    encode_lossy(
        &pixels,
        width,
        height,
        ColorType::Rgb8,
        90.0,
        Effort::Default,
    )
    .unwrap();
    assert!(per_pixel() < 13, "{} bytes per pixel", per_pixel());

    let file = encode(&pixels, width, height, ColorType::Rgb8, Effort::Default).unwrap();
    assert!(per_pixel() < 20, "{} bytes per pixel", per_pixel());
    assert!(decode(&file).unwrap().pixels == pixels, "pixels changed");
}
