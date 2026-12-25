//! Every pixel must survive being encoded.

use crate::images::{image, images, Image};
use crate::reference_decoder;
use std::path::Path;
use std::process::Command;
use webp_tracer::{decode, encode, encode_lossy, ColorType, Effort, EncodeError, MAX_DIMENSION};

const EFFORTS: [Effort; 3] = [Effort::Fast, Effort::Default, Effort::Best];

fn check(image: &Image, effort: Effort) -> Vec<u8> {
    let name = &image.name;
    let file = encode(
        &image.rgba,
        image.width,
        image.height,
        ColorType::Rgba8,
        effort,
    )
    .unwrap();
    let (width, height, has_alpha, rgba) = reference_decoder::decode(&file);
    assert_eq!(
        (width, height),
        (image.width, image.height),
        "{name} {effort:?}"
    );
    assert!(rgba == image.rgba, "{name} {effort:?}: pixels changed");
    let transparent = image.rgba.chunks_exact(4).any(|p| p[3] != 255);
    assert_eq!(has_alpha, transparent, "{name} {effort:?}");
    file
}

fn check_all(effort: Effort) {
    for image in images() {
        check(&image, effort);
    }
}

#[test]
fn every_pixel_survives_fast() {
    check_all(Effort::Fast);
}

#[test]
fn every_pixel_survives_default() {
    check_all(Effort::Default);
}

#[test]
fn every_pixel_survives_best() {
    check_all(Effort::Best);
}

#[test]
fn rgb_input_matches_opaque_rgba() {
    let rgb: Vec<u8> = (0..30 * 20 * 3).map(|i| (i * i / 7) as u8).collect();
    let rgba: Vec<u8> = rgb
        .chunks(3)
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect();
    for effort in EFFORTS {
        let a = encode(&rgb, 30, 20, ColorType::Rgb8, effort).unwrap();
        let b = encode(&rgba, 30, 20, ColorType::Rgba8, effort).unwrap();
        assert_eq!(a, b);
    }
}

#[test]
fn the_largest_width_and_height_work() {
    for (width, height) in [(MAX_DIMENSION, 2), (2, MAX_DIMENSION)] {
        let edge = image("edge", width, height, |x, y| {
            [(x ^ y) as u8, (x >> 6) as u8, 3, 255]
        });
        check(&edge, Effort::Default);
    }
}

#[test]
fn bad_input_is_refused() {
    let try_size = |width, height, length| {
        encode(
            &vec![0; length],
            width,
            height,
            ColorType::Rgba8,
            Effort::Fast,
        )
        .unwrap_err()
    };
    for (width, height) in [(0, 1), (1, 0), (MAX_DIMENSION + 1, 1), (1, u32::MAX)] {
        assert_eq!(
            try_size(width, height, 4),
            EncodeError::InvalidDimensions {
                width,
                height,
                max: MAX_DIMENSION
            }
        );
    }
    for actual in [0, 15, 17] {
        let expected = 16;
        assert_eq!(
            try_size(2, 2, actual),
            EncodeError::WrongBufferLength { expected, actual }
        );
    }
}

/// The average squared error of the colors, where they are visible.
fn color_error(image: &Image, decoded: &[u8], bytes_per_pixel: usize) -> f64 {
    let mut sum = 0;
    let mut count = 0;
    let pairs = image
        .rgba
        .chunks_exact(4)
        .zip(decoded.chunks_exact(bytes_per_pixel));
    for (a, b) in pairs.filter(|(a, _)| a[3] > 0) {
        sum += (0..3)
            .map(|i| u64::from(a[i].abs_diff(b[i])).pow(2))
            .sum::<u64>();
        count += 3;
    }
    sum as f64 / f64::from(count.max(1))
}

#[test]
fn lossy_files_decode_to_a_similar_image() {
    for image in images() {
        // Colors that change from pixel to pixel cannot be kept with chroma of half the size.
        let is_smooth = ["flat", "soft_alpha", "gray_page", "one_color", "smooth"]
            .iter()
            .any(|name| image.name.starts_with(name));
        // The page is so busy that errors hardly show, so it gets the largest ones.
        for (quality, limit) in [(0.0, 3000.0), (75.0, 150.0), (100.0, 12.0)] {
            for effort in EFFORTS {
                let (w, h) = (image.width, image.height);
                let file = encode_lossy(&image.rgba, w, h, ColorType::Rgba8, quality, effort);
                let decoded = decode(&file.unwrap()).unwrap();
                let what = format!("{} {quality} {effort:?}", image.name);
                assert_eq!((decoded.width, decoded.height), (w, h), "{what}");
                let has_alpha = image.rgba.chunks_exact(4).any(|p| p[3] != 255);
                assert_eq!(decoded.color_type == ColorType::Rgba8, has_alpha, "{what}");
                if has_alpha {
                    let pairs = image
                        .rgba
                        .chunks_exact(4)
                        .zip(decoded.pixels.chunks_exact(4));
                    assert!(
                        pairs.into_iter().all(|(a, b)| a[3] == b[3]),
                        "{what}: alpha changed"
                    );
                }
                if is_smooth {
                    let size = decoded.color_type.bytes_per_pixel();
                    let error = color_error(&image, &decoded.pixels, size);
                    assert!(error < limit, "{what}: error {error}");
                }
            }
        }
    }
}

/// Each tint is weaker than one step of the average color of a block, so blocks that are rounded
/// on their own would all lose it.
#[test]
fn large_areas_keep_a_faint_tint_at_low_quality() {
    const SIZE: u32 = 256;
    for color in [[54, 60, 55], [60, 56, 52], [120, 124, 130], [206, 200, 196]] {
        let shaded = image("tint", SIZE, SIZE, |x, y| {
            let shade = (6.0 * (x as f32 / 40.0).sin() * (y as f32 / 30.0).cos()) as i32;
            let [r, g, b] = color.map(|c| (c + shade) as u8);
            [r, g, b, 255]
        });
        // How much more red and blue there is than green, on average.
        let tint = |pixels: &[u8], size: usize| {
            let mut sums = [0.0f64; 2];
            for p in pixels.chunks_exact(size) {
                sums[0] += f64::from(p[0]) - f64::from(p[1]);
                sums[1] += f64::from(p[2]) - f64::from(p[1]);
            }
            sums.map(|sum| sum / f64::from(SIZE * SIZE))
        };
        let wanted = tint(&shaded.rgba, 4);
        for effort in EFFORTS {
            let file = encode_lossy(&shaded.rgba, SIZE, SIZE, ColorType::Rgba8, 10.0, effort);
            let decoded = decode(&file.unwrap()).unwrap();
            let found = tint(&decoded.pixels, decoded.color_type.bytes_per_pixel());
            for (wanted, found) in wanted.iter().zip(found) {
                let error = (wanted - found).abs();
                assert!(error < 1.5, "{color:?} {effort:?}: {found} not {wanted}");
            }
        }
    }
}

#[test]
fn bad_lossy_input_is_refused() {
    let try_lossy = |width, quality| {
        let pixels = vec![0; width as usize * 3];
        encode_lossy(&pixels, width, 1, ColorType::Rgb8, quality, Effort::Fast)
    };
    for quality in [-1.0, 100.5, f32::NAN] {
        assert_eq!(try_lossy(1, quality), Err(EncodeError::InvalidQuality));
    }
    assert!(try_lossy(MAX_DIMENSION - 1, 50.0).is_ok());
    let error = try_lossy(MAX_DIMENSION, 50.0).unwrap_err();
    assert!(matches!(
        error,
        EncodeError::InvalidDimensions { max: 16383, .. }
    ));
}

/// Needs `dwebp`: `cargo test -- --ignored`.
#[test]
#[ignore = "needs dwebp from libwebp"]
fn libwebp_decodes_lossy_files_to_the_same_pixels() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    for image in images() {
        for (quality, effort) in [
            (5.0, Effort::Default),
            (60.0, Effort::Best),
            (95.0, Effort::Fast),
        ] {
            let path = dir.join(format!("{}_{quality}.webp", image.name));
            let (w, h) = (image.width, image.height);
            let file = encode_lossy(&image.rgba, w, h, ColorType::Rgba8, quality, effort).unwrap();
            std::fs::write(&path, &file).unwrap();
            let decoded = decode(&file).unwrap();
            let format = match decoded.color_type {
                ColorType::Rgb8 => "-ppm",
                ColorType::Rgba8 => "-pam",
            };
            let output = Command::new("dwebp")
                .args(["-quiet", "-nodither", format, "-o", "-", "--"])
                .arg(&path)
                .output()
                .expect("dwebp should be installed");
            assert!(
                output.status.success(),
                "{}: libwebp refused the file",
                path.display()
            );
            assert!(
                output.stdout.ends_with(&decoded.pixels),
                "{}",
                path.display()
            );
            std::fs::remove_file(path).unwrap();
        }
    }
}

/// Needs `dwebp`, the decoder that comes with libwebp: `cargo test -- --ignored`.
#[test]
#[ignore = "needs dwebp from libwebp"]
fn every_pixel_survives_libwebp() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    for image in images() {
        for effort in EFFORTS {
            let path = dir.join(format!("{}_{effort:?}.webp", image.name));
            let file = encode(
                &image.rgba,
                image.width,
                image.height,
                ColorType::Rgba8,
                effort,
            )
            .unwrap();
            std::fs::write(&path, file).unwrap();
            let output = Command::new("dwebp")
                .args(["-quiet", "-pam", "-o", "-", "--"])
                .arg(&path)
                .output()
                .expect("dwebp should be installed");
            assert!(
                output.status.success(),
                "{}: libwebp refused the file",
                path.display()
            );
            let header = format!(
                "P7\nWIDTH {}\nHEIGHT {}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n",
                image.width, image.height
            );
            let pixels = output.stdout.strip_prefix(header.as_bytes());
            assert!(
                pixels == Some(&image.rgba[..]),
                "{}: pixels changed",
                path.display()
            );
            std::fs::remove_file(path).unwrap();
        }
    }
}
