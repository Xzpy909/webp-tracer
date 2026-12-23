//! Every pixel must survive being encoded.

use crate::images::{image, images, Image};
use crate::reference_decoder;
use std::path::Path;
use std::process::Command;
use webp_tracer::{encode, ColorType, Effort, EncodeError, MAX_DIMENSION};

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
            EncodeError::InvalidDimensions { width, height }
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
