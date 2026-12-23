//! Every pixel must survive being encoded and decoded again.

mod support;

use std::path::Path;
use std::process::Command;
use webp_tracer::{encode, ColorType, Effort, EncodeError, MAX_DIMENSION};

const EFFORTS: [Effort; 3] = [Effort::Fast, Effort::Default, Effort::Best];

struct Image {
    name: String,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

/// A small random number generator (xorshift), so that failures can be repeated.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }

    fn below(&mut self, limit: u32) -> u32 {
        self.next() % limit
    }
}

fn image(name: &str, width: u32, height: u32, mut f: impl FnMut(u32, u32) -> [u8; 4]) -> Image {
    Image {
        name: format!("{name}_{width}x{height}"),
        width,
        height,
        rgba: (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .flat_map(|(x, y)| f(x, y))
            .collect(),
    }
}

fn images() -> Vec<Image> {
    let mut random = Random(0x5eed_1234_5678_9abc);
    let mut list = Vec::new();

    // Sizes around the edges of tiles, packed palettes and single rows or columns.
    for (w, h) in [
        (1, 1),
        (1, 9),
        (9, 1),
        (2, 2),
        (7, 5),
        (16, 16),
        (17, 33),
        (1, 300),
        (300, 1),
    ] {
        list.push(image("noise", w, h, |_, _| random.next().to_le_bytes()));
        list.push(image("flat", w, h, |_, _| [12, 34, 56, 255]));
        list.push(image("ramp", w, h, |x, y| {
            [x as u8, y as u8, (x + y) as u8, 255]
        }));
    }
    for colors in [1, 2, 3, 4, 5, 16, 17, 255, 256, 257] {
        let palette: Vec<[u8; 4]> = (0..colors)
            .map(|i| [i as u8, (i >> 8) as u8 + 7, 200 - (i % 200) as u8, 255])
            .collect();
        list.push(image(&format!("colors{colors}"), 61, 47, |x, y| {
            let index = if x + 61 * y < colors {
                x + 61 * y
            } else {
                random.below(colors)
            };
            palette[index as usize]
        }));
    }
    list.push(image("transparent_colors", 70, 40, |x, y| {
        [
            (x * 3) as u8,
            (y * 5) as u8,
            random.below(4) as u8,
            if x > 30 { 0 } else { 255 },
        ]
    }));
    list.push(image("soft_alpha", 90, 64, |x, y| {
        [200, x as u8, 90, (x * y / 23) as u8]
    }));
    list.push(image("smooth_noisy", 200, 150, |x, y| {
        let base = 90.0 + 60.0 * (f64::from(x) / 31.0).sin() + 40.0 * (f64::from(y) / 17.0).cos();
        let mut c = |scale: f64| (base * scale + f64::from(random.below(9))) as u8;
        [c(1.0), c(0.8), c(1.2), 255]
    }));
    list.push(image("gray_page", 230, 310, |x, y| {
        let ink = (x / 7 + y / 11) % 5 == 0 || (x * x + y * y) % 97 < 9;
        let v = if ink { 20 } else { 235 + (y % 13) as u8 };
        [v, v, v, 255]
    }));
    // Different kinds of content next to each other, so that several code groups pay off.
    list.push(image("mixed", 320, 256, |x, y| match (x / 160, y / 128) {
        (0, 0) => [255, 255, 255, 255],
        (1, 0) => random.next().to_le_bytes(),
        (0, _) => [(x + y) as u8, (x * 2) as u8, y as u8, 255],
        _ => [[10, 20, 30, 255], [200, 100, 0, 255], [0, 0, 0, 0]][(x / 3 * (y / 5) % 3) as usize],
    }));
    // Long runs, and repeats at distances with and without a short code.
    list.push(image("one_color_large", 700, 500, |x, y| {
        if (x, y) == (400, 300) {
            [1, 2, 3, 255]
        } else {
            [9, 9, 9, 255]
        }
    }));
    let strip: Vec<[u8; 4]> = (0..1000).map(|_| random.next().to_le_bytes()).collect();
    list.push(image("repeats", 256, 100, |x, y| {
        strip[((x + 256 * y) % 1000) as usize]
    }));
    // Very uneven counts, which need the limit on the code lengths.
    list.push(image("skewed", 600, 400, |_, _| {
        let v = random.next().leading_zeros() as u8;
        let w = random.next().trailing_zeros() as u8;
        [v * 8, w * 7, v ^ w, 255]
    }));
    for i in 0..40 {
        let (w, h) = (1 + random.below(90), 1 + random.below(90));
        let limits: [u32; 4] = std::array::from_fn(|_| 1 << random.below(9));
        let (cell, seed) = (1 + random.below(12), u64::from(random.next()) + 1);
        list.push(image(&format!("random{i}"), w, h, |x, y| {
            let mut r = Random(seed + u64::from(((x / cell) << 8) | (y / cell)) * 0x9e37_79b9);
            r.next();
            limits.map(|limit| r.below(limit) as u8)
        }));
    }
    list
}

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
    let (width, height, has_alpha, rgba) = support::decode(&file);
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

#[test]
fn every_pixel_survives() {
    for image in images() {
        for effort in EFFORTS {
            check(&image, effort);
        }
    }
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
