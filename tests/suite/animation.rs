//! Animations must play the same as in libwebp.

use crate::decoder::{riff, run, write_pam};
use crate::images::{image, Image, Random};
use std::path::{Path, PathBuf};
use webp_tracer::{
    decode, encode, encode_lossy, read_info, Animation, AnimationEncoder, ColorType, Compression,
    DecodeError, Effort, EncodeError, Frame,
};

/// A square that moves over a background, with soft and hard edges and some still frames.
fn moving_square(with_alpha: bool) -> Vec<Image> {
    (0..8u32)
        .map(|i| {
            let step = i / 2 * 9;
            image("square", 75, 53, |x, y| {
                let (dx, dy) = (x.wrapping_sub(5 + step), y.wrapping_sub(3 + step / 2));
                if dx < 20 && dy < 17 {
                    let alpha = if with_alpha && dx < 4 { 90 } else { 255 };
                    [220, (dx * 9) as u8, 40, alpha]
                } else if with_alpha && x > 40 {
                    [0; 4]
                } else {
                    [(x * 2) as u8, (y * 3) as u8, 128, 255]
                }
            })
        })
        .collect()
}

fn encoded(frames: &[Image], compression: Compression) -> Vec<u8> {
    let mut encoder = AnimationEncoder::new(frames[0].width, frames[0].height, 3).unwrap();
    for frame in frames {
        encoder
            .add_frame(&frame.rgba, 40, compression, Effort::Default)
            .unwrap();
    }
    encoder.finish().unwrap()
}

fn decoded(file: &[u8]) -> Vec<Frame> {
    Animation::open(file)
        .unwrap()
        .frames()
        .map(Result::unwrap)
        .collect()
}

/// Compares what is visible. The color of transparent pixels does not matter.
///
/// `tolerance` is for blending over transparency, where libwebp loses a little by rounding.
fn assert_looks_same(a: &[u8], b: &[u8], tolerance: u8, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (a, b)) in a.chunks_exact(4).zip(b.chunks_exact(4)).enumerate() {
        let is_same = a[3] == b[3] && a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= tolerance);
        assert!(
            is_same || (a[3] == 0 && b[3] == 0),
            "{what}: pixel {i} is {a:?}, not {b:?}"
        );
    }
}

#[test]
fn lossless_animations_keep_every_pixel() {
    for with_alpha in [false, true] {
        let images = moving_square(with_alpha);
        let file = encoded(&images, Compression::Lossless);
        let info = read_info(&file).unwrap();
        assert!(info.is_animated);
        assert_eq!((info.width, info.height), (75, 53));
        let animation = Animation::open(&file).unwrap();
        assert_eq!(animation.loop_count(), 3);
        // Every image comes twice, which makes one frame that is shown for longer.
        assert_eq!(animation.frame_count(), 4);
        for (i, frame) in decoded(&file).iter().enumerate() {
            assert_eq!(frame.duration, 80);
            assert_looks_same(&frame.pixels, &images[2 * i].rgba, 0, &format!("frame {i}"));
        }
    }
}

#[test]
fn unchanged_parts_are_not_stored_again() {
    let mut random = Random(0x4242);
    let noise = image("noise", 100, 100, |_, _| random.next().to_le_bytes());
    let mut rgba = noise.rgba.clone();
    rgba[4 * (57 * 100 + 31)] ^= 1;
    let changed = image("noise", 100, 100, |x, y| {
        let at = 4 * (y * 100 + x) as usize;
        rgba[at..at + 4].try_into().unwrap()
    });
    let compression = Compression::Lossless;
    let both = encoded(&[noise, changed], compression);
    assert_eq!(decoded(&both)[1].pixels, rgba);
    let first = Animation::open(&both)
        .unwrap()
        .frames()
        .next()
        .unwrap()
        .unwrap();
    let first = image("noise", 100, 100, |x, y| {
        let at = 4 * (y * 100 + x) as usize;
        first.pixels[at..at + 4].try_into().unwrap()
    });
    let single = encoded(&[first], compression);
    assert!(
        both.len() < single.len() + 100,
        "{} and {}",
        both.len(),
        single.len()
    );
}

/// The mean squared error of the visible pixels. Alpha has to be the same.
fn error(pixels: &[u8], expected: &[u8]) -> f64 {
    let mut sum = 0.0;
    for (a, b) in pixels.chunks_exact(4).zip(expected.chunks_exact(4)) {
        assert_eq!(a[3], b[3], "alpha is kept exactly");
        if b[3] != 0 {
            sum += a
                .iter()
                .zip(b)
                .map(|(a, b)| f64::from(a.abs_diff(*b)).powi(2))
                .sum::<f64>();
        }
    }
    sum / expected.len() as f64
}

#[test]
fn lossy_animations_look_like_lossy_images() {
    let images = moving_square(true);
    let frames = decoded(&encoded(&images, Compression::Lossy(90.0)));
    assert_eq!(frames.len(), 4);
    for (frame, image) in frames.iter().zip(images.iter().step_by(2)) {
        let still = encode_lossy(&image.rgba, 75, 53, ColorType::Rgba8, 90.0, Effort::Default);
        let still = error(&decode(&still.unwrap()).unwrap().pixels, &image.rgba);
        let moving = error(&frame.pixels, &image.rgba);
        assert!(
            moving < still + 1.0,
            "error {moving}, but {still} for an image"
        );
    }
}

#[test]
fn lossless_frames_after_lossy_ones_are_exact() {
    let images = moving_square(true);
    let mut encoder = AnimationEncoder::new(75, 53, 0).unwrap();
    for (i, compression) in [
        (0, Compression::Lossy(20.0)),
        (0, Compression::Lossless),
        (2, Compression::Lossy(20.0)),
        (4, Compression::Lossless),
        (6, Compression::Lossless),
    ] {
        encoder
            .add_frame(&images[i].rgba, 40, compression, Effort::Fast)
            .unwrap();
    }
    let frames = decoded(&encoder.finish().unwrap());
    assert_eq!(frames.len(), 5);
    for (frame, image) in [(1, 0), (3, 4), (4, 6)] {
        let what = format!("frame {frame}");
        assert_looks_same(&frames[frame].pixels, &images[image].rgba, 0, &what);
    }
}

/// An `ANMF` chunk with a 2x2 image of one color.
fn frame(left: u32, top: u32, flags: u8, color: [u8; 4]) -> Vec<u8> {
    let image = encode(&color.repeat(4), 2, 2, ColorType::Rgba8, Effort::Fast).unwrap();
    let mut data = Vec::new();
    for number in [left / 2, top / 2, 1, 1, 10] {
        data.extend_from_slice(&number.to_le_bytes()[..3]);
    }
    data.push(flags);
    data.extend_from_slice(&image[12..]);
    data
}

const CANVAS: [u8; 10] = [0x12, 0, 0, 0, 3, 0, 0, 1, 0, 0];

#[test]
fn frames_are_blended_and_disposed() {
    let (red, blue) = ([255, 0, 0, 255], [0, 0, 255, 128]);
    let file = riff(&[
        (b"VP8X", &CANVAS),
        (b"ANIM", &[1, 2, 3, 4, 7, 1]),
        (b"ANMF", &frame(0, 0, 0, red)),
        (b"ANMF", &frame(0, 0, 0, blue)),
        (b"ANMF", &frame(2, 0, 3, blue)),
        (b"ANMF", &frame(0, 0, 2, blue)),
    ]);
    let animation = Animation::open(&file).unwrap();
    assert_eq!(animation.background(), [3, 2, 1, 4]);
    assert_eq!(animation.loop_count(), 263);
    let mixed = [126, 0, 127, 255];
    let expected = [
        [red, [0; 4]],
        [mixed, [0; 4]],
        [mixed, blue],
        [blue, [0; 4]],
    ];
    for (frame, [left, right]) in decoded(&file).iter().zip(expected) {
        assert_looks_same(&frame.pixels[..4], &left, 1, "left");
        assert_looks_same(&frame.pixels[8..12], &right, 0, "right");
    }
}

#[test]
fn wrong_animations_are_refused() {
    let color = [1, 2, 3, 255];
    let settings: (&[u8; 4], &[u8]) = (b"ANIM", &[0; 6]);
    let good = frame(2, 0, 0, color);
    let mut wrong_size = good.clone();
    wrong_size[6] = 0;
    let mut nested = good[..16].to_vec();
    nested.extend_from_slice(&riff(&[(b"VP8X", &CANVAS)])[12..]);
    let files = [
        riff(&[(b"VP8X", &CANVAS), settings]),
        riff(&[(b"VP8X", &CANVAS), (b"ANMF", &good), settings]),
        riff(&[(b"VP8X", &CANVAS), (b"ANIM", &[0; 5]), (b"ANMF", &good)]),
        riff(&[
            (b"VP8X", &CANVAS),
            settings,
            (b"ANMF", &frame(4, 0, 0, color)),
        ]),
        riff(&[
            (b"VP8X", &CANVAS),
            settings,
            (b"ANMF", &frame(0, 2, 0, color)),
        ]),
        riff(&[(b"VP8X", &CANVAS), settings, (b"ANMF", &good[..15])]),
        riff(&[(b"VP8X", &CANVAS), settings, (b"ANMF", &good[..16])]),
        riff(&[(b"VP8X", &CANVAS), settings, (b"ANMF", &wrong_size)]),
        riff(&[(b"VP8X", &CANVAS), settings, (b"ANMF", &nested)]),
        encode(&color, 1, 1, ColorType::Rgba8, Effort::Fast).unwrap(),
    ];
    for (i, file) in files.iter().enumerate() {
        let error = Animation::open(file).err();
        assert!(
            matches!(error, Some(DecodeError::Invalid(_))),
            "file {i}: {error:?}"
        );
    }
    let good = riff(&[(b"VP8X", &CANVAS), settings, (b"ANMF", &good)]);
    assert_eq!(decoded(&good).len(), 1);
    assert!(matches!(decode(&good), Err(DecodeError::Unsupported(_))));

    let new = |w, h| AnimationEncoder::new(w, h, 0);
    assert!(matches!(
        new(0, 1),
        Err(EncodeError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        new(1, 16384),
        Err(EncodeError::InvalidDimensions { .. })
    ));
    assert_eq!(new(1, 1).unwrap().finish(), Err(EncodeError::NoFrames));
    let mut encoder = new(1, 1).unwrap();
    let mut add = |pixels: &[u8], duration, compression| {
        encoder.add_frame(pixels, duration, compression, Effort::Fast)
    };
    assert_eq!(
        add(&color[..3], 1, Compression::Lossless),
        Err(EncodeError::WrongBufferLength {
            expected: 4,
            actual: 3
        })
    );
    assert_eq!(
        add(&color, 1 << 24, Compression::Lossless),
        Err(EncodeError::InvalidDuration)
    );
    assert_eq!(
        add(&color, 1, Compression::Lossy(101.0)),
        Err(EncodeError::InvalidQuality)
    );
    // Two still frames that are too long to be joined.
    assert_eq!(add(&color, (1 << 24) - 1, Compression::Lossless), Ok(()));
    assert_eq!(add(&color, 5, Compression::Lossless), Ok(()));
    let frames = decoded(&encoder.finish().unwrap());
    let durations: Vec<u32> = frames.iter().map(|f| f.duration).collect();
    assert_eq!(durations, [(1 << 24) - 1, 5]);
}

#[test]
fn damaged_animations_do_not_panic() {
    let mut random = Random(0xdead_beef_0042);
    for compression in [Compression::Lossless, Compression::Lossy(50.0)] {
        let good = encoded(&moving_square(true), compression);
        for length in 0..good.len() {
            assert!(
                Animation::open(&good[..length]).is_err(),
                "{length} bytes are enough"
            );
        }
        for _ in 0..500 {
            let mut file = good.clone();
            for _ in 0..1 + random.below(5) {
                let at = random.below(file.len() as u32) as usize;
                file[at] = random.next() as u8;
            }
            if let Ok(animation) = Animation::open(&file) {
                // A damaged header can ask for a very large canvas, which is slow to go through.
                if animation.width() * animation.height() < 1 << 20 {
                    for frame in animation.frames() {
                        std::hint::black_box(&frame);
                    }
                }
            }
        }
    }
}

fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

/// Plays a file with libwebp and compares every frame.
fn compare_with_libwebp(file: &[u8], folder: &Path, tolerance: u8, what: &str) {
    let path = folder.join("animation.webp");
    std::fs::write(&path, file).unwrap();
    run(
        "anim_dump",
        &[
            "-pam",
            "-folder",
            folder.to_str().unwrap(),
            path.to_str().unwrap(),
        ],
    );
    for (i, frame) in decoded(file).iter().enumerate() {
        let dump = std::fs::read(folder.join(format!("dump_{i:04}.pam"))).unwrap();
        let expected = &dump[dump.len() - frame.pixels.len()..];
        assert_looks_same(
            &frame.pixels,
            expected,
            tolerance,
            &format!("{what}, frame {i}"),
        );
    }
}

/// Needs `anim_dump`, which comes with libwebp: `cargo test -- --ignored`.
#[test]
#[ignore = "needs anim_dump from libwebp"]
fn libwebp_plays_our_animations() {
    let folder = folder("our_animations");
    for with_alpha in [false, true] {
        for compression in [Compression::Lossless, Compression::Lossy(60.0)] {
            let file = encoded(&moving_square(with_alpha), compression);
            compare_with_libwebp(&file, &folder, 0, &format!("{compression:?}"));
        }
    }
}

/// Needs `cwebp`, `webpmux` and `anim_dump`, which come with libwebp: `cargo test -- --ignored`.
#[test]
#[ignore = "needs cwebp, webpmux and anim_dump from libwebp"]
fn animations_play_the_same_as_in_libwebp() {
    let folder = folder("random_animations");
    let mut random = Random(0x0123_4567_89ab);
    for round in 0..40 {
        let mut args = Vec::new();
        for i in 0..6 {
            // The first frame sets the size of the canvas.
            let limit = if i == 0 { 60 } else { 30 };
            let (w, h) = (limit - random.below(20), limit - random.below(20));
            let opaque = random.below(3) == 0;
            let picture = image("part", w, h, |x, y| {
                let alpha = [0, 255, (x * 8) as u8, 77][((x / 7 + y / 5) % 4) as usize];
                let noise = random.below(12) as u8;
                [noise, (y * 4) as u8, 150, if opaque { 255 } else { alpha }]
            });
            let (from, to) = (folder.join("part.pam"), folder.join(format!("{i}.webp")));
            write_pam(&picture, &from);
            let kind = if random.below(2) == 0 {
                "-lossless"
            } else {
                "-mt"
            };
            let paths = [from.to_str().unwrap(), "-o", to.to_str().unwrap()];
            run("cwebp", &[&["-quiet", kind][..], &paths].concat());
            let (left, top) = match i {
                0 => (0, 0),
                _ => (2 * random.below(6), 2 * random.below(6)),
            };
            let blend = ["+b", "-b"][random.below(2) as usize];
            let dispose = random.below(2);
            args.push("-frame".to_string());
            args.push(to.to_str().unwrap().to_string());
            args.push(format!("+{}+{left}+{top}+{dispose}{blend}", 10 + i));
        }
        let output = folder.join("made.webp");
        args.extend(["-o".to_string(), output.to_str().unwrap().to_string()]);
        run(
            "webpmux",
            &args.iter().map(String::as_str).collect::<Vec<_>>(),
        );
        let file = std::fs::read(&output).unwrap();
        assert_eq!(decoded(&file).len(), 6);
        compare_with_libwebp(&file, &folder, 1, &format!("round {round}"));
    }
}
