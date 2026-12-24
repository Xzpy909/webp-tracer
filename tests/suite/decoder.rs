//! Valid files must give the right pixels, and damaged ones an error.

use crate::images::{images, Image, Random};
use std::path::Path;
use std::process::Command;
use webp_tracer::{decode, encode, read_info, ColorType, DecodeError, Effort, Info};

fn encoded(image: &Image, effort: Effort) -> Vec<u8> {
    encode(
        &image.rgba,
        image.width,
        image.height,
        ColorType::Rgba8,
        effort,
    )
    .unwrap()
}

fn check(image: &Image, file: &[u8], what: &str) {
    let name = &image.name;
    let decoded = decode(file).unwrap_or_else(|e| panic!("{name} {what}: {e}"));
    let info = read_info(file).unwrap();
    assert_eq!((info.width, info.height), (image.width, image.height));
    assert_eq!((decoded.width, decoded.height), (image.width, image.height));
    assert_eq!(info.has_alpha, decoded.color_type == ColorType::Rgba8);
    let expected: Vec<u8> = if info.has_alpha {
        image.rgba.clone()
    } else {
        assert!(
            image.rgba.chunks(4).all(|p| p[3] == 255),
            "{name} {what}: alpha is lost"
        );
        image
            .rgba
            .chunks(4)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect()
    };
    assert!(decoded.pixels == expected, "{name} {what}: pixels changed");
}

#[test]
fn own_files_give_the_same_pixels() {
    for image in images() {
        for effort in [Effort::Fast, Effort::Default] {
            check(&image, &encoded(&image, effort), &format!("{effort:?}"));
        }
    }
}

/// The lossy files in `tests/data`, which libwebp made from generated images.
fn lossy_file(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    std::fs::read(path.with_extension("webp")).unwrap()
}

#[test]
fn lossy_files_give_known_pixels() {
    // The checksums (FNV-1a) are of the pixels that libwebp's `dwebp -nodither` gives.
    #[rustfmt::skip]
    let files = [
        ("normal_filter", (93, 75), 0xfec08f6d874f9a2b),
        ("simple_filter", (70, 81), 0x855c05cb83375a85),
        ("partitions", (49, 130), 0x3e5cf9ea947ce447),
        ("tiny", (1, 3), 0x918960653cf35e7f),
        ("compressed_alpha", (87, 66), 0x45309c8d67a2035b),
        ("raw_alpha", (41, 35), 0x34427197e764f578),
    ];
    for (name, size, checksum) in files {
        let image = decode(&lossy_file(name)).unwrap();
        assert_eq!((image.width, image.height), size, "{name}");
        assert_eq!(
            image.color_type == ColorType::Rgba8,
            name.ends_with("alpha"),
            "{name}"
        );
        let actual = image
            .pixels
            .iter()
            .fold(0xcbf2_9ce4_8422_2325, |hash: u64, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
        assert_eq!(actual, checksum, "{name}");
    }
}

pub fn write_pam(image: &Image, path: &Path) {
    let mut pam = format!(
        "P7\nWIDTH {}\nHEIGHT {}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n",
        image.width, image.height
    )
    .into_bytes();
    pam.extend_from_slice(&image.rgba);
    std::fs::write(path, pam).unwrap();
}

/// Runs a tool of libwebp.
pub fn run(program: &str, arguments: &[&str]) {
    let output = Command::new(program)
        .args(arguments)
        .output()
        .expect("the tools of libwebp should be installed");
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "{program} {arguments:?}: {message}"
    );
}

fn convert(program: &str, options: &str, input: &Path, output: &Path) {
    let mut arguments: Vec<&str> = options.split_whitespace().collect();
    arguments.extend([input.to_str().unwrap(), "-o", output.to_str().unwrap()]);
    run(program, &arguments);
}

/// Needs `cwebp` and `dwebp`, which come with libwebp: `cargo test -- --ignored`.
#[test]
#[ignore = "needs cwebp and dwebp from libwebp"]
fn lossy_files_give_the_same_pixels_as_libwebp() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    for image in images() {
        let [input, file, output] =
            ["pam", "webp", "out"].map(|e| dir.join(format!("{}_lossy.{e}", image.name)));
        write_pam(&image, &input);
        for options in [
            "-q 75",
            "-q 8 -f 80 -sharpness 6 -alpha_filter best",
            "-q 30 -nostrong -f 60 -alpha_q 40 -m 0",
            "-q 98 -m 6 -alpha_method 0",
        ] {
            convert("cwebp", &format!("-quiet {options}"), &input, &file);
            let decoded = decode(&std::fs::read(&file).unwrap())
                .unwrap_or_else(|e| panic!("{} {options}: {e}", image.name));
            let format = match decoded.color_type {
                ColorType::Rgb8 => "-ppm",
                ColorType::Rgba8 => "-pam",
            };
            convert(
                "dwebp",
                &format!("-quiet -nodither {format}"),
                &file,
                &output,
            );
            assert!(
                std::fs::read(&output).unwrap().ends_with(&decoded.pixels),
                "{} {options}: other pixels than libwebp",
                image.name
            );
        }
        for path in [input, file, output] {
            std::fs::remove_file(path).unwrap();
        }
    }
}

/// Needs `cwebp`, the encoder that comes with libwebp: `cargo test -- --ignored`.
#[test]
#[ignore = "needs cwebp from libwebp"]
fn libwebp_files_give_the_same_pixels() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    for image in images() {
        let input = dir.join(format!("{}_input.pam", image.name));
        let output = dir.join(format!("{}_output.webp", image.name));
        write_pam(&image, &input);
        for (quality, method) in [("0", "0"), ("40", "2"), ("75", "4"), ("100", "6")] {
            let options = format!("-quiet -lossless -exact -q {quality} -m {method}");
            convert("cwebp", &options, &input, &output);
            check(
                &image,
                &std::fs::read(&output).unwrap(),
                &format!("cwebp -m {method}"),
            );
        }
        std::fs::remove_file(input).unwrap();
        std::fs::remove_file(output).unwrap();
    }
}

/// Small files that together use most parts of both formats.
fn samples() -> Vec<Vec<u8>> {
    let lossy = [
        "normal_filter",
        "simple_filter",
        "partitions",
        "compressed_alpha",
        "raw_alpha",
    ];
    let names = [
        "colors3_",
        "colors17_",
        "soft_alpha",
        "smooth_noisy",
        "mixed",
        "repeats",
    ];
    images()
        .iter()
        .filter(|image| names.iter().any(|name| image.name.starts_with(name)))
        .map(|image| encoded(image, Effort::Default))
        .chain(lossy.map(lossy_file))
        .collect()
}

#[test]
fn files_cut_short_are_refused() {
    for file in samples() {
        // The last byte may only be there to make the length even.
        let end = file.len() - 1;
        for length in (0..end).step_by((end / 300).max(1)).chain([end - 1]) {
            let result = decode(&file[..length]).map(|_| "decoded");
            assert_eq!(result, Err(DecodeError::Truncated), "{length} of {end}");
        }
        assert!(read_info(&file[..end - 1]).is_ok());
    }
}

#[test]
fn damaged_files_do_not_panic() {
    let mut random = Random(0xdead_beef_cafe_f00d);
    let mut refused = 0;
    for file in samples() {
        for round in 0..400 {
            let mut damaged = file.clone();
            // Most of the structure is near the start, after the size of the image.
            let end = if round % 2 == 0 {
                file.len().min(200)
            } else {
                file.len()
            } as u32;
            for _ in 0..1 + random.below(3) {
                let at = 25 + random.below(end - 25) as usize;
                damaged[at] = random.next() as u8;
            }
            refused += u32::from(decode(&damaged).is_err());
        }
    }
    assert!(
        refused > 100,
        "the damage should be noticed often: {refused}"
    );
}

#[test]
fn random_streams_do_not_panic() {
    let mut random = Random(0x0123_4567_89ab_cdef);
    for _ in 0..20_000 {
        // A header for a small image, followed by noise.
        let (width, height) = (random.below(64), random.below(64));
        let mut stream = vec![0x2f];
        stream.extend_from_slice(&(width | height << 14).to_le_bytes());
        stream.extend((0..random.below(120)).map(|_| random.next() as u8));
        let _ = decode(&riff(&[(b"VP8L", &stream)]));
    }
}

#[test]
fn random_lossy_frames_do_not_panic() {
    let mut random = Random(0x0f1e_2d3c_4b5a_6978);
    for _ in 0..20_000 {
        // Noise often asks for far larger coefficients than an encoder would.
        let first_partition = 40 + random.below(60);
        let mut frame = (first_partition << 5 | 1 << 4).to_le_bytes()[..3].to_vec();
        frame.extend_from_slice(&[0x9d, 0x01, 0x2a]);
        for side in [random.below(40), random.below(40)] {
            frame.extend_from_slice(&(side as u16 + 1).to_le_bytes());
        }
        let length = first_partition + 100 + random.below(400);
        frame.extend((0..length).map(|_| random.next() as u8));
        let _ = decode(&riff(&[(b"VP8 ", &frame)]));
    }
}

pub fn riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut body = b"WEBP".to_vec();
    for (name, data) in chunks {
        body.extend_from_slice(*name);
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
        body.resize(body.len().next_multiple_of(2), 0);
    }
    let mut file = b"RIFF".to_vec();
    file.extend_from_slice(&(body.len() as u32).to_le_bytes());
    file.extend_from_slice(&body);
    file
}

#[test]
fn the_extended_container_is_read() {
    let pixels = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let simple = encode(&pixels, 3, 1, ColorType::Rgba8, Effort::Default).unwrap();
    let length = u32::from_le_bytes(simple[16..20].try_into().unwrap()) as usize;
    let stream = &simple[20..20 + length];
    let canvas = |flags, width: u8| [flags, 0, 0, 0, width - 1, 0, 0, 0, 0, 0];

    let mut file = riff(&[
        (b"VP8X", &canvas(0x30, 3)),
        (b"ICCP", b"odd"),
        (b"VP8L", stream),
        (b"EXIF", b"after"),
    ]);
    let info = Info {
        width: 3,
        height: 1,
        has_alpha: true,
        is_animated: false,
    };
    assert_eq!(read_info(&file), Ok(info));
    assert_eq!(decode(&file).unwrap().pixels, pixels);
    file.extend_from_slice(b"something after the end");
    assert_eq!(decode(&file).unwrap().pixels, pixels);

    let error = |chunks: &[(&[u8; 4], &[u8])]| decode(&riff(chunks)).unwrap_err();
    let wrong_canvas = error(&[(b"VP8X", &canvas(0, 4)), (b"VP8L", stream)]);
    assert!(matches!(wrong_canvas, DecodeError::Invalid(_)));
    assert!(matches!(
        error(&[(b"EXIF", b"only")]),
        DecodeError::Invalid(_)
    ));
    let animated = error(&[(b"VP8X", &canvas(2, 3)), (b"ANIM", b"")]);
    assert!(matches!(animated, DecodeError::Unsupported(_)));
    let too_short = error(&[(b"VP8 ", b"lossy")]);
    assert!(matches!(too_short, DecodeError::Invalid(_)));
    assert_eq!(decode(b"\x89PNG\r\n\x1a\n0000"), Err(DecodeError::NotWebP));
}
