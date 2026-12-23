//! Metadata must come back, and changing it must not touch the image.

use crate::decoder::{riff, run};
use std::path::Path;
use webp_tracer::{
    decode, encode, encode_lossy, read_info, read_metadata, write_metadata, Animation,
    AnimationEncoder, ColorType, Compression, DecodeError, Effort, Metadata,
};

const PIXELS: [u8; 16] = [9, 8, 7, 255, 1, 2, 3, 100, 0, 0, 0, 0, 50, 60, 70, 255];

fn files() -> Vec<Vec<u8>> {
    let mut animation = AnimationEncoder::new(2, 2, 0).unwrap();
    // Two frames, because `webpmux` turns an animation of one frame into a still image.
    for pixels in [PIXELS, [77; 16]] {
        animation
            .add_frame(&pixels, 10, Compression::Lossless, Effort::Fast)
            .unwrap();
    }
    vec![
        encode(&PIXELS, 2, 2, ColorType::Rgba8, Effort::Fast).unwrap(),
        encode(&PIXELS[..12], 2, 2, ColorType::Rgb8, Effort::Fast).unwrap(),
        encode_lossy(&PIXELS, 2, 2, ColorType::Rgba8, 80.0, Effort::Fast).unwrap(),
        encode_lossy(&PIXELS[..12], 2, 2, ColorType::Rgb8, 80.0, Effort::Fast).unwrap(),
        animation.finish().unwrap(),
    ]
}

/// The metadata has odd and even lengths, because chunks are padded.
fn metadata() -> Metadata {
    Metadata {
        icc_profile: Some(b"a color profile".to_vec()),
        exif: Some(b"MM\0*".to_vec()),
        xmp: Some(b"<x:xmpmeta/>\n".to_vec()),
    }
}

fn assert_same_image(a: &[u8], b: &[u8]) {
    assert_eq!(read_info(a), read_info(b));
    if read_info(a).unwrap().is_animated {
        let frames = |file| -> Vec<_> { Animation::open(file).unwrap().frames().collect() };
        assert_eq!(frames(a), frames(b));
    } else {
        assert_eq!(decode(a), decode(b));
    }
}

#[test]
fn metadata_comes_back() {
    let all = metadata();
    let only_xmp = Metadata {
        xmp: all.xmp.clone(),
        ..Metadata::default()
    };
    for file in files() {
        assert_eq!(read_metadata(&file), Ok(Metadata::default()));
        let tagged = write_metadata(&file, &all).unwrap();
        assert_eq!(read_metadata(&tagged).as_ref(), Ok(&all));
        assert_same_image(&tagged, &file);

        let replaced = write_metadata(&tagged, &only_xmp).unwrap();
        assert_eq!(read_metadata(&replaced).as_ref(), Ok(&only_xmp));
        assert_same_image(&replaced, &file);

        assert_eq!(write_metadata(&tagged, &Metadata::default()), Ok(file));
    }
}

#[test]
fn unknown_chunks_are_kept() {
    let image = &files()[0][12..];
    let stream = &image[8..];
    let canvas = [0x10, 0, 0, 0, 1, 0, 0, 1, 0, 0];
    let file = riff(&[(b"VP8X", &canvas), (b"VP8L", stream), (b"NEWS", b"abc")]);
    let tagged = write_metadata(&file, &metadata()).unwrap();
    assert!(tagged.windows(11).any(|w| w == b"NEWS\x03\0\0\0abc"));
    assert_eq!(write_metadata(&tagged, &Metadata::default()), Ok(file));
}

#[test]
fn bad_files_are_refused() {
    let tagged = write_metadata(&files()[0], &metadata()).unwrap();
    for length in 0..tagged.len() - 1 {
        assert!(
            read_metadata(&tagged[..length]).is_err(),
            "{length} bytes are enough"
        );
        assert!(write_metadata(&tagged[..length], &metadata()).is_err());
    }
    assert_eq!(
        read_metadata(b"GIF89a, not WebP"),
        Err(DecodeError::NotWebP)
    );
}

/// Needs `webpmux`, which comes with libwebp: `cargo test -- --ignored`.
#[test]
#[ignore = "needs webpmux from libwebp"]
fn libwebp_reads_our_metadata_and_we_read_its() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let path = |name: &str| folder.join(name).to_str().unwrap().to_string();
    let (input, output, part) = (path("meta.webp"), path("meta_out.webp"), path("meta.bin"));
    let all = metadata();
    let fields = [
        ("icc", &all.icc_profile),
        ("exif", &all.exif),
        ("xmp", &all.xmp),
    ];
    for file in files() {
        std::fs::write(&input, write_metadata(&file, &all).unwrap()).unwrap();
        for (name, expected) in fields {
            run("webpmux", &["-get", name, &input, "-o", &part]);
            assert_eq!(Some(std::fs::read(&part).unwrap()), *expected, "{name}");
        }
        std::fs::write(&input, &file).unwrap();
        for (name, value) in fields {
            std::fs::write(&part, value.as_ref().unwrap()).unwrap();
            run("webpmux", &["-set", name, &part, &input, "-o", &output]);
            std::fs::copy(&output, &input).unwrap();
        }
        let theirs = std::fs::read(&input).unwrap();
        assert_eq!(read_metadata(&theirs).as_ref(), Ok(&all));
        assert_same_image(&theirs, &file);
    }
}
