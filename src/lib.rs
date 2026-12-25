//! A WebP encoder and decoder in pure Rust, lossy and lossless, with no dependencies and no
//! unsafe code.
//!
//! ```
//! use webp_tracer::{decode, encode, ColorType, Effort};
//!
//! // Two pixels: one red, one half-transparent blue.
//! let pixels = [255, 0, 0, 255, 0, 0, 255, 128];
//! let webp = encode(&pixels, 2, 1, ColorType::Rgba8, Effort::Default)?;
//!
//! let image = decode(&webp)?;
//! assert_eq!((image.width, image.height), (2, 1));
//! assert_eq!(image.pixels, pixels);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`encode`] keeps every pixel exactly, including the color of fully transparent ones.

mod alpha;
mod animation;
mod bit_reader;
mod bit_writer;
mod cluster;
mod color_cache;
mod container;
mod decoder;
mod encoder;
mod histogram;
mod huffman;
mod inverse;
mod lz77;
mod metadata;
mod palette;
mod pixel;
mod prefix_table;
mod transform;
mod vp8;
mod yuv;

pub use animation::{Animation, AnimationEncoder, Compression, Frame, Frames};
pub use metadata::{read_metadata, write_metadata, Metadata};

use container::{Chunks, EncodedImage, ImageData};
use pixel::{store_rgb, store_rgba};
use std::fmt;

/// The largest width or height a WebP image can have. For lossy images it is one less.
pub const MAX_DIMENSION: u32 = 1 << 14;

/// How the bytes of the pixels are laid out. Rows follow each other without padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorType {
    /// Three bytes per pixel: red, green, blue.
    Rgb8,
    /// Four bytes per pixel: red, green, blue, alpha (not premultiplied).
    Rgba8,
}

impl ColorType {
    /// The number of bytes one pixel takes.
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            ColorType::Rgb8 => 3,
            ColorType::Rgba8 => 4,
        }
    }
}

/// How much time to spend on making the file smaller. The pixels are the same at every level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Effort {
    /// Quickest, with larger files.
    Fast,
    /// A balance of speed and size.
    #[default]
    Default,
    /// Smallest files, several times slower than `Default`.
    Best,
}

/// Why an image could not be encoded.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EncodeError {
    /// The width or height is zero or too large.
    InvalidDimensions {
        /// The width that was given.
        width: u32,
        /// The height that was given.
        height: u32,
        /// The largest width or height that is possible.
        max: u32,
    },
    /// The pixel buffer does not have the length that the dimensions call for.
    WrongBufferLength {
        /// The length that was needed, in bytes.
        expected: usize,
        /// The length that was given, in bytes.
        actual: usize,
    },
    /// The quality is not a number from 0 to 100.
    InvalidQuality,
    /// The image has too many blocks for the lossy format, which takes more than 100 megapixels,
    /// or the file would be larger than 4 GB.
    TooLarge,
    /// A frame is shown for too long. The limit is about four and a half hours.
    InvalidDuration,
    /// An animation needs at least one frame.
    NoFrames,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EncodeError::InvalidDimensions { width, height, max } => write!(
                f,
                "invalid image size {width}x{height}: each side must be from 1 to {max}"
            ),
            EncodeError::WrongBufferLength { expected, actual } => {
                write!(f, "expected {expected} bytes of pixels, got {actual}")
            }
            EncodeError::InvalidQuality => write!(f, "the quality must be from 0 to 100"),
            EncodeError::TooLarge => write!(f, "the image is too large for the format"),
            EncodeError::InvalidDuration => write!(f, "a frame is shown for too long"),
            EncodeError::NoFrames => write!(f, "the animation has no frames"),
        }
    }
}

impl std::error::Error for EncodeError {}

/// Encodes an image as a complete lossy WebP file.
///
/// The quality goes from 0, for the smallest file, to 100. The alpha channel is kept exactly,
/// but the colors of fully transparent pixels are not.
///
/// For large images, this needs about 10 bytes of memory per pixel, or 15 if some are transparent,
/// besides `pixels`.
pub fn encode_lossy(
    pixels: &[u8],
    width: u32,
    height: u32,
    color_type: ColorType,
    quality: f32,
    effort: Effort,
) -> Result<Vec<u8>, EncodeError> {
    check_input(pixels, width, height, color_type, MAX_DIMENSION - 1)?;
    if !(0.0..=100.0).contains(&quality) {
        return Err(EncodeError::InvalidQuality);
    }
    let image = compress_lossy(pixels, width, height, color_type, quality, effort)?;
    let mut chunks = Vec::new();
    if image.has_separate_alpha() {
        container::write_canvas(&mut chunks, container::ALPHA_FLAG, width, height);
    }
    image.write_chunks(&mut chunks);
    container::write_file(&chunks).ok_or(EncodeError::TooLarge)
}

/// Compresses pixels that have been checked.
fn compress_lossy(
    pixels: &[u8],
    width: u32,
    height: u32,
    color_type: ColorType,
    quality: f32,
    effort: Effort,
) -> Result<EncodedImage, EncodeError> {
    let (w, h) = (width as usize, height as usize);
    let planes = yuv::from_rgb(pixels, w, h, color_type.bytes_per_pixel());
    let frame =
        vp8::encode_frame(&planes, width, height, quality, effort).ok_or(EncodeError::TooLarge)?;
    let has_alpha = color_type == ColorType::Rgba8 && pixels.chunks_exact(4).any(|p| p[3] != 255);
    let alpha = has_alpha.then(|| alpha::encode_alpha(pixels, w, h, effort));
    Ok(EncodedImage::Lossy { frame, alpha })
}

/// Encodes an image as a complete lossless WebP file.
///
/// Below [`Effort::Best`], this needs less than 20 bytes of memory per pixel for images of half a
/// megapixel or more, besides `pixels`.
pub fn encode(
    pixels: &[u8],
    width: u32,
    height: u32,
    color_type: ColorType,
    effort: Effort,
) -> Result<Vec<u8>, EncodeError> {
    check_input(pixels, width, height, color_type, MAX_DIMENSION)?;
    let stream = compress(pixels, width, height, color_type, effort);
    let mut chunks = Vec::new();
    EncodedImage::Lossless(stream).write_chunks(&mut chunks);
    container::write_file(&chunks).ok_or(EncodeError::TooLarge)
}

/// Compresses pixels that have been checked, without loss.
fn compress(
    pixels: &[u8],
    width: u32,
    height: u32,
    color_type: ColorType,
    effort: Effort,
) -> Vec<u8> {
    let argb = pixels
        .chunks_exact(color_type.bytes_per_pixel())
        .map(|p| u32::from_be_bytes([p.get(3).copied().unwrap_or(255), p[0], p[1], p[2]]));
    encoder::encode_vp8l(argb, width as usize, height as usize, effort)
}

fn check_input(
    pixels: &[u8],
    width: u32,
    height: u32,
    color_type: ColorType,
    max: u32,
) -> Result<(), EncodeError> {
    let valid = 1..=max;
    if !valid.contains(&width) || !valid.contains(&height) {
        return Err(EncodeError::InvalidDimensions { width, height, max });
    }
    let expected = (width as usize * height as usize).saturating_mul(color_type.bytes_per_pixel());
    if pixels.len() != expected {
        return Err(EncodeError::WrongBufferLength {
            expected,
            actual: pixels.len(),
        });
    }
    Ok(())
}

/// What the header of a WebP file says about its image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
    /// Whether the image is marked as having transparency.
    pub has_alpha: bool,
    /// Whether the file is an animation, which [`Animation`] decodes.
    pub is_animated: bool,
}

/// A decoded image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
    /// `Rgba8` if the file is marked as having transparency, otherwise `Rgb8`.
    pub color_type: ColorType,
    /// The pixels, row by row, without padding.
    pub pixels: Vec<u8>,
}

/// Why a file could not be decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    /// The data does not start like a WebP file.
    NotWebP,
    /// The data ends too early.
    Truncated,
    /// The file breaks a rule of the format.
    Invalid(&'static str),
    /// The file uses a part of WebP that this crate cannot read yet.
    Unsupported(&'static str),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::NotWebP => write!(f, "not a WebP file"),
            DecodeError::Truncated => write!(f, "the file ends too early"),
            DecodeError::Invalid(reason) => write!(f, "damaged WebP file: {reason}"),
            DecodeError::Unsupported(feature) => write!(f, "not supported yet: {feature}"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Reads the size of an image without decoding it. The start of the file is enough.
///
/// A small file can hold an image of up to 16384x16384 pixels, which takes about 2 GB to
/// decode. Check the size first if the file comes from someone you don't trust.
pub fn read_info(file: &[u8]) -> Result<Info, DecodeError> {
    container::read_info(file)
}

/// Decodes a still WebP image, lossy or lossless. Use [`Animation`] for animations.
///
/// Lossy images get the same pixels as from libwebp with its default settings.
///
/// See [`read_info`] for a way to refuse images that are too large.
pub fn decode(file: &[u8]) -> Result<Image, DecodeError> {
    let (info, data) = container::find_image(Chunks::of_file(file)?, false)?;
    let color_type = if info.has_alpha {
        ColorType::Rgba8
    } else {
        ColorType::Rgb8
    };
    Ok(Image {
        width: info.width,
        height: info.height,
        color_type,
        pixels: decode_pixels(info, &data, color_type)?,
    })
}

/// Decodes the pixels to this color type, which should have alpha if the image does.
fn decode_pixels(
    info: Info,
    data: &ImageData,
    color_type: ColorType,
) -> Result<Vec<u8>, DecodeError> {
    let size = color_type.bytes_per_pixel();
    let (width, height) = (info.width as usize, info.height as usize);
    match *data {
        ImageData::Lossless(stream) => {
            let argb = decoder::decode_vp8l(stream)?;
            let mut pixels = vec![0; argb.len() * size];
            match color_type {
                ColorType::Rgb8 => write_pixels(&argb, &mut pixels, store_rgb),
                ColorType::Rgba8 => write_pixels(&argb, &mut pixels, store_rgba),
            }
            Ok(pixels)
        }
        ImageData::Lossy { frame, alpha } => {
            let planes = vp8::decode_frame(frame)?;
            let mut pixels = vec![255; width * height * size];
            yuv::write_rgb(&planes, width, height, &mut pixels, size);
            if let Some(alpha) = alpha {
                let alpha = alpha::decode_alpha(alpha, width, height)?;
                for (pixel, alpha) in pixels.chunks_exact_mut(4).zip(alpha) {
                    pixel[3] = alpha;
                }
            }
            Ok(pixels)
        }
    }
}

fn write_pixels<const BYTES: usize>(
    argb: &[u32],
    out: &mut [u8],
    store: impl Fn(&[u32; 32], &mut [u8; BYTES]),
) {
    for (from, to) in argb.chunks(32).zip(out.chunks_mut(BYTES)) {
        let mut pixels = [0; 32];
        pixels[..from.len()].copy_from_slice(from);
        // Red and blue trade places.
        let pixels = pixels.map(|p| p & 0xff00_ff00 | p >> 16 & 0xff | (p & 0xff) << 16);
        if let Some(to) = to.first_chunk_mut() {
            store(&pixels, to);
        } else {
            let mut bytes = [0; BYTES];
            store(&pixels, &mut bytes);
            to.copy_from_slice(&bytes[..to.len()]);
        }
    }
}
