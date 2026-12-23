//! A WebP decoder and lossless encoder in pure Rust, with no dependencies and no unsafe code.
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
//! The encoder keeps every pixel exactly, including the color of fully transparent ones.

mod alpha;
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
mod palette;
mod pixel;
mod prefix_table;
mod transform;
mod vp8;
mod yuv;

use container::{Contents, ImageData};
use std::fmt;

/// The largest width or height a WebP image can have.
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
    /// The width or height is zero or above [`MAX_DIMENSION`].
    InvalidDimensions {
        /// The width that was given.
        width: u32,
        /// The height that was given.
        height: u32,
    },
    /// The pixel buffer does not have the length that the dimensions call for.
    WrongBufferLength {
        /// The length that was needed, in bytes.
        expected: usize,
        /// The length that was given, in bytes.
        actual: usize,
    },
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EncodeError::InvalidDimensions { width, height } => write!(
                f,
                "invalid image size {width}x{height}: each side must be from 1 to {MAX_DIMENSION}"
            ),
            EncodeError::WrongBufferLength { expected, actual } => {
                write!(f, "expected {expected} bytes of pixels, got {actual}")
            }
        }
    }
}

impl std::error::Error for EncodeError {}

/// Encodes an image as a complete lossless WebP file.
pub fn encode(
    pixels: &[u8],
    width: u32,
    height: u32,
    color_type: ColorType,
    effort: Effort,
) -> Result<Vec<u8>, EncodeError> {
    let valid = 1..=MAX_DIMENSION;
    if !valid.contains(&width) || !valid.contains(&height) {
        return Err(EncodeError::InvalidDimensions { width, height });
    }
    let expected = (width as usize * height as usize).saturating_mul(color_type.bytes_per_pixel());
    if pixels.len() != expected {
        return Err(EncodeError::WrongBufferLength {
            expected,
            actual: pixels.len(),
        });
    }

    let argb: Vec<u32> = pixels
        .chunks_exact(color_type.bytes_per_pixel())
        .map(|p| u32::from_be_bytes([p.get(3).copied().unwrap_or(255), p[0], p[1], p[2]]))
        .collect();
    let payload = encoder::encode_vp8l(argb, width as usize, height as usize, effort);
    Ok(container::wrap_in_riff(&payload))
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

/// Decodes a WebP file, lossy or lossless. Animations are not supported yet.
///
/// Lossy images get the same pixels as from libwebp with its default settings.
///
/// See [`read_info`] for a way to refuse images that are too large.
pub fn decode(file: &[u8]) -> Result<Image, DecodeError> {
    let Contents { info, data, .. } = container::unwrap_riff(file)?;
    let color_type = if info.has_alpha {
        ColorType::Rgba8
    } else {
        ColorType::Rgb8
    };
    let size = color_type.bytes_per_pixel();
    let (width, height) = (info.width as usize, info.height as usize);
    let pixels = match data {
        ImageData::Lossless(stream) => {
            let argb = decoder::decode_vp8l(stream)?;
            let mut pixels = vec![0; argb.len() * size];
            match color_type {
                ColorType::Rgb8 => write_pixels(&argb, &mut pixels, |[_, r, g, b]| [r, g, b]),
                ColorType::Rgba8 => write_pixels(&argb, &mut pixels, |[a, r, g, b]| [r, g, b, a]),
            }
            pixels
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
            pixels
        }
    };
    Ok(Image {
        width: info.width,
        height: info.height,
        color_type,
        pixels,
    })
}

fn write_pixels<const N: usize>(argb: &[u32], out: &mut [u8], order: impl Fn([u8; 4]) -> [u8; N]) {
    for (to, p) in out.chunks_exact_mut(N).zip(argb) {
        to.copy_from_slice(&order(p.to_be_bytes()));
    }
}
