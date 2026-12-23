//! A lossless WebP encoder in pure Rust, with no dependencies and no unsafe code.
//!
//! ```
//! use webp_tracer::{encode, ColorType, Effort};
//!
//! // Two pixels: one red, one half-transparent blue.
//! let pixels = [255, 0, 0, 255, 0, 0, 255, 128];
//! let webp = encode(&pixels, 2, 1, ColorType::Rgba8, Effort::Default)?;
//! assert_eq!(&webp[..4], b"RIFF");
//! # Ok::<(), webp_tracer::EncodeError>(())
//! ```
//!
//! Every pixel is kept exactly, including the color of fully transparent ones.

mod bit_writer;
mod cluster;
mod color_cache;
mod encoder;
mod histogram;
mod huffman;
mod lz77;
mod palette;
mod pixel;
mod transform;

use std::fmt;

/// The largest width or height a WebP image can have.
pub const MAX_DIMENSION: u32 = 1 << 14;

/// How the input bytes are laid out. Rows follow each other without padding.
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
    Ok(wrap_in_riff(&payload))
}

fn wrap_in_riff(payload: &[u8]) -> Vec<u8> {
    let padding = payload.len() % 2;
    let mut file = Vec::with_capacity(20 + payload.len() + padding);
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&((12 + payload.len() + padding) as u32).to_le_bytes());
    file.extend_from_slice(b"WEBPVP8L");
    file.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    file.extend_from_slice(payload);
    file.resize(file.len() + padding, 0);
    file
}
