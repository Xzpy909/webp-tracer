//! The RIFF container around the image data.

use crate::bit_reader::BitReader;
use crate::{decoder, vp8, DecodeError, Info};

const RIFF_HEADER_LENGTH: usize = 12;
const CHUNK_HEADER_LENGTH: usize = 8;
const ANIMATION_FLAG: u8 = 0x02;
const ALPHA_FLAG: u8 = 0x10;

/// Puts chunks with the given names together to a file.
fn write_file(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let length: usize = chunks
        .iter()
        .map(|(_, data)| CHUNK_HEADER_LENGTH + data.len().next_multiple_of(2))
        .sum();
    let mut file = Vec::with_capacity(RIFF_HEADER_LENGTH + length);
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&(4 + length as u32).to_le_bytes());
    file.extend_from_slice(b"WEBP");
    for (name, data) in chunks {
        file.extend_from_slice(*name);
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(data);
        file.resize(file.len().next_multiple_of(2), 0);
    }
    file
}

pub fn write_lossless(stream: &[u8]) -> Vec<u8> {
    write_file(&[(b"VP8L", stream)])
}

/// Writes a lossy image, in the extended format if it has alpha.
pub fn write_lossy(frame: &[u8], alpha: Option<&[u8]>, width: u32, height: u32) -> Vec<u8> {
    let Some(alpha) = alpha else {
        return write_file(&[(b"VP8 ", frame)]);
    };
    let [w0, w1, w2, _] = (width - 1).to_le_bytes();
    let [h0, h1, h2, _] = (height - 1).to_le_bytes();
    let canvas = [ALPHA_FLAG, 0, 0, 0, w0, w1, w2, h0, h1, h2];
    write_file(&[(b"VP8X", &canvas), (b"ALPH", alpha), (b"VP8 ", frame)])
}

fn u32_at(data: &[u8], at: usize) -> Option<usize> {
    let bytes = data.get(at..at + 4)?.try_into().ok()?;
    usize::try_from(u32::from_le_bytes(bytes)).ok()
}

/// The parts of a file that hold its image. The last of them may be cut short.
pub struct Contents<'a> {
    pub info: Info,
    pub data: ImageData<'a>,
    is_complete: bool,
}

pub enum ImageData<'a> {
    Lossless(&'a [u8]),
    Lossy {
        frame: &'a [u8],
        /// The transparency, which is stored on its own.
        alpha: Option<&'a [u8]>,
    },
}

fn find_image(file: &[u8]) -> Result<Contents<'_>, DecodeError> {
    let starts_like = |at: usize, name: &[u8]| {
        let part = file.get(at..).unwrap_or_default();
        part.iter().zip(name).all(|(a, b)| a == b)
    };
    if !starts_like(0, b"RIFF") || !starts_like(8, b"WEBP") {
        return Err(DecodeError::NotWebP);
    }
    let riff_length = u32_at(file, 4).ok_or(DecodeError::Truncated)?;
    let riff_end = riff_length.saturating_add(CHUNK_HEADER_LENGTH);
    // Anything after the RIFF chunk is not part of the image.
    let file = &file[..file.len().min(riff_end)];

    let mut canvas = None;
    let mut alpha = None;
    let mut at = RIFF_HEADER_LENGTH;
    loop {
        if at >= riff_end {
            return Err(DecodeError::Invalid("the file has no image"));
        }
        let name = file.get(at..at + 4).ok_or(DecodeError::Truncated)?;
        let length = u32_at(file, at + 4).ok_or(DecodeError::Truncated)?;
        let start = at + CHUNK_HEADER_LENGTH;
        let end = start.saturating_add(length);
        if end > riff_end {
            return Err(DecodeError::Invalid("a chunk is longer than the file"));
        }
        let data = &file[start..end.min(file.len())];
        let is_complete = data.len() == length;
        let (info, data) = match name {
            b"VP8L" => {
                if length < decoder::HEADER_LENGTH {
                    return Err(DecodeError::Invalid("the VP8L chunk is too short"));
                }
                let info = decoder::read_header(&mut BitReader::new(data))?;
                (info, ImageData::Lossless(data))
            }
            b"VP8 " => {
                if length < vp8::HEADER_LENGTH {
                    return Err(DecodeError::Invalid("the VP8 chunk is too short"));
                }
                let header = vp8::read_header(data)?;
                let info = Info {
                    width: header.width,
                    height: header.height,
                    has_alpha: alpha.is_some() || canvas.is_some_and(|c: Canvas| c.has_alpha),
                };
                (info, ImageData::Lossy { frame: data, alpha })
            }
            b"VP8X" => {
                if length < 10 {
                    return Err(DecodeError::Invalid("the VP8X chunk is too short"));
                }
                let &[flags, _, _, _, w0, w1, w2, h0, h1, h2, ..] = data else {
                    return Err(DecodeError::Truncated);
                };
                if flags & ANIMATION_FLAG != 0 {
                    return Err(DecodeError::Unsupported("animation"));
                }
                let size = |bytes| u32::from_le_bytes(bytes) + 1;
                canvas = Some(Canvas {
                    width: size([w0, w1, w2, 0]),
                    height: size([h0, h1, h2, 0]),
                    has_alpha: flags & ALPHA_FLAG != 0,
                });
                at = end.saturating_add(length % 2);
                continue;
            }
            _ => {
                // Only the extended format has alpha. Other chunks hold metadata, or something
                // newer than this decoder.
                if name == b"ALPH" && canvas.is_some() && alpha.is_none() {
                    alpha = Some(data);
                }
                at = end.saturating_add(length % 2);
                continue;
            }
        };
        if canvas.is_some_and(|c| (c.width, c.height) != (info.width, info.height)) {
            return Err(DecodeError::Invalid("the image does not fill its canvas"));
        }
        return Ok(Contents {
            info,
            data,
            is_complete,
        });
    }
}

/// What the header of the extended format says.
#[derive(Clone, Copy)]
struct Canvas {
    width: u32,
    height: u32,
    has_alpha: bool,
}

/// Reads the size of the image. This needs only the start of the file.
pub fn read_info(file: &[u8]) -> Result<Info, DecodeError> {
    find_image(file).map(|contents| contents.info)
}

/// Finds the complete data of the image.
pub fn unwrap_riff(file: &[u8]) -> Result<Contents<'_>, DecodeError> {
    let contents = find_image(file)?;
    if !contents.is_complete {
        return Err(DecodeError::Truncated);
    }
    Ok(contents)
}
