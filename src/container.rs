//! The RIFF container around the image data.

use crate::bit_reader::BitReader;
use crate::decoder::{read_header, HEADER_LENGTH};
use crate::{DecodeError, Info};

const RIFF_HEADER_LENGTH: usize = 12;
const CHUNK_HEADER_LENGTH: usize = 8;
const ANIMATION_FLAG: u8 = 2;

pub fn wrap_in_riff(payload: &[u8]) -> Vec<u8> {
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

fn u32_at(data: &[u8], at: usize) -> Option<usize> {
    let bytes = data.get(at..at + 4)?.try_into().ok()?;
    usize::try_from(u32::from_le_bytes(bytes)).ok()
}

/// Finds the lossless image in a file. The data may be cut short.
fn find_image(file: &[u8]) -> Result<(Info, &[u8], usize), DecodeError> {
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
        match name {
            b"VP8L" => {
                if length < HEADER_LENGTH {
                    return Err(DecodeError::Invalid("the VP8L chunk is too short"));
                }
                let info = read_header(&mut BitReader::new(data))?;
                if canvas.is_some_and(|size| size != (info.width, info.height)) {
                    return Err(DecodeError::Invalid("the image does not fill its canvas"));
                }
                return Ok((info, data, length));
            }
            b"VP8 " => return Err(DecodeError::Unsupported("lossy compression")),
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
                canvas = Some((size([w0, w1, w2, 0]), size([h0, h1, h2, 0])));
            }
            // Metadata, or something newer than this decoder.
            _ => {}
        }
        at = end.saturating_add(length % 2);
    }
}

/// Reads the size of the image. This needs only the start of the file.
pub fn read_info(file: &[u8]) -> Result<Info, DecodeError> {
    find_image(file).map(|(info, _, _)| info)
}

/// Finds the complete VP8L stream in a file.
pub fn unwrap_riff(file: &[u8]) -> Result<(Info, &[u8]), DecodeError> {
    let (info, data, length) = find_image(file)?;
    if data.len() < length {
        return Err(DecodeError::Truncated);
    }
    Ok((info, data))
}
