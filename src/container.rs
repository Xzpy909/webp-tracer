//! The RIFF container around the image data.

use crate::bit_reader::BitReader;
use crate::{decoder, vp8, DecodeError, Info};

const RIFF_HEADER_LENGTH: usize = 12;
const CHUNK_HEADER_LENGTH: usize = 8;

/// The flags in the header of the extended format.
pub const ANIMATION_FLAG: u8 = 0x02;
pub const XMP_FLAG: u8 = 0x04;
pub const EXIF_FLAG: u8 = 0x08;
pub const ALPHA_FLAG: u8 = 0x10;
pub const ICC_FLAG: u8 = 0x20;

/// Appends a chunk, with a zero after it if its length is odd.
pub fn write_chunk(out: &mut Vec<u8>, name: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(name);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    if data.len() % 2 == 1 {
        out.push(0);
    }
}

/// Appends the header of the extended format.
pub fn write_canvas(out: &mut Vec<u8>, flags: u8, width: u32, height: u32) {
    let mut data = vec![flags, 0, 0, 0];
    write_u24(&mut data, width - 1);
    write_u24(&mut data, height - 1);
    write_chunk(out, b"VP8X", &data);
}

pub fn write_u24(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes()[..3]);
}

/// Makes a file of chunks. Returns `None` if they are too long for the format.
pub fn write_file(chunks: &[u8]) -> Option<Vec<u8>> {
    // Files have to stay below this size, by the specification.
    let length = u32::try_from(chunks.len() + 4)
        .ok()
        .filter(|&l| l <= u32::MAX - 9)?;
    let mut file = Vec::with_capacity(CHUNK_HEADER_LENGTH + length as usize);
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&length.to_le_bytes());
    file.extend_from_slice(b"WEBP");
    file.extend_from_slice(chunks);
    Some(file)
}

/// The compressed data of one image, before it is put in a container.
pub enum EncodedImage {
    Lossless(Vec<u8>),
    Lossy {
        frame: Vec<u8>,
        alpha: Option<Vec<u8>>,
    },
}

impl EncodedImage {
    /// Whether it needs the extended format.
    pub fn has_separate_alpha(&self) -> bool {
        matches!(self, EncodedImage::Lossy { alpha: Some(_), .. })
    }

    pub fn write_chunks(&self, out: &mut Vec<u8>) {
        match self {
            EncodedImage::Lossless(stream) => write_chunk(out, b"VP8L", stream),
            EncodedImage::Lossy { frame, alpha } => {
                if let Some(alpha) = alpha {
                    write_chunk(out, b"ALPH", alpha);
                }
                write_chunk(out, b"VP8 ", frame);
            }
        }
    }
}

fn u32_at(data: &[u8], at: usize) -> Option<usize> {
    let bytes = data.get(at..at + 4)?.try_into().ok()?;
    usize::try_from(u32::from_le_bytes(bytes)).ok()
}

pub struct Chunk<'a> {
    pub name: [u8; 4],
    pub data: &'a [u8],
    /// Whether all of the data is there. Only the last chunk of a cut file can lack some.
    pub is_complete: bool,
}

/// Goes through the chunks of a file or of a frame.
pub struct Chunks<'a> {
    data: &'a [u8],
    at: usize,
    /// Where the chunks should end. This is after the end of the data if the file is cut short.
    end: usize,
}

impl<'a> Chunks<'a> {
    pub fn of_file(file: &'a [u8]) -> Result<Self, DecodeError> {
        let starts_like = |at: usize, name: &[u8]| {
            let part = file.get(at..).unwrap_or_default();
            part.iter().zip(name).all(|(a, b)| a == b)
        };
        if !starts_like(0, b"RIFF") || !starts_like(8, b"WEBP") {
            return Err(DecodeError::NotWebP);
        }
        let riff_length = u32_at(file, 4).ok_or(DecodeError::Truncated)?;
        let end = riff_length.saturating_add(CHUNK_HEADER_LENGTH);
        Ok(Chunks {
            // Anything after the RIFF chunk is not part of the image.
            data: &file[..file.len().min(end)],
            at: RIFF_HEADER_LENGTH,
            end,
        })
    }

    pub fn of_frame(data: &'a [u8]) -> Self {
        Chunks {
            data,
            at: 0,
            end: data.len(),
        }
    }

    pub fn next(&mut self) -> Result<Option<Chunk<'a>>, DecodeError> {
        if self.at >= self.end {
            return Ok(None);
        }
        let name = self.data.get(self.at..self.at + 4);
        let name = name
            .and_then(|n| n.try_into().ok())
            .ok_or(DecodeError::Truncated)?;
        let length = u32_at(self.data, self.at + 4).ok_or(DecodeError::Truncated)?;
        let start = self.at + CHUNK_HEADER_LENGTH;
        let end = start.saturating_add(length);
        if end > self.end {
            return Err(DecodeError::Invalid("a chunk is longer than the file"));
        }
        self.at = end.saturating_add(length % 2);
        let data = &self.data[start..end.min(self.data.len())];
        Ok(Some(Chunk {
            name,
            data,
            is_complete: data.len() == length,
        }))
    }

    /// The next chunk, which has to be complete.
    pub fn next_complete(&mut self) -> Result<Option<Chunk<'a>>, DecodeError> {
        match self.next()? {
            Some(chunk) if !chunk.is_complete => Err(DecodeError::Truncated),
            chunk => Ok(chunk),
        }
    }
}

/// What the header of the extended format says.
#[derive(Clone, Copy)]
pub struct Canvas {
    pub flags: u8,
    pub width: u32,
    pub height: u32,
}

impl Canvas {
    pub fn read(data: &[u8]) -> Result<Self, DecodeError> {
        let &[flags, _, _, _, w0, w1, w2, h0, h1, h2, ..] = data else {
            return Err(DecodeError::Truncated);
        };
        Ok(Canvas {
            flags,
            width: read_u24([w0, w1, w2]) + 1,
            height: read_u24([h0, h1, h2]) + 1,
        })
    }

    pub fn info(self) -> Info {
        Info {
            width: self.width,
            height: self.height,
            has_alpha: self.flags & ALPHA_FLAG != 0,
            is_animated: self.flags & ANIMATION_FLAG != 0,
        }
    }
}

pub fn read_u24([a, b, c]: [u8; 3]) -> u32 {
    u32::from_le_bytes([a, b, c, 0])
}

pub enum ImageData<'a> {
    Lossless(&'a [u8]),
    Lossy {
        frame: &'a [u8],
        /// The transparency, which is stored on its own.
        alpha: Option<&'a [u8]>,
    },
}

/// What a file holds. The image data may be cut short.
enum Contents<'a> {
    Image {
        info: Info,
        data: ImageData<'a>,
        is_complete: bool,
    },
    Animation(Info),
}

fn find_contents<'a>(chunks: &mut Chunks<'a>, in_frame: bool) -> Result<Contents<'a>, DecodeError> {
    let mut canvas: Option<Canvas> = None;
    let mut alpha = None;
    while let Some(chunk) = chunks.next()? {
        let Chunk {
            name,
            data,
            is_complete,
        } = chunk;
        let is_short = |minimum: usize| is_complete && data.len() < minimum;
        let (info, data) = match &name {
            b"VP8L" => {
                if is_short(decoder::HEADER_LENGTH) {
                    return Err(DecodeError::Invalid("the VP8L chunk is too short"));
                }
                let info = decoder::read_header(&mut BitReader::new(data))?;
                (info, ImageData::Lossless(data))
            }
            b"VP8 " => {
                if is_short(vp8::HEADER_LENGTH) {
                    return Err(DecodeError::Invalid("the VP8 chunk is too short"));
                }
                let header = vp8::read_header(data)?;
                let info = Info {
                    width: header.width,
                    height: header.height,
                    has_alpha: alpha.is_some() || canvas.is_some_and(|c| c.info().has_alpha),
                    is_animated: false,
                };
                (info, ImageData::Lossy { frame: data, alpha })
            }
            b"VP8X" if !in_frame => {
                if is_short(10) {
                    return Err(DecodeError::Invalid("the VP8X chunk is too short"));
                }
                let header = Canvas::read(data)?;
                if header.info().is_animated {
                    return Ok(Contents::Animation(header.info()));
                }
                canvas = Some(header);
                continue;
            }
            // Simple files have no alpha.
            b"ALPH" if (in_frame || canvas.is_some()) && alpha.is_none() => {
                alpha = Some(data);
                continue;
            }
            // Metadata, or something newer than this decoder.
            _ => continue,
        };
        if canvas.is_some_and(|c| (c.width, c.height) != (info.width, info.height)) {
            return Err(DecodeError::Invalid("the image does not fill its canvas"));
        }
        return Ok(Contents::Image {
            info,
            data,
            is_complete,
        });
    }
    Err(DecodeError::Invalid("the file has no image"))
}

/// Reads the size of the image. This needs only the start of the file.
pub fn read_info(file: &[u8]) -> Result<Info, DecodeError> {
    match find_contents(&mut Chunks::of_file(file)?, false)? {
        Contents::Image { info, .. } | Contents::Animation(info) => Ok(info),
    }
}

/// Finds the complete data of a still image, in a file or in a frame of an animation.
pub fn find_image<'a>(
    mut chunks: Chunks<'a>,
    in_frame: bool,
) -> Result<(Info, ImageData<'a>), DecodeError> {
    match find_contents(&mut chunks, in_frame)? {
        Contents::Image {
            is_complete: false, ..
        } => Err(DecodeError::Truncated),
        Contents::Image { info, data, .. } => Ok((info, data)),
        Contents::Animation(_) => Err(DecodeError::Unsupported(
            "an animation where a single image is expected",
        )),
    }
}
