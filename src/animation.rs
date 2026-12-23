//! Images that move.

use crate::container::{
    find_image, read_u24, write_canvas, write_chunk, write_file, write_u24, Canvas, Chunks,
    EncodedImage, ImageData, ALPHA_FLAG, ANIMATION_FLAG,
};
use crate::{
    check_input, compress, compress_lossy, decode_pixels, ColorType, DecodeError, Effort,
    EncodeError, Info, MAX_DIMENSION,
};

const FRAME_HEADER_LENGTH: usize = 16;
/// The frame gives way to transparency before the next one is drawn.
const DISPOSE_FLAG: u8 = 1;
/// The frame replaces what is under it, instead of being blended with it.
const REPLACE_FLAG: u8 = 2;
/// The longest time that a frame can say it is shown for, in milliseconds.
const MAX_DURATION: u32 = (1 << 24) - 1;

/// A part of the canvas.
#[derive(Clone, Copy)]
struct Area {
    left: usize,
    top: usize,
    width: usize,
    height: usize,
}

impl Area {
    /// The bytes of each row of the area, in a canvas of RGBA pixels.
    fn rows(self, canvas_width: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
        (self.top..self.top + self.height).map(move |y| {
            let start = (y * canvas_width + self.left) * 4;
            start..start + self.width * 4
        })
    }
}

/// A frame as it is stored.
struct StoredFrame<'a> {
    area: Area,
    duration: u32,
    flags: u8,
    info: Info,
    data: ImageData<'a>,
}

/// An animated WebP file, ready to be decoded frame by frame.
///
/// ```no_run
/// let file = std::fs::read("animation.webp")?;
/// let animation = webp_tracer::Animation::open(&file)?;
/// for frame in animation.frames() {
///     let frame = frame?;
///     println!("{} bytes for {} ms", frame.pixels.len(), frame.duration);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Animation<'a> {
    info: Info,
    loop_count: u16,
    background: [u8; 4],
    frames: Vec<StoredFrame<'a>>,
}

/// A frame of an animation, with everything that is visible while it is shown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// How long to show it, in milliseconds.
    pub duration: u32,
    /// The RGBA pixels of the whole canvas, row by row.
    pub pixels: Vec<u8>,
}

impl<'a> Animation<'a> {
    /// Reads the structure of an animated file. The frames are not decoded yet.
    ///
    /// Fails for a still image. [`read_info`](crate::read_info) tells which one a file is.
    pub fn open(file: &'a [u8]) -> Result<Self, DecodeError> {
        let mut chunks = Chunks::of_file(file)?;
        let first = chunks.next_complete()?;
        let canvas = match first {
            Some(chunk) if &chunk.name == b"VP8X" => Canvas::read(chunk.data)?,
            _ => return Err(DecodeError::Invalid("the file is not an animation")),
        };
        let info = canvas.info();
        if !info.is_animated {
            return Err(DecodeError::Invalid("the file is not an animation"));
        }
        if info.width > MAX_DIMENSION || info.height > MAX_DIMENSION {
            return Err(DecodeError::Unsupported(
                "a canvas that is larger than a frame",
            ));
        }
        let mut animation = Animation {
            info,
            loop_count: 0,
            background: [0; 4],
            frames: Vec::new(),
        };
        let mut has_settings = false;
        while let Some(chunk) = chunks.next_complete()? {
            match &chunk.name {
                b"ANIM" if !has_settings => {
                    let &[b, g, r, a, count_low, count_high, ..] = chunk.data else {
                        return Err(DecodeError::Invalid("the ANIM chunk is too short"));
                    };
                    animation.background = [r, g, b, a];
                    animation.loop_count = u16::from_le_bytes([count_low, count_high]);
                    has_settings = true;
                }
                b"ANMF" if has_settings => {
                    animation.frames.push(read_frame(chunk.data, info)?);
                }
                b"ANMF" => return Err(DecodeError::Invalid("a frame comes before the settings")),
                _ => {}
            }
        }
        if animation.frames.is_empty() {
            return Err(DecodeError::Invalid("the animation has no frames"));
        }
        Ok(animation)
    }

    /// The width of the canvas in pixels.
    pub fn width(&self) -> u32 {
        self.info.width
    }

    /// The height of the canvas in pixels.
    pub fn height(&self) -> u32 {
        self.info.height
    }

    /// How often to play the animation. Zero means forever.
    pub fn loop_count(&self) -> u16 {
        self.loop_count
    }

    /// The RGBA color that the file suggests to show behind the animation.
    ///
    /// The decoded frames do not use it. They are transparent where nothing is drawn.
    pub fn background(&self) -> [u8; 4] {
        self.background
    }

    /// The number of frames, which is at least one.
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Decodes the frames one after the other.
    pub fn frames(&self) -> Frames<'_> {
        Frames {
            animation: self,
            next: 0,
            canvas: Vec::new(),
        }
    }
}

fn read_frame(data: &[u8], canvas: Info) -> Result<StoredFrame<'_>, DecodeError> {
    let (header, image) = data
        .split_first_chunk::<FRAME_HEADER_LENGTH>()
        .ok_or(DecodeError::Invalid("a frame is too short"))?;
    let number = |at: usize| read_u24([header[at], header[at + 1], header[at + 2]]);
    let (left, top) = (2 * number(0), 2 * number(3));
    let (width, height) = (number(6) + 1, number(9) + 1);
    if left + width > canvas.width || top + height > canvas.height {
        return Err(DecodeError::Invalid("a frame reaches outside the canvas"));
    }
    let (info, data) = find_image(Chunks::of_frame(image), true)?;
    if (info.width, info.height) != (width, height) {
        return Err(DecodeError::Invalid("a frame has an image of another size"));
    }
    Ok(StoredFrame {
        area: Area {
            left: left as usize,
            top: top as usize,
            width: width as usize,
            height: height as usize,
        },
        duration: number(12),
        flags: header[15],
        info,
        data,
    })
}

/// An iterator over the decoded frames of an [`Animation`]. It ends after an error.
pub struct Frames<'a> {
    animation: &'a Animation<'a>,
    next: usize,
    canvas: Vec<u8>,
}

impl Frames<'_> {
    fn draw(&mut self, frame: &StoredFrame) -> Result<(), DecodeError> {
        let width = self.animation.info.width as usize;
        // Decode first, so that a damaged file does not make us allocate a canvas for nothing.
        let pixels = decode_pixels(frame.info, &frame.data, ColorType::Rgba8)?;
        if self.canvas.is_empty() {
            self.canvas = vec![0; width * self.animation.info.height as usize * 4];
        }
        if let Some(previous) = self.next.checked_sub(1) {
            let previous = &self.animation.frames[previous];
            if previous.flags & DISPOSE_FLAG != 0 {
                for row in previous.area.rows(width) {
                    self.canvas[row].fill(0);
                }
            }
        }
        let rows = pixels.chunks_exact(frame.area.width * 4);
        for (to, from) in frame.area.rows(width).zip(rows) {
            let to = &mut self.canvas[to];
            if frame.flags & REPLACE_FLAG != 0 {
                to.copy_from_slice(from);
            } else {
                for (to, from) in to.chunks_exact_mut(4).zip(from.chunks_exact(4)) {
                    let over = [from[0], from[1], from[2], from[3]];
                    let under = [to[0], to[1], to[2], to[3]];
                    to.copy_from_slice(&blend(over, under));
                }
            }
        }
        Ok(())
    }
}

/// Draws a pixel over another one, with the same rounding as libwebp.
#[inline]
fn blend(over: [u8; 4], under: [u8; 4]) -> [u8; 4] {
    let over_alpha = u32::from(over[3]);
    if over_alpha == 255 || under[3] == 0 {
        return over;
    }
    if over_alpha == 0 {
        return under;
    }
    let under_alpha = (u32::from(under[3]) * (256 - over_alpha)) >> 8;
    let alpha = over_alpha + under_alpha;
    let scale = (1 << 24) / alpha;
    let mut out = [0, 0, 0, alpha as u8];
    for i in 0..3 {
        let sum = u32::from(over[i]) * over_alpha + u32::from(under[i]) * under_alpha;
        out[i] = ((sum * scale) >> 24) as u8;
    }
    out
}

impl Iterator for Frames<'_> {
    type Item = Result<Frame, DecodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        let frame = self.animation.frames.get(self.next)?;
        if let Err(error) = self.draw(frame) {
            self.next = usize::MAX;
            return Some(Err(error));
        }
        self.next += 1;
        Some(Ok(Frame {
            duration: frame.duration,
            pixels: self.canvas.clone(),
        }))
    }
}

/// How to compress a frame of an animation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Compression {
    /// Keep every pixel exactly.
    Lossless,
    /// Make the file smaller, at a quality from 0 to 100.
    Lossy(f32),
}

/// Makes an animated WebP file from whole frames. Only what changes between them is stored.
///
/// ```
/// use webp_tracer::{AnimationEncoder, Compression, Effort};
///
/// let mut encoder = AnimationEncoder::new(2, 1, 0)?;
/// encoder.add_frame(&[255, 0, 0, 255, 0, 0, 0, 0], 100, Compression::Lossless, Effort::Default)?;
/// encoder.add_frame(&[0, 0, 0, 0, 255, 0, 0, 255], 100, Compression::Lossless, Effort::Default)?;
/// let file = encoder.finish()?;
/// # Ok::<(), webp_tracer::EncodeError>(())
/// ```
pub struct AnimationEncoder {
    width: u32,
    height: u32,
    loop_count: u16,
    /// The pixels of the last frame, before compression.
    previous: Vec<u8>,
    /// Whether the last frame shows exactly those pixels, without any loss.
    is_exact: bool,
    frames: Vec<EncodedFrame>,
    has_alpha: bool,
}

struct EncodedFrame {
    area: Area,
    duration: u32,
    flags: u8,
    image: EncodedImage,
}

impl AnimationEncoder {
    /// Starts an animation that plays `loop_count` times, or forever if that is zero.
    pub fn new(width: u32, height: u32, loop_count: u16) -> Result<Self, EncodeError> {
        let max = MAX_DIMENSION - 1;
        if !(1..=max).contains(&width) || !(1..=max).contains(&height) {
            return Err(EncodeError::InvalidDimensions { width, height, max });
        }
        Ok(AnimationEncoder {
            width,
            height,
            loop_count,
            previous: Vec::new(),
            is_exact: false,
            frames: Vec::new(),
            has_alpha: false,
        })
    }

    /// Adds a frame of RGBA pixels that is shown for `duration` milliseconds.
    pub fn add_frame(
        &mut self,
        pixels: &[u8],
        duration: u32,
        compression: Compression,
        effort: Effort,
    ) -> Result<(), EncodeError> {
        check_input(
            pixels,
            self.width,
            self.height,
            ColorType::Rgba8,
            MAX_DIMENSION,
        )?;
        if duration > MAX_DURATION {
            return Err(EncodeError::InvalidDuration);
        }
        if let Compression::Lossy(quality) = compression {
            if !(0.0..=100.0).contains(&quality) {
                return Err(EncodeError::InvalidQuality);
            }
        }
        let canvas_width = self.width as usize;
        let is_lossless = compression == Compression::Lossless;
        // A lossless frame can't keep anything from a lossy one.
        let is_whole = self.previous.is_empty() || (is_lossless && !self.is_exact);
        let area = if is_whole {
            Area {
                left: 0,
                top: 0,
                width: canvas_width,
                height: self.height as usize,
            }
        } else {
            match changed_area(&self.previous, pixels, canvas_width) {
                Some(area) => area,
                None => {
                    // Nothing changed, so show the last frame for longer if possible.
                    if let Some(last) = self.frames.last_mut() {
                        if last.duration + duration <= MAX_DURATION {
                            last.duration += duration;
                            return Ok(());
                        }
                    }
                    Area {
                        left: 0,
                        top: 0,
                        width: 1,
                        height: 1,
                    }
                }
            }
        };
        let crop = |from: &[u8]| -> Vec<u8> {
            area.rows(canvas_width)
                .flat_map(|row| from[row].iter().copied())
                .collect()
        };
        let cropped = crop(pixels);
        let (width, height) = (area.width as u32, area.height as u32);
        let mut flags = REPLACE_FLAG;
        let image = match compression {
            Compression::Lossy(quality) => {
                compress_lossy(&cropped, width, height, ColorType::Rgba8, quality, effort)?
            }
            Compression::Lossless => {
                let mut best = compress(&cropped, width, height, ColorType::Rgba8, effort);
                if !is_whole {
                    let changes = only_changes(&crop(&self.previous), &cropped);
                    if let Some(changes) = changes {
                        let other = compress(&changes, width, height, ColorType::Rgba8, effort);
                        if other.len() < best.len() {
                            best = other;
                            flags = 0;
                        }
                    }
                }
                EncodedImage::Lossless(best)
            }
        };
        self.has_alpha |= pixels.chunks_exact(4).any(|p| p[3] != 255);
        self.frames.push(EncodedFrame {
            area,
            duration,
            flags,
            image,
        });
        self.is_exact = is_lossless;
        self.previous.clear();
        self.previous.extend_from_slice(pixels);
        Ok(())
    }

    /// Puts the file together. Fails if no frame was added.
    pub fn finish(self) -> Result<Vec<u8>, EncodeError> {
        if self.frames.is_empty() {
            return Err(EncodeError::NoFrames);
        }
        let uses_alpha = self.has_alpha || self.frames.iter().any(|f| f.flags & REPLACE_FLAG == 0);
        let flags = ANIMATION_FLAG | if uses_alpha { ALPHA_FLAG } else { 0 };
        let mut out = Vec::new();
        write_canvas(&mut out, flags, self.width, self.height);
        // A transparent background, and the number of loops.
        let [low, high] = self.loop_count.to_le_bytes();
        write_chunk(&mut out, b"ANIM", &[0, 0, 0, 0, low, high]);
        for frame in &self.frames {
            let mut data = Vec::new();
            write_u24(&mut data, frame.area.left as u32 / 2);
            write_u24(&mut data, frame.area.top as u32 / 2);
            write_u24(&mut data, frame.area.width as u32 - 1);
            write_u24(&mut data, frame.area.height as u32 - 1);
            write_u24(&mut data, frame.duration);
            data.push(frame.flags);
            frame.image.write_chunks(&mut data);
            write_chunk(&mut out, b"ANMF", &data);
        }
        write_file(&out).ok_or(EncodeError::TooLarge)
    }
}

/// The smallest area with all the changes, starting at even coordinates as the format needs.
fn changed_area(before: &[u8], after: &[u8], width: usize) -> Option<Area> {
    let (mut left, mut right) = (width, 0);
    let (mut top, mut bottom) = (usize::MAX, 0);
    let rows = before
        .chunks_exact(width * 4)
        .zip(after.chunks_exact(width * 4));
    for (y, (a, b)) in rows.enumerate() {
        if a == b {
            continue;
        }
        let differs = |(a, b): (&[u8], &[u8])| a != b;
        let mut pixels = a.chunks_exact(4).zip(b.chunks_exact(4));
        left = left.min(pixels.clone().position(differs).unwrap_or(width));
        right = right.max(pixels.rposition(differs).map_or(0, |x| x + 1));
        top = top.min(y);
        bottom = y + 1;
    }
    if bottom == 0 {
        return None;
    }
    let (left, top) = (left / 2 * 2, top / 2 * 2);
    Some(Area {
        left,
        top,
        width: right - left,
        height: bottom - top,
    })
}

/// Makes the pixels that stay the same transparent, so that the frame can be drawn over them.
///
/// This only works if there are some, and if all the others are opaque.
fn only_changes(before: &[u8], after: &[u8]) -> Option<Vec<u8>> {
    let mut out = after.to_vec();
    let mut has_same = false;
    for (pixel, before) in out.chunks_exact_mut(4).zip(before.chunks_exact(4)) {
        if pixel == before {
            pixel.fill(0);
            has_same = true;
        } else if pixel[3] != 255 {
            return None;
        }
    }
    has_same.then_some(out)
}
