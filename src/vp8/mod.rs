//! VP8 key frames, which hold the pixels of lossy images. The decoder is here.

mod bool_reader;
mod bool_writer;
mod costs;
mod dct;
mod encoder;
mod lanes;
mod loop_filter;
mod perception;
mod predict;
mod quantize;
mod tables;

pub use encoder::encode_frame;

use crate::DecodeError;
use bool_reader::BoolReader;
use dct::{add_dc, add_inverse_dct, inverse_wht, Block};
use loop_filter::{filter_normally, filter_simply, Strength};
use predict::{predict, predict_block, BlockMode, Mode, Workspace, ORIGIN, STRIDE};
use tables::{
    CoefficientProbabilities, AC_STEPS, BLOCK_MODES, COEFFICIENT_UPDATES, DC_STEPS,
    DEFAULT_COEFFICIENTS, TOKENS,
};

/// The size of the header, in bytes.
pub const HEADER_LENGTH: usize = 10;
const START_CODE: [u8; 3] = [0x9d, 0x01, 0x2a];

/// What the uncompressed header at the start of a frame says.
#[derive(Clone, Copy)]
pub struct FrameHeader {
    pub width: u32,
    pub height: u32,
    /// The size of the partition that holds the compressed header and the modes.
    first_partition: usize,
}

/// One channel of the image, with sides that are whole macroblocks.
pub struct Plane {
    pub pixels: Vec<u8>,
    pub stride: usize,
}

pub fn read_header(data: &[u8]) -> Result<FrameHeader, DecodeError> {
    let &[t0, t1, t2, s0, s1, s2, w0, w1, h0, h1, ..] = data else {
        return Err(DecodeError::Truncated);
    };
    let tag = u32::from_le_bytes([t0, t1, t2, 0]);
    if tag & 1 != 0 {
        return Err(DecodeError::Invalid("the image is not a key frame"));
    }
    if tag >> 1 & 7 > 3 {
        return Err(DecodeError::Unsupported("an unknown version of VP8"));
    }
    if tag >> 4 & 1 == 0 {
        return Err(DecodeError::Invalid("the image is marked as hidden"));
    }
    if [s0, s1, s2] != START_CODE {
        return Err(DecodeError::Invalid("the VP8 signature is missing"));
    }
    // The two highest bits ask for scaling, which WebP ignores.
    let size = |low, high| u32::from(u16::from_le_bytes([low, high]) & 0x3fff);
    let header = FrameHeader {
        width: size(w0, w1),
        height: size(h0, h1),
        first_partition: (tag >> 5) as usize,
    };
    if header.width == 0 || header.height == 0 {
        return Err(DecodeError::Invalid("the image has no pixels"));
    }
    Ok(header)
}

/// Settings that can differ between the up to four segments of an image.
#[derive(Default)]
struct Segments {
    enabled: bool,
    /// Whether each macroblock says which segment it is in.
    has_map: bool,
    /// Whether the values below replace the ones for the whole image, or add to them.
    is_absolute: bool,
    quantizers: [i32; 4],
    filter_levels: [i32; 4],
    map_probabilities: [u8; 3],
}

impl Segments {
    fn read(bits: &mut BoolReader) -> Self {
        let mut segments = Segments {
            enabled: bits.read_flag(),
            // Without any values, all of them are zero, as in libwebp.
            is_absolute: true,
            ..Segments::default()
        };
        if segments.enabled {
            segments.has_map = bits.read_flag();
            if bits.read_flag() {
                segments.is_absolute = bits.read_flag();
                segments.quantizers = [(); 4].map(|_| bits.read_optional_signed(7).unwrap_or(0));
                segments.filter_levels = [(); 4].map(|_| bits.read_optional_signed(6).unwrap_or(0));
            }
            if segments.has_map {
                segments.map_probabilities = [(); 3].map(|_| {
                    if bits.read_flag() {
                        bits.read_number(8) as u8
                    } else {
                        255
                    }
                });
            }
        }
        segments
    }

    /// The value for a segment, given the one for the whole image.
    fn apply(&self, value: i32, for_segment: i32) -> i32 {
        match (self.enabled, self.is_absolute) {
            (false, _) => value,
            (true, true) => for_segment,
            (true, false) => value + for_segment,
        }
    }
}

struct FilterHeader {
    is_simple: bool,
    level: i32,
    sharpness: u8,
    /// What to add to the level of every macroblock, and of those with 4x4 predictions.
    adjustments: [i32; 2],
}

impl FilterHeader {
    fn read(bits: &mut BoolReader) -> Self {
        let mut header = FilterHeader {
            is_simple: bits.read_flag(),
            level: bits.read_number(6) as i32,
            sharpness: bits.read_number(3) as u8,
            adjustments: [0; 2],
        };
        let use_adjustments = bits.read_flag();
        if use_adjustments && bits.read_flag() {
            // Four are for reference frames and four for modes. Key frames use the first of each.
            let all = [(); 8].map(|_| bits.read_optional_signed(6).unwrap_or(0));
            header.adjustments = [all[0], all[4]];
        }
        header
    }

    fn strength(&self, segment_level: i32, uses_blocks: bool) -> Strength {
        let [for_all, for_blocks] = self.adjustments;
        let level = segment_level + for_all + if uses_blocks { for_blocks } else { 0 };
        let level = level.clamp(0, 63) as u8;
        let mut interior = level;
        if self.sharpness > 0 {
            interior >>= if self.sharpness > 4 { 2 } else { 1 };
            interior = interior.min(9 - self.sharpness);
        }
        Strength {
            level,
            interior: interior.max(1),
            inner_edges: uses_blocks,
        }
    }
}

/// The step sizes of the first and the other coefficients, for each kind of block.
struct Steps {
    luma: [i32; 2],
    luma_dc: [i32; 2],
    chroma: [i32; 2],
}

impl Steps {
    /// Looks up the steps for a quantizer index. The adjustments are for the first coefficients
    /// of luma, then for both kinds of the second luma level and of chroma.
    fn new(index: i32, adjustments: [i32; 5]) -> Self {
        let [luma_dc, second_dc, second_ac, chroma_dc, chroma_ac] = adjustments;
        let dc = |delta: i32, max| i32::from(DC_STEPS[(index + delta).clamp(0, max) as usize]);
        let ac = |delta: i32| i32::from(AC_STEPS[(index + delta).clamp(0, 127) as usize]);
        Steps {
            luma: [dc(luma_dc, 127), ac(0)],
            luma_dc: [2 * dc(second_dc, 127), (ac(second_ac) * 155 / 100).max(8)],
            chroma: [dc(chroma_dc, 117), ac(chroma_ac)],
        }
    }
}

/// Reads the step sizes of every segment.
fn read_steps(bits: &mut BoolReader, segments: &Segments) -> [Steps; 4] {
    let base = bits.read_number(7) as i32;
    let adjustments = [(); 5].map(|_| bits.read_optional_signed(4).unwrap_or(0));
    segments
        .quantizers
        .map(|for_segment| Steps::new(segments.apply(base, for_segment), adjustments))
}

/// How the luma of a macroblock is predicted.
enum LumaMode {
    Whole(Mode),
    Blocks([BlockMode; 16]),
}

struct Macroblock {
    segment: usize,
    has_no_coefficients: bool,
    luma: LumaMode,
    chroma: Mode,
}

fn read_block_mode(bits: &mut BoolReader, probabilities: &[u8; 9]) -> BlockMode {
    let mut read = |i: usize| bits.read(probabilities[i]);
    if !read(0) {
        BlockMode::Dc
    } else if !read(1) {
        BlockMode::TrueMotion
    } else if !read(2) {
        BlockMode::Vertical
    } else if !read(3) {
        if !read(4) {
            BlockMode::Horizontal
        } else if !read(5) {
            BlockMode::RightDown
        } else {
            BlockMode::VerticalRight
        }
    } else if !read(6) {
        BlockMode::LeftDown
    } else if !read(7) {
        BlockMode::VerticalLeft
    } else if !read(8) {
        BlockMode::HorizontalDown
    } else {
        BlockMode::HorizontalUp
    }
}

/// Reads how a macroblock is coded. `top` and `left` hold the modes of the blocks next to it.
fn read_macroblock(
    bits: &mut BoolReader,
    segments: &Segments,
    skip_probability: Option<u8>,
    top: &mut [BlockMode; 4],
    left: &mut [BlockMode; 4],
) -> Macroblock {
    let mut segment = 0;
    if segments.has_map {
        let [first, low, high] = segments.map_probabilities;
        segment = if bits.read(first) {
            2 + usize::from(bits.read(high))
        } else {
            usize::from(bits.read(low))
        };
    }
    let has_no_coefficients = skip_probability.is_some_and(|p| bits.read(p));
    let luma = if bits.read(145) {
        let mode = if bits.read(156) {
            if bits.read(128) {
                Mode::TrueMotion
            } else {
                Mode::Horizontal
            }
        } else if bits.read(163) {
            Mode::Vertical
        } else {
            Mode::Dc
        };
        *top = [mode.into(); 4];
        *left = [mode.into(); 4];
        LumaMode::Whole(mode)
    } else {
        let mut modes = [BlockMode::Dc; 16];
        for (row, left) in modes.chunks_exact_mut(4).zip(left) {
            for (mode, top) in row.iter_mut().zip(top.iter_mut()) {
                let probabilities = &BLOCK_MODES[*top as usize][*left as usize];
                *mode = read_block_mode(bits, probabilities);
                *top = *mode;
                *left = *mode;
            }
        }
        LumaMode::Blocks(modes)
    };
    let chroma = if !bits.read(142) {
        Mode::Dc
    } else if !bits.read(114) {
        Mode::Vertical
    } else if bits.read(183) {
        Mode::TrueMotion
    } else {
        Mode::Horizontal
    };
    Macroblock {
        segment,
        has_no_coefficients,
        luma,
        chroma,
    }
}

/// Whether the neighbouring blocks have coefficients, which tells how likely this one has some.
#[derive(Clone, Copy, Default)]
struct Neighbours {
    luma: [bool; 4],
    chroma: [[bool; 2]; 2],
    luma_dc: bool,
}

/// Reads the size of a coefficient that is larger than one.
#[inline(always)]
fn read_large_value(bits: &mut BoolReader, p: &[u8; 11]) -> i32 {
    if !bits.read(p[3]) {
        return if !bits.read(p[4]) {
            2
        } else {
            3 + i32::from(bits.read(p[5]))
        };
    }
    if !bits.read(p[6]) {
        return if !bits.read(p[7]) {
            5 + i32::from(bits.read(159))
        } else {
            7 + 2 * i32::from(bits.read(165)) + i32::from(bits.read(145))
        };
    }
    let high = bits.read(p[8]);
    let low = bits.read(p[9 + usize::from(high)]);
    let (first, extra_bits) = TOKENS[7 + 2 * usize::from(high) + usize::from(low)];
    let extra = extra_bits
        .iter()
        .fold(0, |value, &p| value << 1 | i32::from(bits.read(p)));
    first + extra
}

/// The order of the coefficients in the file.
const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
/// Which probabilities the coefficient at each place in that order uses.
const BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];

/// The probabilities for one type of block: for each place in the file and one after the last, by
/// the size of the coefficient before.
type Places = [[[u8; 11]; 3]; 17];

/// Lists the probabilities by place instead of by band, which saves a lookup for each coefficient.
fn spread_bands(probabilities: &CoefficientProbabilities) -> [Places; 4] {
    probabilities.map(|bands| std::array::from_fn(|at| bands[BANDS.get(at).copied().unwrap_or(0)]))
}

/// Reads the coefficients of a block from number `first` on.
///
/// Returns the number after the last one in the file, or `first` when there are none.
fn read_coefficients(
    bits: &mut BoolReader,
    places: &Places,
    neighbours_with_coefficients: usize,
    steps: [i32; 2],
    first: usize,
    block: &mut Block,
) -> usize {
    // A copy can stay in registers, which makes this much faster.
    let mut local = bits.clone();
    let end = read_all(
        &mut local,
        places,
        neighbours_with_coefficients,
        steps,
        first,
        block,
    );
    *bits = local;
    end
}

#[inline(always)]
fn read_all(
    bits: &mut BoolReader,
    places: &Places,
    neighbours_with_coefficients: usize,
    steps: [i32; 2],
    first: usize,
    block: &mut Block,
) -> usize {
    let mut p = &places[first][neighbours_with_coefficients];
    let mut at = first;
    while at < 16 {
        if !bits.read(p[0]) {
            return at;
        }
        while !bits.read(p[1]) {
            at += 1;
            if at == 16 {
                return 16;
            }
            p = &places[at][0];
        }
        let next = &places[at + 1];
        let value = if bits.read(p[2]) {
            let value = read_large_value(bits, p);
            p = &next[2];
            value
        } else {
            p = &next[1];
            1
        };
        let value = bits.read_sign(value);
        block[ZIGZAG[at]] = (value * steps[usize::from(at > 0)]) as i16;
        at += 1;
    }
    16
}

/// The coefficients of a block and which of them can be other than zero.
#[derive(Clone, Copy, Default)]
struct Residual {
    coefficients: Block,
    /// Whether any but the first one may be set.
    has_ac: bool,
}

impl Residual {
    fn is_empty(&self) -> bool {
        !self.has_ac && self.coefficients[0] == 0
    }

    /// Adds the pixels that the coefficients stand for to the block that starts at `at`.
    fn add_to(&self, work: &mut Workspace, at: usize) {
        if self.has_ac {
            add_inverse_dct(&self.coefficients, work, at);
        } else if self.coefficients[0] != 0 {
            add_dc(self.coefficients[0], work, at);
        }
    }
}

/// The residuals of a macroblock: 16 blocks of luma, then 4 for each chroma channel.
type Residuals = [Residual; 24];

/// Reads the residuals of a macroblock. All of them have to be empty before.
fn read_residuals(
    bits: &mut BoolReader,
    probabilities: &[Places; 4],
    steps: &Steps,
    has_luma_dc: bool,
    top: &mut Neighbours,
    left: &mut Neighbours,
    residuals: &mut Residuals,
) {
    let (luma, chroma) = residuals.split_at_mut(16);
    let (first, luma_type) = if has_luma_dc {
        // The first coefficients of all the luma blocks are transformed once more.
        let mut block = [0; 16];
        let context = usize::from(top.luma_dc) + usize::from(left.luma_dc);
        let end = read_coefficients(
            bits,
            &probabilities[1],
            context,
            steps.luma_dc,
            0,
            &mut block,
        );
        top.luma_dc = end > 0;
        left.luma_dc = end > 0;
        for (residual, dc) in luma.iter_mut().zip(inverse_wht(&block)) {
            residual.coefficients[0] = dc;
        }
        (1, 0)
    } else {
        (0, 3)
    };

    let mut read =
        |residual: &mut Residual, block_type, first, steps, top: &mut bool, left: &mut bool| {
            let bands = &probabilities[block_type];
            let context = usize::from(*top) + usize::from(*left);
            let end = read_coefficients(
                bits,
                bands,
                context,
                steps,
                first,
                &mut residual.coefficients,
            );
            residual.has_ac = end > 1;
            *top = end > first;
            *left = end > first;
        };
    for (row, left) in luma.chunks_exact_mut(4).zip(&mut left.luma) {
        for (residual, top) in row.iter_mut().zip(&mut top.luma) {
            read(residual, luma_type, first, steps.luma, top, left);
        }
    }
    for (channel, blocks) in chroma.chunks_exact_mut(4).enumerate() {
        for (row, left) in blocks.chunks_exact_mut(2).zip(&mut left.chroma[channel]) {
            for (residual, top) in row.iter_mut().zip(&mut top.chroma[channel]) {
                read(residual, 2, 0, steps.chroma, top, left);
            }
        }
    }
}

/// Copies the pixels around a block into the workspace.
///
/// Outside the image, everything above is 127 and everything to the left is 129.
fn load_edges<const SIZE: usize>(work: &mut Workspace, plane: &Plane, x: usize, y: usize) {
    let at = y * plane.stride + x;
    if y > 0 {
        let above = at - plane.stride;
        work[1..=SIZE].copy_from_slice(&plane.pixels[above..above + SIZE]);
        work[0] = if x > 0 { plane.pixels[above - 1] } else { 129 };
    } else {
        work[..=SIZE + 4].fill(127);
    }
    for row in 0..SIZE {
        work[(row + 1) * STRIDE] = if x > 0 {
            plane.pixels[at + row * plane.stride - 1]
        } else {
            129
        };
    }
}

/// Copies the four pixels to the right of those above a macroblock into the workspace.
///
/// The 4x4 blocks on the right have nothing decoded next to them, except for the first, so they
/// all use these pixels.
fn load_top_right(work: &mut Workspace, luma: &Plane, x: usize, y: usize) {
    if y > 0 {
        let above = (y - 1) * luma.stride + x;
        if x + 16 < luma.stride {
            work[17..21].copy_from_slice(&luma.pixels[above + 16..above + 20]);
        } else {
            let last = luma.pixels[above + 15];
            work[17..21].fill(last);
        }
    }
    for row in [4, 8, 12] {
        work.copy_within(17..21, row * STRIDE + 17);
    }
}

fn store_block<const SIZE: usize>(work: &Workspace, plane: &mut Plane, x: usize, y: usize) {
    for row in 0..SIZE {
        let from = &work[ORIGIN + row * STRIDE..][..SIZE];
        plane.pixels[(y + row) * plane.stride + x..][..SIZE].copy_from_slice(from);
    }
}

/// Where a 4x4 block starts in the workspace, when there are `wide` of them in a row.
fn block_offset(block: usize, wide: usize) -> usize {
    ORIGIN + (block / wide * STRIDE + block % wide) * 4
}

/// Decodes the pixels of a macroblock, before the loop filter.
fn reconstruct(
    planes: &mut [Plane; 3],
    mb_x: usize,
    mb_y: usize,
    macroblock: &Macroblock,
    residuals: Option<&Residuals>,
) {
    let mut work: Workspace = [0; 17 * STRIDE];
    let (has_top, has_left) = (mb_y > 0, mb_x > 0);

    let (x, y) = (mb_x * 16, mb_y * 16);
    let luma = &mut planes[0];
    load_edges::<16>(&mut work, luma, x, y);
    let luma_residuals = residuals.map(|r| &r[..16]).unwrap_or_default();
    match &macroblock.luma {
        LumaMode::Whole(mode) => {
            predict::<16>(&mut work, *mode, has_top, has_left);
            for (i, residual) in luma_residuals.iter().enumerate() {
                residual.add_to(&mut work, block_offset(i, 4));
            }
        }
        LumaMode::Blocks(modes) => {
            load_top_right(&mut work, luma, x, y);
            for (i, &mode) in modes.iter().enumerate() {
                let at = block_offset(i, 4);
                predict_block(&mut work, at, mode);
                if let Some(residual) = luma_residuals.get(i) {
                    residual.add_to(&mut work, at);
                }
            }
        }
    }
    store_block::<16>(&work, luma, x, y);

    let (x, y) = (mb_x * 8, mb_y * 8);
    for (channel, plane) in planes[1..].iter_mut().enumerate() {
        load_edges::<8>(&mut work, plane, x, y);
        predict::<8>(&mut work, macroblock.chroma, has_top, has_left);
        if let Some(residuals) = residuals {
            let blocks = &residuals[16 + 4 * channel..][..4];
            for (i, residual) in blocks.iter().enumerate() {
                residual.add_to(&mut work, block_offset(i, 2));
            }
        }
        store_block::<8>(&work, plane, x, y);
    }
}

/// Splits the rest of the data into the partitions that hold the coefficients.
fn split_partitions(data: &[u8], count: usize) -> Result<Vec<BoolReader<'_>>, DecodeError> {
    let (sizes, mut rest) = data
        .split_at_checked(3 * (count - 1))
        .ok_or(DecodeError::Truncated)?;
    let mut partitions = Vec::with_capacity(count);
    for size in sizes.chunks_exact(3) {
        let size = u32::from_le_bytes([size[0], size[1], size[2], 0]) as usize;
        let (partition, after) = rest.split_at_checked(size).ok_or(DecodeError::Truncated)?;
        partitions.push(BoolReader::new(partition));
        rest = after;
    }
    partitions.push(BoolReader::new(rest));
    Ok(partitions)
}

/// Decodes a frame to its luma plane and two chroma planes, which have half the size.
pub fn decode_frame(data: &[u8]) -> Result<[Plane; 3], DecodeError> {
    let header = read_header(data)?;
    let (first, rest) = data[HEADER_LENGTH..]
        .split_at_checked(header.first_partition)
        .ok_or(DecodeError::Truncated)?;
    let mut bits = BoolReader::new(first);

    // The color space, and a promise that no pixel needs clamping. Neither changes anything here.
    bits.read_number(2);
    let segments = Segments::read(&mut bits);
    let filter = FilterHeader::read(&mut bits);
    let partition_count = 1 << bits.read_number(2);
    let mut partitions = split_partitions(rest, partition_count)?;
    let steps = read_steps(&mut bits, &segments);
    // Whether to keep the probabilities for later frames, which a WebP image does not have.
    bits.read_flag();
    let mut probabilities = DEFAULT_COEFFICIENTS;
    for (value, &update) in probabilities
        .as_flattened_mut()
        .as_flattened_mut()
        .as_flattened_mut()
        .iter_mut()
        .zip(
            COEFFICIENT_UPDATES
                .as_flattened()
                .as_flattened()
                .as_flattened(),
        )
    {
        if bits.read(update) {
            *value = bits.read_number(8) as u8;
        }
    }
    let probabilities = spread_bands(&probabilities);
    let skip_probability = bits.read_flag().then(|| bits.read_number(8) as u8);
    if bits.is_overrun() {
        return Err(DecodeError::Truncated);
    }

    let mbs_wide = (header.width as usize).div_ceil(16);
    let mbs_high = (header.height as usize).div_ceil(16);
    let mut planes = [16, 8, 8].map(|size| Plane {
        pixels: vec![0; mbs_wide * size * mbs_high * size],
        stride: mbs_wide * size,
    });
    let mut strengths = Vec::with_capacity(mbs_wide * mbs_high);
    let mut top_modes = vec![[BlockMode::Dc; 4]; mbs_wide];
    let mut top_neighbours = vec![Neighbours::default(); mbs_wide];
    let mut residuals = [Residual::default(); 24];
    for mb_y in 0..mbs_high {
        let tokens = &mut partitions[mb_y % partition_count];
        let mut left_modes = [BlockMode::Dc; 4];
        let mut left = Neighbours::default();
        for mb_x in 0..mbs_wide {
            let macroblock = read_macroblock(
                &mut bits,
                &segments,
                skip_probability,
                &mut top_modes[mb_x],
                &mut left_modes,
            );
            let has_luma_dc = matches!(macroblock.luma, LumaMode::Whole(_));
            let top = &mut top_neighbours[mb_x];
            let has_residuals = if macroblock.has_no_coefficients {
                for side in [top, &mut left] {
                    *side = Neighbours {
                        // Only macroblocks that have this level change its state.
                        luma_dc: side.luma_dc && !has_luma_dc,
                        ..Neighbours::default()
                    };
                }
                false
            } else {
                read_residuals(
                    tokens,
                    &probabilities,
                    &steps[macroblock.segment],
                    has_luma_dc,
                    top,
                    &mut left,
                    &mut residuals,
                );
                residuals.iter().any(|r| !r.is_empty())
            };
            if bits.is_overrun() || tokens.is_overrun() {
                return Err(DecodeError::Truncated);
            }
            let used = has_residuals.then_some(&residuals);
            reconstruct(&mut planes, mb_x, mb_y, &macroblock, used);
            if !macroblock.has_no_coefficients {
                residuals.fill(Residual::default());
            }

            let level = segments.apply(filter.level, segments.filter_levels[macroblock.segment]);
            let mut strength = filter.strength(level, !has_luma_dc);
            strength.inner_edges |= has_residuals;
            strengths.push(strength);
        }
    }

    // Predictions use the pixels from before the filter, so it has to wait until here.
    if filter.level > 0 {
        apply_filter(&mut planes, mbs_wide, filter.is_simple, strengths);
    }
    Ok(planes)
}

fn apply_filter(
    planes: &mut [Plane; 3],
    mbs_wide: usize,
    is_simple: bool,
    strengths: impl IntoIterator<Item = Strength>,
) {
    for (i, strength) in strengths.into_iter().enumerate() {
        let (mb_x, mb_y) = (i % mbs_wide, i / mbs_wide);
        if strength.level == 0 {
            continue;
        }
        if is_simple {
            filter_simply(&mut planes[0], mb_x, mb_y, strength);
        } else {
            filter_normally(planes, mb_x, mb_y, strength);
        }
    }
}
