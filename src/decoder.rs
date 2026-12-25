//! Reading the VP8L bitstream.

use crate::bit_reader::BitReader;
use crate::color_cache::ColorCache;
use crate::inverse::{add_green, add_predictions, correlate_colors, look_up_colors};
use crate::lz77::NEAR_OFFSETS;
use crate::palette::packing_bits;
use crate::pixel::{add, green, OPAQUE_BLACK};
use crate::prefix_table::PrefixTable;
use crate::transform::{
    TileMap, COLOR_TRANSFORM, PALETTE_TRANSFORM, PREDICTOR_TRANSFORM, SUBTRACT_GREEN_TRANSFORM,
};
use crate::{DecodeError, Info};

const SIGNATURE: u32 = 0x2f;
/// The size of the header, in bytes.
pub const HEADER_LENGTH: usize = 5;

/// A transform that the encoder applied, with what is needed to undo it.
enum Transform {
    Predictors(TileMap),
    Colors(TileMap),
    SubtractGreen,
    Palette {
        colors: Vec<u32>,
        /// The width before the indices were packed.
        width: usize,
    },
}

pub fn read_header(bits: &mut BitReader) -> Result<Info, DecodeError> {
    let signature = bits.read(8);
    let info = Info {
        width: bits.read(14) + 1,
        height: bits.read(14) + 1,
        has_alpha: bits.read_flag(),
        is_animated: false,
    };
    let version = bits.read(3);
    bits.check()?;
    if signature != SIGNATURE {
        return Err(DecodeError::Invalid("the VP8L signature is missing"));
    }
    if version != 0 {
        return Err(DecodeError::Unsupported("an unknown version of VP8L"));
    }
    Ok(info)
}

/// Decodes a whole VP8L stream to its pixels.
pub fn decode_vp8l(data: &[u8]) -> Result<Vec<u32>, DecodeError> {
    let mut bits = BitReader::new(data);
    let info = read_header(&mut bits)?;
    read_stream(&mut bits, info.width as usize, info.height as usize)
}

/// Decodes the alpha channel of a lossy image, a stream without a header.
pub fn decode_alpha_stream(
    data: &[u8],
    width: usize,
    height: usize,
) -> Result<Vec<u8>, DecodeError> {
    let pixels = read_stream(&mut BitReader::new(data), width, height)?;
    Ok(pixels.into_iter().map(|p| green(p) as u8).collect())
}

fn read_stream(
    bits: &mut BitReader,
    full_width: usize,
    height: usize,
) -> Result<Vec<u32>, DecodeError> {
    // The width of the stored image, which packing makes smaller.
    let mut width = full_width;

    let mut transforms: Vec<Transform> = Vec::new();
    let mut seen = [false; 4];
    while bits.read_flag() {
        let kind = bits.read(2);
        if std::mem::replace(&mut seen[kind as usize], true) {
            return Err(DecodeError::Invalid("a transform is used twice"));
        }
        transforms.push(match kind {
            PREDICTOR_TRANSFORM => Transform::Predictors(read_map(bits, width, height)?),
            COLOR_TRANSFORM => Transform::Colors(read_map(bits, width, height)?),
            SUBTRACT_GREEN_TRANSFORM => Transform::SubtractGreen,
            _ => {
                debug_assert_eq!(kind, PALETTE_TRANSFORM);
                let count = bits.read(8) as usize + 1;
                let mut colors = read_image(bits, count, 1, false)?;
                let mut previous = 0;
                for color in &mut colors {
                    previous = add(*color, previous);
                    *color = previous;
                }
                let full_width = width;
                width = width.div_ceil(1 << packing_bits(count));
                Transform::Palette {
                    colors,
                    width: full_width,
                }
            }
        });
    }

    let mut pixels = read_image(bits, width, height, true)?;
    for transform in transforms.iter().rev() {
        match transform {
            Transform::Predictors(map) => add_predictions(&mut pixels, width, map),
            Transform::Colors(map) => correlate_colors(&mut pixels, width, map),
            Transform::SubtractGreen => add_green(&mut pixels),
            Transform::Palette {
                colors,
                width: full_width,
            } => {
                pixels = look_up_colors(&pixels, *full_width, colors);
                width = *full_width;
            }
        }
    }
    Ok(pixels)
}

/// Reads an image that holds one value per tile.
fn read_map(bits: &mut BitReader, width: usize, height: usize) -> Result<TileMap, DecodeError> {
    let tile_bits = 2 + bits.read(3);
    let tiles_wide = width.div_ceil(1 << tile_bits);
    let tiles_high = height.div_ceil(1 << tile_bits);
    Ok(TileMap {
        tile_bits,
        width: tiles_wide,
        values: read_image(bits, tiles_wide, tiles_high, false)?,
    })
}

/// The five prefix codes that are used together.
struct Group {
    green: PrefixTable,
    red: PrefixTable,
    blue: PrefixTable,
    alpha: PrefixTable,
    distance: PrefixTable,
    /// The red, blue and alpha of every literal, when they are always the same.
    fixed_channels: Option<u32>,
}

impl Group {
    fn read(bits: &mut BitReader, cache_size: usize) -> Result<Self, DecodeError> {
        let green = PrefixTable::read(bits, 256 + 24 + cache_size)?;
        let red = PrefixTable::read(bits, 256)?;
        let blue = PrefixTable::read(bits, 256)?;
        let alpha = PrefixTable::read(bits, 256)?;
        let distance = PrefixTable::read(bits, 40)?;
        let fixed_channels = match [&red, &blue, &alpha].map(PrefixTable::only_symbol) {
            [Some(r), Some(b), Some(a)] => Some(argb(a, r, 0, b)),
            _ => None,
        };
        Ok(Group {
            green,
            red,
            blue,
            alpha,
            distance,
            fixed_channels,
        })
    }
}

#[inline]
fn argb(a: u16, r: u16, g: u16, b: u16) -> u32 {
    u32::from(a) << 24 | u32::from(r) << 16 | u32::from(g) << 8 | u32::from(b)
}

/// The prefix codes of an image, and which of them each tile uses.
struct Groups {
    list: Vec<Group>,
    /// Missing when the whole image uses one group.
    map: Option<TileMap>,
}

impl Groups {
    fn read(
        bits: &mut BitReader,
        map: Option<TileMap>,
        cache_size: usize,
    ) -> Result<Self, DecodeError> {
        let Some(mut map) = map else {
            let list = vec![Group::read(bits, cache_size)?];
            return Ok(Groups { list, map: None });
        };
        for value in &mut map.values {
            *value = *value >> 8 & 0xffff;
        }
        // Only the groups that a tile uses are kept, but the others are in the file as well.
        let count = map.values.iter().max().map_or(0, |&m| m as usize + 1);
        let mut used = vec![false; count];
        for &value in &map.values {
            used[value as usize] = true;
        }
        let mut list = Vec::new();
        let mut numbers = Vec::with_capacity(count);
        for used in used {
            let group = Group::read(bits, cache_size)?;
            numbers.push(list.len() as u32);
            if used {
                list.push(group);
            }
        }
        for value in &mut map.values {
            *value = numbers[*value as usize];
        }
        Ok(Groups {
            list,
            map: Some(map),
        })
    }

    /// The group at a pixel, and how many pixels of the row it lasts for.
    #[inline]
    fn at(&self, position: usize, width: usize) -> (&Group, usize) {
        let Some(map) = &self.map else {
            return (&self.list[0], usize::MAX);
        };
        let (x, y) = (position % width, position / width);
        let (tile_x, tile_y) = (x >> map.tile_bits, y >> map.tile_bits);
        let group = &self.list[map.values[tile_y * map.width + tile_x] as usize];
        let end = ((tile_x + 1) << map.tile_bits).min(width);
        (group, end - x)
    }
}

/// Reads the value that a length or distance symbol starts.
#[inline]
fn read_prefixed(bits: &mut BitReader, symbol: u16) -> usize {
    let symbol = u32::from(symbol);
    if symbol < 4 {
        return symbol as usize + 1;
    }
    let extra_bits = (symbol - 2) >> 1;
    (((2 + (symbol & 1)) << extra_bits) + bits.read(extra_bits) + 1) as usize
}

/// How many pixels back a distance code points.
#[inline]
fn pixel_distance(code: usize, width: usize) -> usize {
    match NEAR_OFFSETS.get(code - 1) {
        Some(&(left, up)) => (usize::from(up) * width)
            .saturating_add_signed(left.into())
            .max(1),
        None => code - NEAR_OFFSETS.len(),
    }
}

/// Repeats the pixels from `distance` back, which may include some that this call writes.
#[inline]
fn copy_pixels(pixels: &mut [u32], at: usize, distance: usize, length: usize) {
    let from = at - distance;
    if length < 8 {
        // Too short for the calls below to pay off.
        let pixels = &mut pixels[from..at + length];
        for i in 0..length {
            pixels[distance + i] = pixels[i];
        }
    } else if distance >= length {
        pixels.copy_within(from..from + length, at);
    } else if distance == 1 {
        let color = pixels[from];
        pixels[at..at + length].fill(color);
    } else {
        for i in at..at + length {
            pixels[i] = pixels[i - distance];
        }
    }
}

/// Reads an image: the main one, or one of the small ones that describe the transforms.
fn read_image(
    bits: &mut BitReader,
    width: usize,
    height: usize,
    is_main: bool,
) -> Result<Vec<u32>, DecodeError> {
    let cache_bits = if bits.read_flag() {
        Some(bits.read(4))
    } else {
        None
    };
    if cache_bits.is_some_and(|b| !(1..=11).contains(&b)) {
        return Err(DecodeError::Invalid("the color cache has a wrong size"));
    }
    let map = if is_main && bits.read_flag() {
        Some(read_map(bits, width, height)?)
    } else {
        None
    };
    let groups = Groups::read(bits, map, cache_bits.map_or(0, |b| 1 << b))?;
    bits.check()?;

    let mut cache = cache_bits.map(ColorCache::new);
    // The cache is brought up to date only when a pixel is read from it.
    let mut cached = 0;
    let total = width * height;
    let mut pixels = vec![OPAQUE_BLACK; total];
    let mut at = 0;
    // A copy can stay in registers, which makes this much faster.
    let mut local = bits.clone();
    while at < total {
        let bits = &mut local;
        let (group, tile_left) = groups.at(at, width);
        let run_end = at.saturating_add(tile_left).min(total);
        while at < run_end {
            let symbol = group.green.read_symbol(bits);
            if symbol < 256 {
                pixels[at] = match group.fixed_channels {
                    Some(channels) => channels | u32::from(symbol) << 8,
                    None => {
                        // Three symbols take at most 45 bits, so there are enough for these two.
                        let red = group.red.read_loaded(bits);
                        let blue = group.blue.read_loaded(bits);
                        let alpha = group.alpha.only_symbol();
                        let alpha = alpha.unwrap_or_else(|| group.alpha.read_symbol(bits));
                        argb(alpha, red, symbol, blue)
                    }
                };
                at += 1;
            } else if symbol < 256 + 24 {
                let length = read_prefixed(bits, symbol - 256);
                let distance_symbol = group.distance.read_symbol(bits);
                let distance = pixel_distance(read_prefixed(bits, distance_symbol), width);
                if distance > at || length > total - at {
                    bits.check()?;
                    return Err(DecodeError::Invalid("a copy reaches outside the image"));
                }
                copy_pixels(&mut pixels, at, distance, length);
                at += length;
            } else {
                // Only a code with a cache has these symbols.
                let Some(cache) = &mut cache else {
                    return Err(DecodeError::Invalid("there is no color cache"));
                };
                for &color in &pixels[cached..at] {
                    cache.insert(color);
                }
                cached = at;
                pixels[at] = cache.get(symbol - 256 - 24);
                at += 1;
            }
        }
        bits.check()?;
    }
    *bits = local;
    Ok(pixels)
}
