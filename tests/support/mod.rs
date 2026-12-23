//! A small VP8L decoder, written from the specification to check the encoder.
//!
//! It favours simplicity over speed and panics on invalid files.

use std::collections::HashMap;

const CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn read(&mut self, count: usize) -> usize {
        (0..count).fold(0, |value, i| {
            let bit = self.data[self.at / 8] >> (self.at % 8) & 1;
            self.at += 1;
            value | usize::from(bit) << i
        })
    }
}

enum Code {
    One(usize),
    /// Symbols by the length and value of their code word.
    Many(HashMap<(usize, usize), usize>),
}

impl Code {
    fn from_lengths(lengths: &[usize]) -> Code {
        let used: Vec<usize> = (0..lengths.len()).filter(|&s| lengths[s] > 0).collect();
        if let [symbol] = used[..] {
            return Code::One(symbol);
        }
        let mut words = HashMap::new();
        let mut next = 0;
        for length in 1..=15 {
            next <<= 1;
            for &symbol in used.iter().filter(|&&s| lengths[s] == length) {
                words.insert((length, next), symbol);
                next += 1;
            }
        }
        assert_eq!(next, 1 << 15, "the prefix code is not complete");
        Code::Many(words)
    }

    fn read(&self, bits: &mut Bits) -> usize {
        match self {
            Code::One(symbol) => *symbol,
            Code::Many(words) => {
                let mut word = 0;
                for length in 1..=15 {
                    word = word << 1 | bits.read(1);
                    if let Some(&symbol) = words.get(&(length, word)) {
                        return symbol;
                    }
                }
                panic!("no such code word");
            }
        }
    }
}

fn read_code(bits: &mut Bits, alphabet: usize) -> Code {
    let mut lengths = vec![0; alphabet];
    if bits.read(1) == 1 {
        let two = bits.read(1) == 1;
        let first_bits = if bits.read(1) == 1 { 8 } else { 1 };
        lengths[bits.read(first_bits)] = 1;
        if two {
            lengths[bits.read(8)] = 1;
        }
        return Code::from_lengths(&lengths);
    }
    let mut code_lengths = [0; 19];
    let count = 4 + bits.read(4);
    for &symbol in &CODE_LENGTH_ORDER[..count] {
        code_lengths[symbol] = bits.read(3);
    }
    let code = Code::from_lengths(&code_lengths);
    let mut tokens = alphabet;
    if bits.read(1) == 1 {
        let size = 2 + 2 * bits.read(3);
        tokens = 2 + bits.read(size);
        assert!(tokens <= alphabet);
    }
    let (mut at, mut previous) = (0, 8);
    while at < alphabet && tokens > 0 {
        tokens -= 1;
        let (value, repeat) = match code.read(bits) {
            16 => (previous, 3 + bits.read(2)),
            17 => (0, 3 + bits.read(3)),
            18 => (0, 11 + bits.read(7)),
            length => (length, 1),
        };
        if value > 0 {
            previous = value;
        }
        lengths[at..at + repeat].fill(value);
        at += repeat;
    }
    Code::from_lengths(&lengths)
}

fn read_prefixed(bits: &mut Bits, prefix: usize) -> usize {
    if prefix < 4 {
        return prefix + 1;
    }
    let extra = (prefix - 2) >> 1;
    ((2 + (prefix & 1)) << extra) + bits.read(extra) + 1
}

/// The offsets in the order of their codes: by distance, then the larger row offset first,
/// then right before left. Offset pairs that the format leaves out are skipped.
fn near_offsets() -> Vec<(isize, isize)> {
    let mut offsets: Vec<(isize, isize)> = (0..8)
        .flat_map(|up| (-7..=8).map(move |left| (left, up)))
        .filter(|&(left, up)| up > 0 || left > 0)
        .collect();
    offsets.sort_by_key(|&(left, up)| (left * left + up * up, -up, -left));
    offsets
}

fn read_image(bits: &mut Bits, width: usize, height: usize, main: bool) -> Vec<u32> {
    let cache_bits = if bits.read(1) == 1 { bits.read(4) } else { 0 };
    assert!(cache_bits <= 11);
    let mut cache = vec![0u32; if cache_bits > 0 { 1 << cache_bits } else { 0 }];
    let mut tile_bits = 0;
    let mut group_map = Vec::new();
    if main && bits.read(1) == 1 {
        tile_bits = 2 + bits.read(3);
        let tile = 1 << tile_bits;
        group_map = read_image(bits, width.div_ceil(tile), height.div_ceil(tile), false);
    }
    let group_of = |p: u32| (p >> 8 & 0xffff) as usize;
    let groups = group_map.iter().map(|&p| group_of(p)).max().unwrap_or(0) + 1;
    let codes: Vec<[Code; 5]> = (0..groups)
        .map(|_| [280 + cache.len(), 256, 256, 256, 40].map(|size| read_code(bits, size)))
        .collect();

    let near = near_offsets();
    let mut pixels: Vec<u32> = Vec::new();
    while pixels.len() < width * height {
        let (x, y) = (pixels.len() % width, pixels.len() / width);
        let group = match group_map.as_slice() {
            [] => 0,
            map => {
                group_of(map[(y >> tile_bits) * width.div_ceil(1 << tile_bits) + (x >> tile_bits)])
            }
        };
        let [green, red, blue, alpha, distance] = &codes[group];
        let start = pixels.len();
        match green.read(bits) {
            g @ 0..=255 => {
                let r = red.read(bits);
                let b = blue.read(bits);
                let a = alpha.read(bits);
                pixels.push((a << 24 | r << 16 | g << 8 | b) as u32);
            }
            s @ 256..=279 => {
                let length = read_prefixed(bits, s - 256);
                let prefix = distance.read(bits);
                let code = read_prefixed(bits, prefix);
                let distance = match near.get(code - 1) {
                    Some(&(left, up)) => (up * width as isize + left).max(1) as usize,
                    None => code - near.len(),
                };
                for _ in 0..length {
                    pixels.push(pixels[pixels.len() - distance]);
                }
            }
            s => pixels.push(cache[s - 280]),
        }
        if cache_bits > 0 {
            for &p in &pixels[start..] {
                cache[(p.wrapping_mul(0x1e35a7bd) >> (32 - cache_bits)) as usize] = p;
            }
        }
    }
    assert_eq!(pixels.len(), width * height, "a copy runs past the end");
    pixels
}

enum Transform {
    Predict(usize, Vec<u32>),
    Color(usize, Vec<u32>),
    SubtractGreen,
    /// The width before packing, and the colors.
    Palette(usize, Vec<u32>),
}

fn channels(p: u32) -> [i32; 4] {
    p.to_be_bytes().map(i32::from)
}

fn pixel(f: impl Fn(usize) -> i32) -> u32 {
    u32::from_be_bytes(std::array::from_fn(|i| f(i) as u8))
}

fn add(a: u32, b: u32) -> u32 {
    pixel(|i| channels(a)[i] + channels(b)[i])
}

fn predict(mode: u32, l: u32, t: u32, tr: u32, tl: u32) -> u32 {
    let average = |a, b| pixel(|i| (channels(a)[i] + channels(b)[i]) / 2);
    let clamp = |v: i32| v.clamp(0, 255);
    match mode {
        0 => 0xff000000,
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => average(average(l, tr), t),
        6 => average(l, tl),
        7 => average(l, t),
        8 => average(tl, t),
        9 => average(t, tr),
        10 => average(average(l, tl), average(t, tr)),
        11 => {
            let far = |from: u32| -> i32 {
                (0..4)
                    .map(|i| {
                        let p = channels(l)[i] + channels(t)[i] - channels(tl)[i];
                        (p - channels(from)[i]).abs()
                    })
                    .sum()
            };
            if far(l) < far(t) {
                l
            } else {
                t
            }
        }
        12 => pixel(|i| clamp(channels(l)[i] + channels(t)[i] - channels(tl)[i])),
        13 => {
            let a = average(l, t);
            pixel(|i| clamp(channels(a)[i] + (channels(a)[i] - channels(tl)[i]) / 2))
        }
        _ => panic!("no such predictor"),
    }
}

fn undo(transform: &Transform, pixels: &mut Vec<u32>, width: &mut usize) {
    let w = *width;
    match transform {
        Transform::Predict(tile_bits, modes) => {
            for at in 0..pixels.len() {
                let (x, y) = (at % w, at / w);
                let predicted = match (x, y) {
                    (0, 0) => 0xff000000,
                    (_, 0) => pixels[at - 1],
                    (0, _) => pixels[at - w],
                    _ => {
                        let tile = (y >> tile_bits) * w.div_ceil(1 << tile_bits) + (x >> tile_bits);
                        let [l, t, tr, tl] = [1, w, w - 1, w + 1].map(|d| pixels[at - d]);
                        predict(modes[tile] >> 8 & 0xff, l, t, tr, tl)
                    }
                };
                pixels[at] = add(pixels[at], predicted);
            }
        }
        Transform::Color(tile_bits, multipliers) => {
            let delta = |m: i32, c: i32| (i32::from(m as i8) * i32::from(c as i8)) >> 5;
            for (at, p) in pixels.iter_mut().enumerate() {
                let (x, y) = (at % w, at / w);
                let tile = (y >> tile_bits) * w.div_ceil(1 << tile_bits) + (x >> tile_bits);
                let [_, red_to_blue, green_to_blue, green_to_red] = channels(multipliers[tile]);
                let [a, r, g, b] = channels(*p);
                let r = (r + delta(green_to_red, g)) & 0xff;
                let b = (b + delta(green_to_blue, g) + delta(red_to_blue, r)) & 0xff;
                *p = pixel(|i| [a, r, g, b][i]);
            }
        }
        Transform::SubtractGreen => {
            for p in pixels {
                let g = *p >> 8 & 0xff;
                *p = add(*p, g << 16 | g);
            }
        }
        Transform::Palette(full_width, palette) => {
            let packing = packing(palette.len());
            let index_bits = 8 >> packing;
            let mut output = Vec::new();
            for row in pixels.chunks(w) {
                output.extend((0..*full_width).map(|x| {
                    let byte = row[x >> packing] >> 8 & 0xff;
                    let shift = (x % (1 << packing)) * index_bits;
                    palette[(byte >> shift) as usize & ((1 << index_bits) - 1)]
                }));
            }
            *pixels = output;
            *width = *full_width;
        }
    }
}

fn packing(colors: usize) -> usize {
    match colors {
        0..=2 => 3,
        3..=4 => 2,
        5..=16 => 1,
        _ => 0,
    }
}

/// Decodes a WebP file to its width, height, alpha flag and RGBA bytes.
pub fn decode(file: &[u8]) -> (u32, u32, bool, Vec<u8>) {
    let size = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
    assert_eq!((&file[..4], &file[8..16]), (&b"RIFF"[..], &b"WEBPVP8L"[..]));
    assert_eq!(size(4) + 8, file.len());
    assert_eq!(size(16).next_multiple_of(2) + 20, file.len());

    let mut bits = Bits {
        data: &file[20..20 + size(16)],
        at: 0,
    };
    assert_eq!(bits.read(8), 0x2f);
    let full_width = bits.read(14) + 1;
    let height = bits.read(14) + 1;
    let has_alpha = bits.read(1) == 1;
    assert_eq!(bits.read(3), 0);

    let mut width = full_width;
    let mut transforms = Vec::new();
    while bits.read(1) == 1 {
        let kind = bits.read(2);
        transforms.push(match kind {
            0 | 1 => {
                let tile_bits = 2 + bits.read(3);
                let tile = 1 << tile_bits;
                let map = read_image(
                    &mut bits,
                    width.div_ceil(tile),
                    height.div_ceil(tile),
                    false,
                );
                if kind == 0 {
                    Transform::Predict(tile_bits, map)
                } else {
                    Transform::Color(tile_bits, map)
                }
            }
            2 => Transform::SubtractGreen,
            _ => {
                let colors = bits.read(8) + 1;
                let mut palette = read_image(&mut bits, colors, 1, false);
                for i in 1..colors {
                    palette[i] = add(palette[i], palette[i - 1]);
                }
                let before = width;
                width = width.div_ceil(1 << packing(colors));
                Transform::Palette(before, palette)
            }
        });
    }
    let mut pixels = read_image(&mut bits, width, height, true);
    assert_eq!(bits.at.div_ceil(8), bits.data.len(), "bytes are left over");
    for transform in transforms.iter().rev() {
        undo(transform, &mut pixels, &mut width);
    }
    let rgba = pixels
        .iter()
        .flat_map(|p| {
            let [a, r, g, b] = p.to_be_bytes();
            [r, g, b, a]
        })
        .collect();
    (full_width as u32, height as u32, has_alpha, rgba)
}
