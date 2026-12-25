//! Choosing how to code an image and writing the VP8L bitstream.

use crate::bit_writer::BitWriter;
use crate::cluster::{group_tiles, Groups};
use crate::histogram::{entropy_bits, Layout};
use crate::huffman::PrefixCode;
use crate::lz77::{prefix_encode, DistanceCodes, Matches, Parse, SearchLimits, Steps, Token};
use crate::palette;
use crate::pixel::{alpha, blue, green, red, OPAQUE_BLACK};
use crate::transform::{
    decorrelate_colors, predict_spatially, subtract_green, TileMap, COLOR_TRANSFORM,
    PALETTE_TRANSFORM, PREDICTOR_TRANSFORM, SUBTRACT_GREEN_TRANSFORM,
};
use crate::Effort;

/// What each [`Effort`] stands for.
struct Settings {
    search: SearchLimits,
    predictors: &'static [u32],
    cache_bits: &'static [u32],
    max_groups: usize,
    max_tiles: usize,
    /// How often to look for the cheapest tokens again with updated costs.
    parses: usize,
    /// Code the image in every way that may be the smallest, not only the most promising.
    try_all: bool,
}

impl Settings {
    /// How to look for matches when only an estimate of the size is needed.
    fn quick_search(&self) -> SearchLimits {
        if self.parses == 0 {
            // The image is coded with this one, so it does not have to be done again for that.
            return self.search;
        }
        SearchLimits {
            chain: 4,
            good_length: 16,
        }
    }

    fn new(effort: Effort) -> Self {
        match effort {
            Effort::Fast => Settings {
                search: SearchLimits {
                    chain: 8,
                    good_length: 32,
                },
                predictors: &[1, 2, 7, 11, 12],
                cache_bits: &[0, 6, 10],
                max_groups: 24,
                max_tiles: 1024,
                parses: 0,
                try_all: false,
            },
            Effort::Default => Settings {
                search: SearchLimits {
                    chain: 48,
                    good_length: 128,
                },
                predictors: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
                cache_bits: &[0, 2, 4, 6, 8, 10],
                max_groups: 48,
                max_tiles: 2048,
                parses: 1,
                try_all: false,
            },
            Effort::Best => Settings {
                search: SearchLimits {
                    chain: 256,
                    good_length: 256,
                },
                predictors: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
                cache_bits: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                max_groups: 128,
                max_tiles: 8192,
                parses: 3,
                try_all: true,
            },
        }
    }
}

/// An image after some transforms, with what the decoder needs to undo them.
#[derive(Clone)]
struct Candidate {
    pixels: Vec<u32>,
    width: usize,
    palette: Option<Vec<u32>>,
    green_subtracted: bool,
    predictors: Option<TileMap>,
    colors: Option<TileMap>,
    /// The parse to code the image with, if it is known already.
    steps: Option<Steps>,
}

impl Candidate {
    fn plain(pixels: Vec<u32>, width: usize) -> Self {
        Candidate {
            pixels,
            width,
            palette: None,
            green_subtracted: false,
            predictors: None,
            colors: None,
            steps: None,
        }
    }

    fn replace_with_indices(self, palette: Vec<u32>) -> Self {
        let packed = palette::apply(&self.pixels, self.width, &palette);
        let packed_width = self
            .width
            .div_ceil(1 << palette::packing_bits(palette.len()));
        Candidate {
            palette: Some(palette),
            ..Candidate::plain(packed, packed_width)
        }
    }

    fn subtract_green(mut self) -> Self {
        subtract_green(&mut self.pixels);
        self.green_subtracted = true;
        self
    }

    fn predict(mut self, tile_bits: u32, settings: &Settings) -> Self {
        let map = predict_spatially(&mut self.pixels, self.width, tile_bits, settings.predictors);
        self.predictors = Some(map);
        self
    }

    fn decorrelate(mut self, height: usize, tile_bits: u32) -> Self {
        self.colors = decorrelate_colors(&mut self.pixels, self.width, height, tile_bits);
        self
    }

    /// Estimates the size in bits from a quick parse.
    fn quick_cost(&mut self, settings: &Settings) -> f64 {
        let codes = DistanceCodes::new(self.width);
        let parse = Matches::find(&self.pixels, self.width, &codes, settings.quick_search())
            .parse_lazily(literal_bits(&self.pixels));
        let cost = [0, 8].map(|cache_bits| {
            let layout = Layout::new(cache_bits);
            layout.cost(&layout.count(parse.tokens(cache_bits)))
        });
        let palette_bits = self.palette.as_ref().map_or(0, |p| p.len() * 12);
        let cost = cost[0].min(cost[1]) + parse.extra_bits() as f64 + palette_bits as f64;
        if settings.parses == 0 {
            self.steps = Some(parse.into_steps());
        }
        cost
    }

    fn write(self, height: usize, settings: &Settings, mut out: BitWriter) -> Vec<u8> {
        if let Some(palette) = &self.palette {
            out.write(1, 1);
            out.write(PALETTE_TRANSFORM, 2);
            out.write(palette.len() as u32 - 1, 8);
            let deltas = palette::deltas(palette);
            write_small_image(&deltas, deltas.len(), settings, &mut out);
        }
        if self.green_subtracted {
            out.write(1, 1);
            out.write(SUBTRACT_GREEN_TRANSFORM, 2);
        }
        for (kind, map) in [
            (PREDICTOR_TRANSFORM, &self.predictors),
            (COLOR_TRANSFORM, &self.colors),
        ] {
            if let Some(map) = map {
                out.write(1, 1);
                out.write(kind, 2);
                out.write(map.tile_bits - 2, 3);
                write_small_image(&map.values, map.width, settings, &mut out);
            }
        }
        out.write(0, 1);
        write_main_image(
            &self.pixels,
            self.steps,
            self.width,
            height,
            settings,
            &mut out,
        );
        out.finish()
    }
}

/// The candidates that may turn out to be the smallest.
struct Shortlist {
    /// Estimates more than this many times the lowest one are never the smallest in practice.
    margin: f64,
    /// The candidates with their estimated sizes.
    list: Vec<(f64, Candidate)>,
}

impl Shortlist {
    /// Adds a candidate, and drops the ones that have no chance any more.
    fn add(&mut self, mut candidate: Candidate, settings: &Settings) {
        // Most often the last one stays. The parse of another one can be made again, and until
        // then its memory is of better use.
        self.list.iter_mut().for_each(|(_, c)| c.steps = None);
        self.list.push((candidate.quick_cost(settings), candidate));
        let lowest = self.list.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
        self.list.retain(|c| c.0 <= lowest * self.margin);
    }
}

pub fn encode_vp8l(
    pixels: impl Iterator<Item = u32> + Clone,
    width: usize,
    height: usize,
    effort: Effort,
) -> Vec<u8> {
    let has_alpha = pixels.clone().any(|p| alpha(p) != 255);
    let mut out = BitWriter::default();
    out.write(0x2f, 8);
    out.write(width as u32 - 1, 14);
    out.write(height as u32 - 1, 14);
    out.write(u32::from(has_alpha), 1);
    out.write(0, 3);
    encode_after(&out, pixels, width, height, effort)
}

/// Encodes the alpha channel of a lossy image, as a stream without a header.
pub fn encode_alpha_stream(
    alpha: impl Iterator<Item = u8> + Clone,
    width: usize,
    height: usize,
    effort: Effort,
) -> Vec<u8> {
    let pixels = alpha.map(|a| OPAQUE_BLACK | u32::from(a) << 8);
    encode_after(&BitWriter::default(), pixels, width, height, effort)
}

/// Encodes an image after a header.
fn encode_after(
    header: &BitWriter,
    pixels: impl Iterator<Item = u32> + Clone,
    width: usize,
    height: usize,
    effort: Effort,
) -> Vec<u8> {
    let settings = Settings::new(effort);
    find_candidates(pixels, width, height, &settings)
        .list
        .into_iter()
        .map(|(_, c)| c.write(height, &settings, header.clone()))
        .min_by_key(Vec::len)
        .unwrap_or_default()
}

/// Tries the combinations of transforms that are worth it on this image.
fn find_candidates(
    pixels: impl Iterator<Item = u32> + Clone,
    width: usize,
    height: usize,
    settings: &Settings,
) -> Shortlist {
    // A new copy of the image for every candidate, so that none has to be kept.
    let plain = || Candidate::plain(pixels.clone().collect(), width);
    let tile_bits = tile_bits_for(width, height, 4, settings.max_tiles);
    let color_tile_bits = tile_bits.max(5);
    let mut shortlist = Shortlist {
        margin: if settings.try_all { 1.25 } else { 1.0 },
        list: Vec::new(),
    };

    let palette = palette::collect(pixels.clone());
    let has_palette = palette.is_some();
    if let Some(sorted) = palette {
        // The index of a gray value works as well as the value itself.
        let is_gray = sorted.iter().all(|&p| is_opaque_gray(p));
        let mut palettes = vec![sorted];
        if settings.try_all {
            let mut similar = palettes[0].clone();
            palette::sort_by_similarity(&mut similar);
            if similar != palettes[0] {
                palettes.push(similar);
            }
        }
        for palette in palettes {
            let indexed = plain().replace_with_indices(palette);
            shortlist.add(indexed.clone(), settings);
            shortlist.add(indexed.predict(tile_bits, settings), settings);
        }
        if is_gray {
            return shortlist;
        }
    } else {
        shortlist.add(plain(), settings);
    }
    shortlist.add(
        plain()
            .subtract_green()
            .predict(tile_bits, settings)
            .decorrelate(height, color_tile_bits),
        settings,
    );
    if settings.try_all {
        if !has_palette {
            shortlist.add(plain().subtract_green(), settings);
        }
        shortlist.add(
            plain()
                .predict(tile_bits, settings)
                .decorrelate(height, color_tile_bits),
            settings,
        );
    }
    shortlist
}

fn is_opaque_gray(p: u32) -> bool {
    alpha(p) == 255 && red(p) == green(p) && blue(p) == green(p)
}

/// The smallest tile size, at least `min_bits`, that gives no more than `max_tiles` tiles.
fn tile_bits_for(width: usize, height: usize, min_bits: u32, max_tiles: usize) -> u32 {
    (min_bits..9)
        .find(|&bits| width.div_ceil(1 << bits) * height.div_ceil(1 << bits) <= max_tiles)
        .unwrap_or(9)
}

/// The average bits for a pixel when every one of them is a literal.
fn literal_bits(pixels: &[u32]) -> f64 {
    let layout = Layout::new(0);
    let mut counts = vec![0; layout.len()];
    for &color in pixels {
        layout
            .literal(color)
            .into_iter()
            .for_each(|s| counts[s] += 1);
    }
    let bits: f64 = layout
        .alphabets()
        .into_iter()
        .map(|r| entropy_bits(&counts[r]))
        .sum();
    bits / pixels.len() as f64
}

/// Picks the color cache size that makes the tokens cheapest.
fn choose_cache(parse: &Parse, choices: &[u32]) -> u32 {
    let mut best = (f64::INFINITY, 0);
    for &bits in choices {
        let layout = Layout::new(bits);
        let cost = layout.cost(&layout.count(parse.tokens(bits)));
        if cost < best.0 {
            best = (cost, bits);
        }
    }
    best.1
}

/// Writes the transform data and maps, which always use a single group of codes.
fn write_small_image(pixels: &[u32], width: usize, settings: &Settings, out: &mut BitWriter) {
    let codes = DistanceCodes::new(width);
    let matches = Matches::find(pixels, width, &codes, settings.search);
    let mut parse = matches.clone().parse_lazily(literal_bits(pixels));
    let cache_bits = choose_cache(&parse, settings.cache_bits);
    let layout = Layout::new(cache_bits);
    let mut counts = layout.count(parse.tokens(cache_bits));
    let mut cost = layout.cost(&counts) + parse.extra_bits() as f64;
    for _ in 0..settings.parses {
        let costs = [layout.symbol_costs(&counts)];
        let new_parse = matches.parse_cheapest(cache_bits, &costs, |_| 0);
        let new_counts = layout.count(new_parse.tokens(cache_bits));
        let new_cost = layout.cost(&new_counts) + new_parse.extra_bits() as f64;
        if new_cost >= cost {
            break;
        }
        (parse, counts, cost) = (new_parse, new_counts, new_cost);
    }
    write_cache_info(cache_bits, out);
    let groups = Groups::single(counts);
    write_tokens(parse.tokens(cache_bits), &groups, layout, width, out);
}

fn write_main_image(
    pixels: &[u32],
    steps: Option<Steps>,
    width: usize,
    height: usize,
    settings: &Settings,
    out: &mut BitWriter,
) {
    let codes = DistanceCodes::new(width);
    let mut matches = None;
    let mut parse = if let Some(steps) = steps {
        Parse::from_steps(pixels, &codes, steps)
    } else {
        let found = Matches::find(pixels, width, &codes, settings.search);
        matches = (settings.parses > 0).then(|| found.clone());
        found.parse_lazily(literal_bits(pixels))
    };
    let cache_bits = choose_cache(&parse, settings.cache_bits);
    let layout = Layout::new(cache_bits);
    let tile_bits = tile_bits_for(width, height, 4, settings.max_tiles);
    let group = |parse: &Parse| {
        group_tiles(
            parse.tokens(cache_bits),
            layout,
            width,
            height,
            tile_bits,
            settings.max_groups,
        )
    };

    let mut groups;
    if let Some(matches) = matches {
        // Each parse goes before the next one is made, because they take a lot of memory.
        let costs = [layout.symbol_costs(&layout.count(parse.tokens(cache_bits)))];
        drop(parse);
        parse = matches.parse_cheapest(cache_bits, &costs, |_| 0);
        groups = group(&parse);
        for _ in 0..settings.parses {
            let costs: Vec<_> = groups
                .counts
                .iter()
                .map(|c| layout.symbol_costs(c))
                .collect();
            drop(parse);
            parse = matches.parse_cheapest(cache_bits, &costs, |at| groups.at(at, width));
            groups = group(&parse);
        }
    } else {
        groups = group(&parse);
    }

    write_cache_info(cache_bits, out);
    if groups.counts.len() == 1 {
        out.write(0, 1);
    } else {
        out.write(1, 1);
        out.write(groups.tile_bits - 2, 3);
        let map: Vec<u32> = groups
            .of_tile
            .iter()
            .map(|&group| OPAQUE_BLACK | (group as u32) << 8)
            .collect();
        write_small_image(&map, groups.tiles_wide, settings, out);
    }
    write_tokens(parse.tokens(cache_bits), &groups, layout, width, out);
}

fn write_cache_info(cache_bits: u32, out: &mut BitWriter) {
    out.write(u32::from(cache_bits > 0), 1);
    if cache_bits > 0 {
        out.write(cache_bits, 4);
    }
}

fn write_tokens(
    tokens: impl Iterator<Item = Token>,
    groups: &Groups,
    layout: Layout,
    width: usize,
    out: &mut BitWriter,
) {
    let codes: Vec<[PrefixCode; 5]> = groups
        .counts
        .iter()
        .map(|counts| {
            layout
                .alphabets()
                .map(|range| PrefixCode::build_and_write(&counts[range], out))
        })
        .collect();
    let mut at = 0;
    for token in tokens {
        let [green, red, blue, alpha, distance] = &codes[groups.at(at, width)];
        match token {
            Token::Literal(color) => {
                let [a, r, g, b] = color.to_be_bytes().map(usize::from);
                green.write_symbol(g, out);
                red.write_symbol(r, out);
                blue.write_symbol(b, out);
                alpha.write_symbol(a, out);
            }
            Token::Cached(index) => green.write_symbol(layout.cached(index), out),
            Token::Copy {
                length,
                distance_code,
            } => {
                let (prefix, extra_bits, extra) = prefix_encode(length);
                green.write_symbol(layout.length(prefix), out);
                out.write(extra, extra_bits);
                let (prefix, extra_bits, extra) = prefix_encode(distance_code);
                distance.write_symbol(prefix as usize, out);
                out.write(extra, extra_bits);
            }
        }
        at += token.pixels();
    }
}
