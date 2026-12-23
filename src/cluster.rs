//! Sharing prefix codes between the tiles of an image that have similar statistics.

use crate::histogram::Layout;
use crate::lz77::Token;

/// Which group of prefix codes each square tile uses.
pub struct Groups {
    pub tile_bits: u32,
    pub tiles_wide: usize,
    /// The group of each tile, row by row.
    pub of_tile: Vec<usize>,
    /// The symbol counts of each group.
    pub counts: Vec<Vec<u32>>,
}

impl Groups {
    /// One group for the whole image.
    pub fn single(counts: Vec<u32>) -> Self {
        Groups {
            tile_bits: 0,
            tiles_wide: 0,
            of_tile: Vec::new(),
            counts: vec![counts],
        }
    }

    /// Returns the group used at a position, in an image of this width.
    #[inline]
    pub fn at(&self, position: usize, width: usize) -> usize {
        if self.counts.len() == 1 {
            return 0;
        }
        let (x, y) = (position % width, position / width);
        self.of_tile[(y >> self.tile_bits) * self.tiles_wide + (x >> self.tile_bits)]
    }
}

/// The non-zero counts of one tile.
struct Tile {
    symbols: Vec<(u32, u32)>,
}

impl Tile {
    fn add_to(&self, counts: &mut [u32]) {
        for &(symbol, count) in &self.symbols {
            counts[symbol as usize] += count;
        }
    }

    fn cost(&self, costs: &[f32]) -> f32 {
        self.symbols
            .iter()
            .map(|&(symbol, count)| costs[symbol as usize] * count as f32)
            .sum()
    }
}

fn collect_tiles(
    tokens: &[Token],
    layout: Layout,
    width: usize,
    tile_bits: u32,
    tile_count: usize,
) -> Vec<Tile> {
    let tiles_wide = width.div_ceil(1 << tile_bits);
    let mut symbols: Vec<Vec<u32>> = vec![Vec::new(); tile_count];
    let (mut x, mut y) = (0, 0);
    for &token in tokens {
        let tile = &mut symbols[(y >> tile_bits) * tiles_wide + (x >> tile_bits)];
        layout.for_each_symbol(token, |s| tile.push(s as u32));
        x += token.pixels();
        if x >= width {
            y += x / width;
            x %= width;
        }
    }
    symbols
        .into_iter()
        .map(|mut list| {
            list.sort_unstable();
            Tile {
                symbols: list
                    .chunk_by(|a, b| a == b)
                    .map(|run| (run[0], run.len() as u32))
                    .collect(),
            }
        })
        .collect()
}

/// Splits the image into tiles and finds at most `max_groups` groups for them.
pub fn group_tiles(
    tokens: &[Token],
    layout: Layout,
    width: usize,
    height: usize,
    tile_bits: u32,
    max_groups: usize,
) -> Groups {
    const ROUNDS: usize = 3;
    let tiles_wide = width.div_ceil(1 << tile_bits);
    let tile_count = tiles_wide * height.div_ceil(1 << tile_bits);
    let tiles = collect_tiles(tokens, layout, width, tile_bits, tile_count);

    // Start from tiles that take a similar number of bits per symbol.
    let global = layout.count(tokens);
    let global_costs = layout.symbol_costs(&global);
    let mut order: Vec<(f32, usize)> = tiles
        .iter()
        .enumerate()
        .map(|(i, tile)| {
            let symbols: u32 = tile.symbols.iter().map(|s| s.1).sum();
            (tile.cost(&global_costs) / symbols.max(1) as f32, i)
        })
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let seeds = max_groups.min(tile_count);
    let mut of_tile = vec![0; tile_count];
    for (rank, &(_, tile)) in order.iter().enumerate() {
        of_tile[tile] = rank * seeds / tile_count;
    }

    // Then move each tile to the group that codes it best.
    let mut counts = count_groups(&tiles, &of_tile, seeds, layout);
    for _ in 0..ROUNDS {
        let costs: Vec<Vec<f32>> = counts.iter().map(|c| layout.symbol_costs(c)).collect();
        for (tile, group) in tiles.iter().zip(&mut of_tile) {
            let mut best = tile.cost(&costs[*group]);
            for (candidate, table) in costs.iter().enumerate() {
                let cost = tile.cost(table);
                if cost < best {
                    best = cost;
                    *group = candidate;
                }
            }
        }
        counts = count_groups(&tiles, &of_tile, seeds, layout);
        // Drop the empty groups and renumber the rest. A tile left in an empty group has no
        // symbols of its own, so it can go anywhere.
        let mut kept = 0;
        let numbers: Vec<usize> = counts
            .iter()
            .map(|c| {
                let used = c.iter().any(|&n| n > 0);
                kept += usize::from(used);
                if used {
                    kept - 1
                } else {
                    0
                }
            })
            .collect();
        of_tile.iter_mut().for_each(|g| *g = numbers[*g]);
        counts.retain(|c| c.iter().any(|&n| n > 0));
    }

    merge_groups(&mut counts, &mut of_tile, layout);
    if counts.len() == 1 {
        return Groups::single(global);
    }
    Groups {
        tile_bits,
        tiles_wide,
        of_tile,
        counts,
    }
}

fn count_groups(tiles: &[Tile], of_tile: &[usize], groups: usize, layout: Layout) -> Vec<Vec<u32>> {
    let mut counts = vec![vec![0; layout.len()]; groups];
    for (tile, &group) in tiles.iter().zip(of_tile) {
        tile.add_to(&mut counts[group]);
    }
    counts
}

/// Joins the two groups that save the most by sharing codes, until no pair saves anything.
fn merge_groups(counts: &mut Vec<Vec<u32>>, of_tile: &mut [usize], layout: Layout) {
    let sum = |a: &[u32], b: &[u32]| -> Vec<u32> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
    let mut costs: Vec<f64> = counts.iter().map(|c| layout.cost(c)).collect();
    // `savings[b][a]` for each pair with `a < b`.
    let mut savings: Vec<Vec<f64>> = (0..counts.len())
        .map(|b| {
            (0..b)
                .map(|a| costs[a] + costs[b] - layout.cost(&sum(&counts[a], &counts[b])))
                .collect()
        })
        .collect();
    loop {
        let mut best = (0.0, 0, 0);
        for (b, row) in savings.iter().enumerate() {
            for (a, &saving) in row.iter().enumerate() {
                if saving > best.0 {
                    best = (saving, a, b);
                }
            }
        }
        let (saving, a, b) = best;
        if saving <= 0.0 {
            return;
        }

        // `b` joins `a`, and the last group takes its place.
        let last = counts.len() - 1;
        counts[a] = sum(&counts[a], &counts[b]);
        counts.swap_remove(b);
        costs.swap_remove(b);
        for group in of_tile.iter_mut() {
            if *group == b {
                *group = a;
            } else if *group == last {
                *group = b;
            }
        }
        let last_row = savings.pop().unwrap_or_default();
        if b < last {
            savings[b].copy_from_slice(&last_row[..b]);
            for other in b + 1..last {
                savings[other][b] = last_row[other];
            }
        }
        costs[a] = layout.cost(&counts[a]);
        for other in (0..counts.len()).filter(|&o| o != a) {
            let joined = layout.cost(&sum(&counts[a], &counts[other]));
            savings[a.max(other)][a.min(other)] = costs[a] + costs[other] - joined;
        }
    }
}
