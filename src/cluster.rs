//! Sharing prefix codes between the tiles of an image that have similar statistics.

use crate::histogram::{n_log_n, Layout};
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

/// How often each symbol of a tile is used.
struct Tile {
    /// The symbol in the high bits and its count in the low ones, for every symbol that is used.
    symbols: Box<[u32]>,
}

/// Enough for a tile of 512x512 pixels, the largest that the format has.
const COUNT_BITS: u32 = 20;

impl Tile {
    /// Makes a tile from a list of all its symbols, which is empty afterwards.
    fn new(list: &mut Vec<u16>) -> Self {
        list.sort_unstable();
        let runs = list.chunk_by(|a, b| a == b);
        let symbols = runs.map(|run| u32::from(run[0]) << COUNT_BITS | run.len() as u32);
        let symbols = symbols.collect();
        list.clear();
        Tile { symbols }
    }

    /// The symbols and their counts.
    #[inline]
    fn counts(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        let count = |s: u32| s & ((1 << COUNT_BITS) - 1);
        self.symbols
            .iter()
            .map(move |&s| ((s >> COUNT_BITS) as usize, count(s)))
    }

    fn add_to(&self, counts: &mut [u32]) {
        for (symbol, count) in self.counts() {
            counts[symbol] += count;
        }
    }

    fn cost(&self, costs: &[f32]) -> f32 {
        self.counts()
            .map(|(symbol, count)| costs[symbol] * count as f32)
            .sum()
    }
}

/// How many groups to price a tile for at once.
const LANES: usize = 8;

/// The bits that the symbols take in up to [`LANES`] groups, for each symbol.
struct CostTables(Vec<[f32; LANES]>);

impl CostTables {
    fn new(costs: &[Vec<f32>], symbols: usize) -> Self {
        // Groups that are not there are never the cheapest.
        let mut lanes = vec![[f32::INFINITY; LANES]; symbols];
        for (i, costs) in costs.iter().enumerate() {
            for (lanes, &cost) in lanes.iter_mut().zip(costs) {
                lanes[i] = cost;
            }
        }
        CostTables(lanes)
    }

    /// The bits for a tile in each group.
    fn price(&self, tile: &Tile) -> [f32; LANES] {
        let mut sums = [0.0; LANES];
        for (symbol, count) in tile.counts() {
            for (sum, cost) in sums.iter_mut().zip(&self.0[symbol]) {
                *sum += cost * count as f32;
            }
        }
        sums
    }
}

fn collect_tiles(
    tokens: impl Iterator<Item = Token>,
    layout: Layout,
    width: usize,
    tile_bits: u32,
    tile_count: usize,
) -> Vec<Tile> {
    let mut tiles = Vec::with_capacity(tile_count);
    // All the symbols of one row of tiles.
    let mut row: Vec<Vec<u16>> = vec![Vec::new(); width.div_ceil(1 << tile_bits)];
    let (mut x, mut y) = (0, 0);
    for token in tokens {
        while tiles.len() < (y >> tile_bits) * row.len() {
            tiles.extend(row.iter_mut().map(Tile::new));
        }
        let tile = &mut row[x >> tile_bits];
        layout.for_each_symbol(token, |s| tile.push(s as u16));
        x += token.pixels();
        if x >= width {
            y += x / width;
            x %= width;
        }
    }
    while tiles.len() < tile_count {
        tiles.extend(row.iter_mut().map(Tile::new));
    }
    tiles
}

/// Splits the image into tiles and finds at most `max_groups` groups for them.
pub fn group_tiles(
    tokens: impl Iterator<Item = Token>,
    layout: Layout,
    width: usize,
    height: usize,
    tile_bits: u32,
    max_groups: usize,
) -> Groups {
    let tiles_wide = width.div_ceil(1 << tile_bits);
    let tile_count = tiles_wide * height.div_ceil(1 << tile_bits);
    let tiles = collect_tiles(tokens, layout, width, tile_bits, tile_count);

    // Start from tiles that take a similar number of bits per symbol.
    let mut global = vec![0; layout.len()];
    tiles.iter().for_each(|tile| tile.add_to(&mut global));
    let global_costs = layout.symbol_costs(&global);
    let [.., alpha, _] = layout.alphabets();
    let mut order: Vec<(usize, f32, usize)> = tiles
        .iter()
        .enumerate()
        .map(|(i, tile)| {
            let symbols: u32 = tile.counts().map(|s| s.1).sum();
            let bits = tile.cost(&global_costs) / symbols.max(1) as f32;
            // Tiles with a single value of alpha come first, because it takes no bits for them.
            let alphas = tile.counts().filter(|s| alpha.contains(&s.0));
            (alphas.count().min(2), bits, i)
        })
        .collect();
    order.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let seeds = max_groups.min(tile_count);
    let mut of_tile = vec![0; tile_count];
    for (rank, &(_, _, tile)) in order.iter().enumerate() {
        of_tile[tile] = rank * seeds / tile_count;
    }

    let mut counts = count_groups(&tiles, &of_tile, seeds, layout);
    for _ in 0..2 {
        move_tiles(&tiles, &mut of_tile, &mut counts, &global, layout);
        merge_groups(&mut counts, &mut of_tile, layout);
    }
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

/// Moves each tile to the group that codes it best, a few times over.
fn move_tiles(
    tiles: &[Tile],
    of_tile: &mut [usize],
    counts: &mut Vec<Vec<u32>>,
    global: &[u32],
    layout: Layout,
) {
    const ROUNDS: usize = 3;
    for _ in 0..ROUNDS {
        let costs: Vec<Vec<f32>> = counts
            .iter()
            .map(|c| layout.smoothed_costs(c, global))
            .collect();
        let tables: Vec<CostTables> = costs
            .chunks(LANES)
            .map(|costs| CostTables::new(costs, layout.len()))
            .collect();
        let mut prices = Vec::with_capacity(tables.len());
        for (tile, group) in tiles.iter().zip(of_tile.iter_mut()) {
            prices.clear();
            prices.extend(tables.iter().map(|table| table.price(tile)));
            // It only moves if that saves something.
            let mut best = prices.as_flattened()[*group];
            for (candidate, &cost) in prices.as_flattened().iter().enumerate() {
                if cost < best {
                    best = cost;
                    *group = candidate;
                }
            }
        }
        *counts = count_groups(tiles, of_tile, counts.len(), layout);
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
    // Fewer groups also make the map of the tiles smaller, as far as it can be compressed.
    let mut sizes = vec![0; counts.len()];
    of_tile.iter().for_each(|&group| sizes[group] += 1);
    let map_saving = |a: u32, b: u32| 0.7 * (n_log_n(a + b) - n_log_n(a) - n_log_n(b));
    let mut costs: Vec<f64> = counts.iter().map(|c| layout.cost(c)).collect();
    // `savings[b][a]` for each pair with `a < b`.
    let mut savings: Vec<Vec<f64>> = (0..counts.len())
        .map(|b| {
            (0..b)
                .map(|a| {
                    let joined = layout.cost(&sum(&counts[a], &counts[b]));
                    costs[a] + costs[b] - joined + map_saving(sizes[a], sizes[b])
                })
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
        sizes[a] += sizes[b];
        sizes.swap_remove(b);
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
            savings[a.max(other)][a.min(other)] =
                costs[a] + costs[other] - joined + map_saving(sizes[a], sizes[other]);
        }
    }
}
