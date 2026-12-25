//! Predicting blocks from the pixels above and to the left of them.

/// How a whole 16x16 luma or 8x8 chroma block is predicted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The average of the edges.
    Dc,
    /// The left edge, plus the change along the top edge.
    TrueMotion,
    Vertical,
    Horizontal,
}

/// How a 4x4 luma block is predicted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlockMode {
    #[default]
    Dc,
    TrueMotion,
    Vertical,
    Horizontal,
    RightDown,
    VerticalRight,
    LeftDown,
    VerticalLeft,
    HorizontalDown,
    HorizontalUp,
}

impl Mode {
    pub const ALL: [Mode; 4] = [Mode::Dc, Mode::TrueMotion, Mode::Vertical, Mode::Horizontal];
}

impl BlockMode {
    /// All the modes, in the order of their numbers.
    pub const ALL: [BlockMode; 10] = [
        BlockMode::Dc,
        BlockMode::TrueMotion,
        BlockMode::Vertical,
        BlockMode::Horizontal,
        BlockMode::RightDown,
        BlockMode::VerticalRight,
        BlockMode::LeftDown,
        BlockMode::VerticalLeft,
        BlockMode::HorizontalDown,
        BlockMode::HorizontalUp,
    ];
}

impl From<Mode> for BlockMode {
    fn from(mode: Mode) -> Self {
        match mode {
            Mode::Dc => BlockMode::Dc,
            Mode::TrueMotion => BlockMode::TrueMotion,
            Mode::Vertical => BlockMode::Vertical,
            Mode::Horizontal => BlockMode::Horizontal,
        }
    }
}

/// The row length of a [`Workspace`].
pub const STRIDE: usize = 32;
/// Where the pixels of the block start in a [`Workspace`].
pub const ORIGIN: usize = STRIDE + 1;

/// A block of up to 16x16 pixels, with one row above it and one column to its left.
///
/// The rows continue for four pixels past the block, for the 4x4 blocks that look there.
pub type Workspace = [u8; 17 * STRIDE];

/// Predicts a square block with sides of `SIZE` pixels.
///
/// `has_top` and `has_left` tell whether the edges are inside the image.
pub fn predict<const SIZE: usize>(work: &mut Workspace, mode: Mode, has_top: bool, has_left: bool) {
    let mut above = [0; SIZE];
    above.copy_from_slice(&work[1..=SIZE]);
    match mode {
        Mode::Dc => {
            let top = above.iter().map(|&p| u32::from(p));
            let left = (1..=SIZE).map(|y| u32::from(work[y * STRIDE]));
            let size_bits = SIZE.ilog2();
            let average = |sum: u32, bits: u32| ((sum + (1 << (bits - 1))) >> bits) as u8;
            let value = match (has_top, has_left) {
                (true, true) => average(top.chain(left).sum(), size_bits + 1),
                (true, false) => average(top.sum(), size_bits),
                (false, true) => average(left.sum(), size_bits),
                (false, false) => 128,
            };
            fill_rows(work, ORIGIN, |_| [value; SIZE]);
        }
        Mode::TrueMotion => true_motion::<SIZE>(work, ORIGIN),
        Mode::Vertical => fill_rows(work, ORIGIN, |_| above),
        Mode::Horizontal => fill_rows(work, ORIGIN, |left| [left; SIZE]),
    }
}

/// Sets each row of the block that starts at `at`, given the pixel to the left of it.
#[inline(always)]
fn fill_rows<const SIZE: usize>(work: &mut Workspace, at: usize, row: impl Fn(u8) -> [u8; SIZE]) {
    for y in 0..SIZE {
        let line = &mut work[at - 1 + y * STRIDE..][..=SIZE];
        let pixels = row(line[0]);
        line[1..].copy_from_slice(&pixels);
    }
}

#[inline]
fn true_motion<const SIZE: usize>(work: &mut Workspace, at: usize) {
    let corner = i16::from(work[at - STRIDE - 1]);
    let mut above = [0; SIZE];
    above.copy_from_slice(&work[at - STRIDE..][..SIZE]);
    let above = above.map(i16::from);
    fill_rows(work, at, |left| {
        let change = i16::from(left) - corner;
        let mut row = [0; SIZE];
        for (p, top) in row.iter_mut().zip(above) {
            *p = (top + change).clamp(0, 255) as u8;
        }
        row
    });
}

#[inline]
fn average2(a: u8, b: u8) -> u8 {
    ((u32::from(a) + u32::from(b) + 1) >> 1) as u8
}

#[inline]
fn average3(a: u8, b: u8, c: u8) -> u8 {
    ((u32::from(a) + 2 * u32::from(b) + u32::from(c) + 2) >> 2) as u8
}

/// The pixels around a 4x4 block: from the bottom left, around the corner, to the top right.
///
/// There are four on the left, the corner, and eight above.
type Edge = [u8; 13];

#[inline]
fn load_edge(work: &Workspace, at: usize) -> Edge {
    let above = at - STRIDE - 1;
    let mut edge = [0; 13];
    for (i, p) in edge[..4].iter_mut().enumerate() {
        *p = work[at - 1 + (3 - i) * STRIDE];
    }
    edge[4..].copy_from_slice(&work[above..above + 9]);
    edge
}

/// Predicts the 4x4 block that starts at `at`.
pub fn predict_block(work: &mut Workspace, at: usize, mode: BlockMode) {
    let block = block_pixels(&Averages::new(load_edge(work, at)), mode);
    store_pixels(work, at, &block);
}

/// The predictions of all modes for the block that starts at `at`, in the order of their numbers.
pub fn predict_all(work: &Workspace, at: usize) -> [[u8; 16]; 10] {
    let averages = Averages::new(load_edge(work, at));
    let mut blocks = [[0; 16]; 10];
    for (block, mode) in blocks.iter_mut().zip(BlockMode::ALL) {
        *block = block_pixels(&averages, mode);
    }
    blocks
}

/// Puts the pixels of a 4x4 block into the workspace.
#[inline]
pub fn store_pixels(work: &mut Workspace, at: usize, block: &[u8; 16]) {
    for y in 0..4 {
        work[at + y * STRIDE..][..4].copy_from_slice(&block[4 * y..][..4]);
    }
}

/// An edge with its averages, by the index of the first or the middle value that they are of.
struct Averages {
    edge: Edge,
    two: [u8; 12],
    three: [u8; 12],
}

impl Averages {
    #[inline]
    fn new(edge: Edge) -> Self {
        let mut two = [0; 12];
        let mut three = [0; 12];
        for i in 0..12 {
            two[i] = average2(edge[i], edge[i + 1]);
        }
        for i in 1..12 {
            three[i] = average3(edge[i - 1], edge[i], edge[i + 1]);
        }
        Averages { edge, two, three }
    }
}

#[inline]
fn block_pixels(averages: &Averages, mode: BlockMode) -> [u8; 16] {
    let Averages { edge, two, three } = averages;
    let two = |i: usize| two[i];
    let three = |i: usize| three[i];
    const CORNER: usize = 4;
    const TOP: usize = 5;

    let block: [[u8; 4]; 4] = match mode {
        BlockMode::Dc => {
            let sides = edge[..CORNER].iter().chain(&edge[TOP..TOP + 4]);
            let sum: u32 = sides.map(|&p| u32::from(p)).sum();
            [[((sum + 4) >> 3) as u8; 4]; 4]
        }
        BlockMode::Vertical => [[0, 1, 2, 3].map(|x| three(TOP + x)); 4],
        BlockMode::Horizontal => [
            three(3),
            three(2),
            three(1),
            average3(edge[1], edge[0], edge[0]),
        ]
        .map(|p| [p; 4]),
        BlockMode::RightDown => [0, 1, 2, 3].map(|y| [0, 1, 2, 3].map(|x| three(CORNER + x - y))),
        BlockMode::LeftDown => {
            let last = average3(edge[11], edge[12], edge[12]);
            [0, 1, 2, 3].map(|y| {
                [0, 1, 2, 3].map(|x| {
                    if x + y == 6 {
                        last
                    } else {
                        three(TOP + 1 + x + y)
                    }
                })
            })
        }
        BlockMode::VerticalRight => {
            let even = [two(4), two(5), two(6), two(7)];
            let odd = [three(4), three(5), three(6), three(7)];
            [
                even,
                odd,
                [three(3), even[0], even[1], even[2]],
                [three(2), odd[0], odd[1], odd[2]],
            ]
        }
        BlockMode::VerticalLeft => [
            [two(5), two(6), two(7), two(8)],
            [three(6), three(7), three(8), three(9)],
            [two(6), two(7), two(8), three(10)],
            [three(7), three(8), three(9), three(11)],
        ],
        BlockMode::HorizontalDown => [
            [two(3), three(4), three(5), three(6)],
            [two(2), three(3), two(3), three(4)],
            [two(1), three(2), two(2), three(3)],
            [two(0), three(1), two(1), three(2)],
        ],
        BlockMode::HorizontalUp => {
            let bottom = edge[0];
            let last = average3(edge[1], bottom, bottom);
            [
                [two(2), three(2), two(1), three(1)],
                [two(1), three(1), two(0), last],
                [two(0), last, bottom, bottom],
                [bottom; 4],
            ]
        }
        BlockMode::TrueMotion => [3, 2, 1, 0].map(|left| {
            let change = i16::from(edge[left]) - i16::from(edge[CORNER]);
            let above = [edge[TOP], edge[TOP + 1], edge[TOP + 2], edge[TOP + 3]];
            above.map(|top| (i16::from(top) + change).clamp(0, 255) as u8)
        }),
    };
    let mut pixels = [0; 16];
    pixels.copy_from_slice(block.as_flattened());
    pixels
}
