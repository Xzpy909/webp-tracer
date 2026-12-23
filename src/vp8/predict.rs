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

/// Predicts a square block of `size` pixels.
///
/// `has_top` and `has_left` tell whether the edges are inside the image.
pub fn predict(work: &mut Workspace, size: usize, mode: Mode, has_top: bool, has_left: bool) {
    match mode {
        Mode::Dc => {
            let top = work[1..=size].iter().map(|&p| u32::from(p));
            let left = (1..=size).map(|y| u32::from(work[y * STRIDE]));
            let size_bits = size.ilog2();
            let average = |sum: u32, bits: u32| ((sum + (1 << (bits - 1))) >> bits) as u8;
            let value = match (has_top, has_left) {
                (true, true) => average(top.chain(left).sum(), size_bits + 1),
                (true, false) => average(top.sum(), size_bits),
                (false, true) => average(left.sum(), size_bits),
                (false, false) => 128,
            };
            for row in work.chunks_exact_mut(STRIDE).skip(1).take(size) {
                row[1..=size].fill(value);
            }
        }
        Mode::TrueMotion => true_motion(work, ORIGIN, size),
        Mode::Vertical => {
            for y in 1..=size {
                work.copy_within(1..=size, y * STRIDE + 1);
            }
        }
        Mode::Horizontal => {
            for row in work.chunks_exact_mut(STRIDE).skip(1).take(size) {
                let left = row[0];
                row[1..=size].fill(left);
            }
        }
    }
}

#[inline]
fn true_motion(work: &mut Workspace, at: usize, size: usize) {
    let (above, rows) = work.split_at_mut(at - 1);
    let above = &above[at - STRIDE - 1..][..=size];
    let corner = i32::from(above[0]);
    for row in rows.chunks_mut(STRIDE).take(size) {
        let change = i32::from(row[0]) - corner;
        for (p, &top) in row[1..=size].iter_mut().zip(&above[1..]) {
            *p = (i32::from(top) + change).clamp(0, 255) as u8;
        }
    }
}

#[inline]
fn average2(a: u8, b: u8) -> u8 {
    ((u32::from(a) + u32::from(b) + 1) >> 1) as u8
}

#[inline]
fn average3(a: u8, b: u8, c: u8) -> u8 {
    ((u32::from(a) + 2 * u32::from(b) + u32::from(c) + 2) >> 2) as u8
}

/// Predicts the 4x4 block that starts at `at`.
pub fn predict_block(work: &mut Workspace, at: usize, mode: BlockMode) {
    if mode == BlockMode::TrueMotion {
        return true_motion(work, at, 4);
    }
    // The edge from the bottom left, around the corner, to the top right:
    // four pixels on the left, the corner, and eight pixels above.
    let above = at - STRIDE - 1;
    let mut edge = [0; 13];
    for (i, p) in edge[..4].iter_mut().enumerate() {
        *p = work[at - 1 + (3 - i) * STRIDE];
    }
    edge[4..].copy_from_slice(&work[above..above + 9]);
    // The averages of two or three neighbours on the edge, by the index of the middle one.
    let two = |i: usize| average2(edge[i], edge[i + 1]);
    let three = |i: usize| average3(edge[i - 1], edge[i], edge[i + 1]);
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
        BlockMode::TrueMotion => unreachable!("handled above"),
    };
    for (row, values) in work[at..].chunks_mut(STRIDE).zip(block) {
        row[..4].copy_from_slice(&values);
    }
}
