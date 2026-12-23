/// The table of recently seen colors that the decoder keeps as well.
pub struct ColorCache {
    colors: Vec<u32>,
    shift: u32,
}

impl ColorCache {
    pub fn new(bits: u32) -> Self {
        debug_assert!((1..=11).contains(&bits));
        ColorCache {
            colors: vec![0; 1 << bits],
            shift: 32 - bits,
        }
    }

    /// The color at an index below the size of the cache.
    #[inline]
    pub fn get(&self, index: u16) -> u32 {
        self.colors[usize::from(index)]
    }

    /// Stores a color. Returns its index if it was already there.
    #[inline]
    pub fn insert(&mut self, color: u32) -> Option<u32> {
        let index = color.wrapping_mul(0x1e35_a7bd) >> self.shift;
        let slot = &mut self.colors[index as usize];
        let hit = *slot == color;
        *slot = color;
        hit.then_some(index)
    }
}
