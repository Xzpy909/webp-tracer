/// Reads bits that were coded with an arithmetic coder, each with its own probability.
pub struct BoolReader<'a> {
    data: &'a [u8],
    value: u64,
    /// The size of the current interval, minus one.
    range: u32,
    /// How many bits of `value` are left below the eight in use. Negative when it needs more.
    bits: i32,
    overrun: bool,
}

impl<'a> BoolReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BoolReader {
            data,
            value: 0,
            range: 254,
            bits: -8,
            overrun: false,
        }
    }

    /// Whether more was read than the data has. What was read after its end is meaningless.
    pub fn is_overrun(&self) -> bool {
        self.overrun
    }

    #[inline]
    fn load(&mut self) {
        if let Some((bytes, rest)) = self.data.split_first_chunk::<8>() {
            // Seven of the eight bytes fit.
            self.value = self.value << 56 | u64::from_be_bytes(*bytes) >> 8;
            self.bits += 56;
            self.data = &self.data[self.data.len() - rest.len() - 1..];
        } else {
            let byte = match self.data.split_first() {
                Some((&byte, rest)) => {
                    self.data = rest;
                    byte
                }
                None => {
                    self.overrun = true;
                    0
                }
            };
            self.value = self.value << 8 | u64::from(byte);
            self.bits += 8;
        }
    }

    /// Reads a bit that is zero with a probability of `probability / 256`.
    #[inline]
    pub fn read(&mut self, probability: u8) -> bool {
        if self.bits < 0 {
            self.load();
        }
        let split = (self.range * u32::from(probability)) >> 8;
        let bit = (self.value >> self.bits) as u32 > split;
        let size = if bit {
            self.value -= u64::from(split + 1) << self.bits;
            self.range - split
        } else {
            split + 1
        };
        // Bring the interval back to at least 128.
        let shift = size.leading_zeros() - 24;
        self.range = (size << shift) - 1;
        self.bits -= shift as i32;
        bit
    }

    #[inline]
    pub fn read_flag(&mut self) -> bool {
        self.read(128)
    }

    /// Reads a number, highest bit first.
    pub fn read_number(&mut self, bits: u32) -> u32 {
        (0..bits).fold(0, |value, _| value << 1 | u32::from(self.read_flag()))
    }

    /// Reads a number followed by its sign.
    pub fn read_signed(&mut self, bits: u32) -> i32 {
        let value = self.read_number(bits) as i32;
        if self.read_flag() {
            -value
        } else {
            value
        }
    }

    /// Reads a signed number that is only there after a set flag.
    pub fn read_optional_signed(&mut self, bits: u32) -> Option<i32> {
        self.read_flag().then(|| self.read_signed(bits))
    }
}
