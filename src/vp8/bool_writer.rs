/// Codes bits with an arithmetic coder, each with its own probability.
pub struct BoolWriter {
    bytes: Vec<u8>,
    /// The low end of the current interval. Its top bits are still waiting to be written.
    low: u64,
    /// The size of the interval, from 128 to 255.
    range: u32,
    /// How many bits of `low` are above the eight in use.
    waiting: u32,
}

impl BoolWriter {
    pub fn new() -> Self {
        BoolWriter {
            bytes: Vec::new(),
            low: 0,
            range: 255,
            waiting: 0,
        }
    }

    /// Writes a bit that is expected to be zero with a probability of `probability / 256`.
    #[inline]
    pub fn write(&mut self, bit: bool, probability: u8) {
        let split = 1 + (((self.range - 1) * u32::from(probability)) >> 8);
        if bit {
            self.low += u64::from(split);
            self.range -= split;
        } else {
            self.range = split;
        }
        let shift = self.range.leading_zeros() - 24;
        self.range <<= shift;
        self.low <<= shift;
        self.waiting += shift;
        if self.waiting >= 40 {
            self.move_bytes(8);
        }
    }

    /// Moves whole bytes out of `low`, until fewer than `keep` bits are waiting.
    fn move_bytes(&mut self, keep: u32) {
        // The additions may have carried into the bytes that are already out.
        if self.low >> (self.waiting + 8) != 0 {
            for byte in self.bytes.iter_mut().rev() {
                *byte = byte.wrapping_add(1);
                if *byte != 0 {
                    break;
                }
            }
            self.low &= (1 << (self.waiting + 8)) - 1;
        }
        while self.waiting >= keep {
            self.bytes.push((self.low >> self.waiting) as u8);
            self.low &= (1 << self.waiting) - 1;
            self.waiting -= 8;
        }
    }

    pub fn write_flag(&mut self, bit: bool) {
        self.write(bit, 128);
    }

    /// Writes a number, highest bit first.
    pub fn write_number(&mut self, value: u32, bits: u32) {
        for i in (0..bits).rev() {
            self.write_flag(value >> i & 1 != 0);
        }
    }

    /// Writes a number other than zero with its sign, or only a flag for zero.
    pub fn write_optional_signed(&mut self, value: i32, bits: u32) {
        self.write_flag(value != 0);
        if value != 0 {
            self.write_number(value.unsigned_abs(), bits);
            self.write_flag(value < 0);
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        let padding = self.waiting.wrapping_neg() % 8;
        self.low <<= padding;
        self.waiting += padding;
        self.move_bytes(8);
        self.bytes.push(self.low as u8);
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::super::bool_reader::BoolReader;
    use super::*;

    #[test]
    fn bits_come_back() {
        let mut state = 1u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 16
        };
        for length in [0, 1, 7, 100, 50_000] {
            let bits: Vec<(bool, u8)> = (0..length)
                .map(|_| {
                    let probability = [1, 255, 128, (next() % 255 + 1) as u8][next() as usize % 4];
                    // Mostly the likely value, so that long runs of carries come up as well.
                    let is_likely = next() % 16 != 0;
                    ((probability < 128) == is_likely, probability)
                })
                .collect();
            let mut writer = BoolWriter::new();
            for &(bit, probability) in &bits {
                writer.write(bit, probability);
            }
            let bytes = writer.finish();
            let mut reader = BoolReader::new(&bytes);
            for (bit, probability) in bits {
                assert_eq!(reader.read(probability), bit);
            }
            assert!(!reader.is_overrun());
        }
    }
}
