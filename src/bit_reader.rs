use crate::DecodeError;

/// Reads bits starting from the least significant bit of each byte.
///
/// Past the end of the data it gives zeros, which [`BitReader::check`] reports later.
#[derive(Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// The next byte to load. It keeps counting past the end of the data.
    position: usize,
    /// The next bits, the first one lowest.
    loaded: u64,
    /// How many of them count. There may be more, but loading will put the same ones there again.
    loaded_bits: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            position: 0,
            loaded: 0,
            loaded_bits: 0,
        }
    }

    /// Makes at least 56 bits ready for `peek` and `skip`.
    #[inline(always)]
    pub fn refill(&mut self) {
        let word = match self.data.get(self.position..) {
            Some(&[a, b, c, d, e, f, g, h, ..]) => u64::from_le_bytes([a, b, c, d, e, f, g, h]),
            rest => last_word(rest.unwrap_or_default()),
        };
        self.loaded |= word << self.loaded_bits;
        // Only whole bytes.
        let bytes = (63 - self.loaded_bits) / 8;
        self.position += bytes as usize;
        self.loaded_bits += 8 * bytes;
    }

    /// The loaded bits, the next one lowest.
    #[inline]
    pub fn peek(&self) -> u32 {
        self.loaded as u32
    }

    /// Moves past bits that `refill` has loaded.
    #[inline]
    pub fn skip(&mut self, count: u32) {
        debug_assert!(count <= self.loaded_bits);
        self.loaded >>= count;
        self.loaded_bits -= count;
    }

    /// Reads a number of up to 24 bits.
    #[inline]
    pub fn read(&mut self, count: u32) -> u32 {
        debug_assert!(count <= 24);
        self.refill();
        let value = self.peek() & ((1 << count) - 1);
        self.skip(count);
        value
    }

    #[inline]
    pub fn read_flag(&mut self) -> bool {
        self.read(1) == 1
    }

    /// Fails if more bits were used than the data has.
    #[inline]
    pub fn check(&self) -> Result<(), DecodeError> {
        if self.position * 8 - self.loaded_bits as usize > self.data.len() * 8 {
            return Err(DecodeError::Truncated);
        }
        Ok(())
    }
}

/// The last bytes of the data, with zeros after them.
#[cold]
fn last_word(rest: &[u8]) -> u64 {
    let mut bytes = [0; 8];
    bytes[..rest.len()].copy_from_slice(rest);
    u64::from_le_bytes(bytes)
}
