//! Reading prefix codes and the symbols coded with them.

use crate::bit_reader::BitReader;
use crate::huffman::{CODE_LENGTH_ORDER, MAX_CODE_LENGTH};
use crate::DecodeError;

/// Longer code words need a second lookup.
const ROOT_BITS: u32 = 8;

/// What a few bits of input stand for.
#[derive(Clone, Copy, Default)]
struct Entry {
    /// The symbol, or where the second table starts.
    value: u16,
    /// The length of the code word. Above [`ROOT_BITS`], the length of the longest word in
    /// the second table.
    bits: u8,
}

/// A lookup table for one prefix code.
pub struct PrefixTable {
    entries: Vec<Entry>,
    root_mask: u32,
}

impl PrefixTable {
    /// The table for a code that always gives the same symbol and takes no bits.
    fn single(symbol: u16) -> Self {
        PrefixTable {
            entries: vec![Entry {
                value: symbol,
                bits: 0,
            }],
            root_mask: 0,
        }
    }

    /// The symbol, if the code has only one.
    #[inline]
    pub fn only_symbol(&self) -> Option<u16> {
        match self.entries[..] {
            [entry] => Some(entry.value),
            _ => None,
        }
    }

    fn from_lengths(lengths: &[u8]) -> Result<Self, DecodeError> {
        let mut counts = [0u32; MAX_CODE_LENGTH as usize + 1];
        for &length in lengths {
            counts[usize::from(length)] += 1;
        }
        counts[0] = 0;
        if counts.iter().sum::<u32>() == 1 {
            let symbol = lengths.iter().position(|&l| l > 0).unwrap_or(0);
            return Ok(PrefixTable::single(symbol as u16));
        }
        // The first code word of each length. Every bit pattern has to belong to a symbol.
        let mut next = [0u32; MAX_CODE_LENGTH as usize + 2];
        for length in 1..=usize::from(MAX_CODE_LENGTH) {
            next[length + 1] = (next[length] + counts[length]) << 1;
        }
        if next[usize::from(MAX_CODE_LENGTH) + 1] != 2 << MAX_CODE_LENGTH {
            return Err(DecodeError::Invalid("a prefix code is not complete"));
        }

        let longest = counts.iter().rposition(|&c| c > 0).unwrap_or(0) as u32;
        let root_bits = longest.min(ROOT_BITS);
        let root_size = 1usize << root_bits;
        let root_mask = root_size as u32 - 1;
        let words: Vec<(u32, u32, u16)> = lengths
            .iter()
            .zip(0..)
            .filter(|(&length, _)| length > 0)
            .map(|(&length, symbol)| {
                let word = next[usize::from(length)];
                next[usize::from(length)] += 1;
                let length = u32::from(length);
                (word.reverse_bits() >> (32 - length), length, symbol)
            })
            .collect();

        // Long words share a second table with the words that start with the same bits.
        let mut entries = vec![Entry::default(); root_size];
        for &(word, length, _) in words.iter().filter(|w| w.1 > root_bits) {
            let root = &mut entries[(word & root_mask) as usize];
            root.bits = root.bits.max(length as u8);
        }
        for root in 0..root_size {
            if entries[root].bits > 0 {
                entries[root].value = entries.len() as u16;
                let size = 1usize << (u32::from(entries[root].bits) - root_bits);
                entries.resize(entries.len() + size, Entry::default());
            }
        }
        for (word, length, symbol) in words {
            let entry = Entry {
                value: symbol,
                bits: length as u8,
            };
            let (table, first, step) = if length <= root_bits {
                (&mut entries[..root_size], word, 1 << length)
            } else {
                let root = entries[(word & root_mask) as usize];
                let start = usize::from(root.value);
                let size = 1usize << (u32::from(root.bits) - root_bits);
                (
                    &mut entries[start..start + size],
                    word >> root_bits,
                    1 << (length - root_bits),
                )
            };
            table
                .iter_mut()
                .skip(first as usize)
                .step_by(step)
                .for_each(|e| *e = entry);
        }
        Ok(PrefixTable { entries, root_mask })
    }

    /// Reads a symbol from bits that are already loaded, at most 15 of them.
    #[inline(always)]
    pub fn read_loaded(&self, bits: &mut BitReader) -> u16 {
        let next = bits.peek();
        let mut entry = self.entries[(next & self.root_mask) as usize];
        if u32::from(entry.bits) > ROOT_BITS {
            let mask = (1 << (u32::from(entry.bits) - ROOT_BITS)) - 1;
            entry = self.entries[usize::from(entry.value) + (next >> ROOT_BITS & mask) as usize];
        }
        bits.skip(entry.bits.into());
        entry.value
    }

    #[inline(always)]
    pub fn read_symbol(&self, bits: &mut BitReader) -> u16 {
        bits.refill();
        self.read_loaded(bits)
    }

    /// Reads the description of a prefix code.
    pub fn read(bits: &mut BitReader, alphabet: usize) -> Result<Self, DecodeError> {
        let mut lengths = vec![0u8; alphabet];
        if bits.read_flag() {
            let two_symbols = bits.read_flag();
            let first_bits = if bits.read_flag() { 8 } else { 1 };
            let mut symbols = vec![bits.read(first_bits)];
            if two_symbols {
                symbols.push(bits.read(8));
            }
            for symbol in symbols {
                *lengths
                    .get_mut(symbol as usize)
                    .ok_or(DecodeError::Invalid("a symbol is outside its alphabet"))? = 1;
            }
            return PrefixTable::from_lengths(&lengths);
        }

        let mut token_lengths = [0; CODE_LENGTH_ORDER.len()];
        let count = 4 + bits.read(4) as usize;
        for &symbol in &CODE_LENGTH_ORDER[..count] {
            token_lengths[symbol] = bits.read(3) as u8;
        }
        let token_code = PrefixTable::from_lengths(&token_lengths)?;
        let mut tokens_left = alphabet;
        if bits.read_flag() {
            let size = 2 + 2 * bits.read(3);
            tokens_left = 2 + bits.read(size) as usize;
            if tokens_left > alphabet {
                return Err(DecodeError::Invalid("too many code lengths"));
            }
        }
        let mut at = 0;
        let mut previous = 8;
        while at < alphabet && tokens_left > 0 {
            tokens_left -= 1;
            let (length, repeat) = match token_code.read_symbol(bits) {
                16 => (previous, 3 + bits.read(2)),
                17 => (0, 3 + bits.read(3)),
                18 => (0, 11 + bits.read(7)),
                length => (length as u8, 1),
            };
            if length > 0 {
                previous = length;
            }
            lengths
                .get_mut(at..at + repeat as usize)
                .ok_or(DecodeError::Invalid("too many code lengths"))?
                .fill(length);
            at += repeat as usize;
        }
        bits.check()?;
        PrefixTable::from_lengths(&lengths)
    }
}
