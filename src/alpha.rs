//! The transparency of lossy images, which is stored on its own.

use crate::decoder::decode_alpha_stream;
use crate::encoder::encode_alpha_stream;
use crate::{DecodeError, Effort};

/// Decodes the data of an `ALPH` chunk to one byte per pixel.
pub fn decode_alpha(data: &[u8], width: usize, height: usize) -> Result<Vec<u8>, DecodeError> {
    let (&header, data) = data.split_first().ok_or(DecodeError::Truncated)?;
    let mut values = match header & 3 {
        0 => data
            .get(..width * height)
            .ok_or(DecodeError::Truncated)?
            .to_vec(),
        1 => decode_alpha_stream(data, width, height)?,
        _ => return Err(DecodeError::Unsupported("an unknown compression of alpha")),
    };
    undo_filter(&mut values, width, header >> 2 & 3);
    Ok(values)
}

/// Encodes the alpha of RGBA pixels without loss, as the data of an `ALPH` chunk.
pub fn encode_alpha(rgba: &[u8], width: usize, height: usize, effort: Effort) -> Vec<u8> {
    // Lossless compression, which predicts well enough not to need a filter before it.
    let mut data = vec![1];
    let alpha = rgba.chunks_exact(4).map(|p| p[3]);
    data.extend(encode_alpha_stream(alpha, width, height, effort));
    data
}

/// Adds back what was predicted from the pixels to the left and above.
fn undo_filter(values: &mut [u8], width: usize, filter: u8) {
    if filter == 0 {
        return;
    }
    let mut left = 0;
    for v in &mut values[..width] {
        left = v.wrapping_add(left);
        *v = left;
    }
    for start in (width..values.len()).step_by(width) {
        let (above, row) = values[start - width..start + width].split_at_mut(width);
        if filter == 2 {
            for (v, &top) in row.iter_mut().zip(&*above) {
                *v = v.wrapping_add(top);
            }
            continue;
        }
        let mut left = row[0].wrapping_add(above[0]);
        row[0] = left;
        for (v, top) in row[1..].iter_mut().zip(above.windows(2)) {
            let predicted = if filter == 1 {
                left
            } else {
                let gradient = i32::from(left) + i32::from(top[1]) - i32::from(top[0]);
                gradient.clamp(0, 255) as u8
            };
            left = v.wrapping_add(predicted);
            *v = left;
        }
    }
}
