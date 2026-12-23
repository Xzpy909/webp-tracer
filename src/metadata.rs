//! Color profiles, EXIF and XMP.

use crate::container::{
    write_canvas, write_chunk, write_file, Canvas, Chunks, EXIF_FLAG, ICC_FLAG, XMP_FLAG,
};
use crate::{read_info, DecodeError};

/// What a file can say about its image, besides the pixels.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Metadata {
    /// The ICC color profile. Without one, the colors are sRGB.
    pub icc_profile: Option<Vec<u8>>,
    /// Exif data, such as the settings of the camera.
    pub exif: Option<Vec<u8>>,
    /// XMP data, which is XML text.
    pub xmp: Option<Vec<u8>>,
}

/// Reads the metadata of a still image or an animation.
///
/// The decoder does not apply the color profile. Use it when showing the pixels.
pub fn read_metadata(file: &[u8]) -> Result<Metadata, DecodeError> {
    let mut chunks = Chunks::of_file(file)?;
    let mut metadata = Metadata::default();
    let mut is_extended = false;
    while let Some(chunk) = chunks.next_complete()? {
        let field = match &chunk.name {
            b"VP8X" => {
                is_extended = true;
                continue;
            }
            b"ICCP" => &mut metadata.icc_profile,
            b"EXIF" => &mut metadata.exif,
            b"XMP " => &mut metadata.xmp,
            _ => continue,
        };
        // Only the extended format has metadata, and of each kind only the first one counts.
        if is_extended && field.is_none() {
            *field = Some(chunk.data.to_vec());
        }
    }
    Ok(metadata)
}

/// Makes a copy of a file with other metadata. The compressed image stays as it is.
///
/// Everything in `metadata` replaces what the file has, so `None` removes it.
pub fn write_metadata(file: &[u8], metadata: &Metadata) -> Result<Vec<u8>, DecodeError> {
    let info = read_info(file)?;
    let fields = [
        (ICC_FLAG, &metadata.icc_profile),
        (EXIF_FLAG, &metadata.exif),
        (XMP_FLAG, &metadata.xmp),
    ];
    let mut flags = 0;
    for (flag, field) in fields {
        if field.is_some() {
            flags |= flag;
        }
    }

    let mut canvas = None;
    let mut rest = Vec::new();
    let mut needs_extended = flags != 0;
    let mut chunks = Chunks::of_file(file)?;
    while let Some(chunk) = chunks.next_complete()? {
        match &chunk.name {
            b"VP8X" => canvas = canvas.or(Some(Canvas::read(chunk.data)?)),
            b"ICCP" | b"EXIF" | b"XMP " => {}
            name => {
                // A single image without alpha of its own fits in a simple file.
                needs_extended |= !matches!(name, b"VP8 " | b"VP8L");
                write_chunk(&mut rest, name, chunk.data);
            }
        }
    }

    let mut out = Vec::new();
    if needs_extended {
        let alpha = if info.has_alpha {
            crate::container::ALPHA_FLAG
        } else {
            0
        };
        let kept = canvas.map_or(alpha, |c| c.flags & !(ICC_FLAG | EXIF_FLAG | XMP_FLAG));
        write_canvas(&mut out, kept | flags, info.width, info.height);
    }
    if let Some(profile) = &metadata.icc_profile {
        write_chunk(&mut out, b"ICCP", profile);
    }
    out.extend_from_slice(&rest);
    if let Some(exif) = &metadata.exif {
        write_chunk(&mut out, b"EXIF", exif);
    }
    if let Some(xmp) = &metadata.xmp {
        write_chunk(&mut out, b"XMP ", xmp);
    }
    write_file(&out).ok_or(DecodeError::Unsupported("a file of more than 4 GB"))
}
