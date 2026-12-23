//! Decodes a lossless WebP file to a PPM, or to a PAM if it has transparency, and prints the time.
//!
//! `cargo run --release --example webp2ppm -- input.webp output.ppm`

use std::error::Error;
use std::time::Instant;
use webp_tracer::{decode, ColorType};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = args.as_slice() else {
        return Err("usage: webp2ppm <input.webp> <output.ppm|output.pam>".into());
    };
    let file = std::fs::read(input)?;
    let start = Instant::now();
    let image = decode(&file)?;
    let time = start.elapsed();

    let (width, height) = (image.width, image.height);
    let mut bytes = match image.color_type {
        ColorType::Rgb8 => format!("P6\n{width} {height}\n255\n"),
        ColorType::Rgba8 => format!(
            "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
        ),
    }
    .into_bytes();
    bytes.extend_from_slice(&image.pixels);
    std::fs::write(output, bytes)?;
    println!("{width}x{height} in {:.4} s", time.as_secs_f64());
    Ok(())
}
