//! Encodes a binary PPM (P6) or RGBA PAM (P7) file, and prints the size and time.
//!
//! `cargo run --release --example ppm2webp -- input.ppm output.webp [fast|default|best] [quality]`
//!
//! With a quality from 0 to 100 the file is lossy, otherwise lossless.

use std::error::Error;
use std::time::Instant;
use webp_tracer::{encode, encode_lossy, ColorType, Effort};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (input, output, effort, quality) = match args.as_slice() {
        [input, output] => (input, output, "default", None),
        [input, output, effort] => (input, output, effort.as_str(), None),
        [input, output, effort, quality] => {
            (input, output, effort.as_str(), Some(quality.parse()?))
        }
        _ => {
            return Err(
                "usage: ppm2webp <input.ppm|input.pam> <output.webp> [effort] [quality]".into(),
            )
        }
    };
    let effort = match effort {
        "fast" => Effort::Fast,
        "default" => Effort::Default,
        "best" => Effort::Best,
        other => return Err(format!("unknown effort: {other}").into()),
    };

    let file = std::fs::read(input)?;
    let (width, height, color_type, pixels) = parse(&file).ok_or("not a supported PPM or PAM")?;
    let start = Instant::now();
    let webp = match quality {
        Some(quality) => encode_lossy(pixels, width, height, color_type, quality, effort)?,
        None => encode(pixels, width, height, color_type, effort)?,
    };
    let time = start.elapsed();
    std::fs::write(output, &webp)?;
    println!("{} bytes in {:.3} s", webp.len(), time.as_secs_f64());
    Ok(())
}

fn parse(file: &[u8]) -> Option<(u32, u32, ColorType, &[u8])> {
    if file.starts_with(b"P7") {
        let end = file.windows(7).position(|w| w == b"ENDHDR\n")? + 7;
        let header = std::str::from_utf8(&file[..end]).ok()?;
        let field = |name: &str| -> Option<u32> {
            let line = header.lines().find_map(|l| l.strip_prefix(name))?;
            line.trim().parse().ok()
        };
        let color_type = match (field("DEPTH ")?, field("MAXVAL ")?) {
            (3, 255) => ColorType::Rgb8,
            (4, 255) => ColorType::Rgba8,
            _ => return None,
        };
        return Some((
            field("WIDTH ")?,
            field("HEIGHT ")?,
            color_type,
            &file[end..],
        ));
    }

    // "P6", width, height and 255, each followed by one space or line break.
    let mut rest = file.strip_prefix(b"P6")?.trim_ascii_start();
    let mut numbers = [0u32; 3];
    for number in &mut numbers {
        let end = rest.iter().position(u8::is_ascii_whitespace)?;
        *number = std::str::from_utf8(&rest[..end]).ok()?.parse().ok()?;
        rest = &rest[end + 1..];
    }
    let [width, height, max] = numbers;
    (max == 255).then_some((width, height, ColorType::Rgb8, rest))
}
