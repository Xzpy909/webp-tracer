<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/webp-tracer-logo-dark.svg">
    <img src="assets/webp-tracer-logo-light.svg" alt="webp-tracer" width="480">
  </picture>
</p>

# webp-tracer

A WebP encoder and decoder in pure Rust, lossy and lossless, with no dependencies and no `unsafe`
code.

```rust
use webp_tracer::{decode, encode, encode_lossy, ColorType, Effort};

let webp = encode(&pixels, width, height, ColorType::Rgba8, Effort::Default)?;
let smaller = encode_lossy(&pixels, width, height, ColorType::Rgba8, 75.0, Effort::Default)?;
let image = decode(&webp)?;
```

Both encoders take 8-bit RGB or RGBA pixels and return a complete `.webp` file. `encode` keeps every
pixel exactly, including the color of fully transparent ones. `encode_lossy` takes a quality from
0 to 100, on about the same scale as libwebp, and keeps only the alpha channel exactly.

`Effort` trades time for size: `Fast`, `Default` or `Best`.

The decoder reads lossy and lossless files, and gives the same pixels as libwebp
without dithering. It returns RGBA pixels, or RGB if the file is marked as having no
transparency. A damaged file gives an error. A small file can hold a very large image, so check
the size with `read_info` before decoding files from people you don't trust.

Animations are made and read frame by frame. Every frame that you add or get is the whole picture,
as RGBA pixels. The encoder stores only the area that changes.

```rust
use webp_tracer::{Animation, AnimationEncoder, Compression, Effort};

let mut encoder = AnimationEncoder::new(width, height, 0)?; // 0 plays forever
encoder.add_frame(&first, 100, Compression::Lossless, Effort::Default)?; // for 100 ms
encoder.add_frame(&second, 100, Compression::Lossy(75.0), Effort::Default)?;
let webp = encoder.finish()?;

for frame in Animation::open(&webp)?.frames() {
    let frame = frame?;
    show(&frame.pixels, frame.duration);
}
```

`read_metadata` gets the color profile, EXIF and XMP of a file. `write_metadata` replaces or removes
them without compressing the image again. The decoder does not apply color profiles.

To try it on a file, convert the image to PPM or PAM first:

```
ffmpeg -i input.png input.pam
cargo run --release --example ppm2webp -- input.pam output.webp best
cargo run --release --example ppm2webp -- input.pam lossy.webp default 75
cargo run --release --example webp2ppm -- output.webp output.ppm
```

## Lossless files compared with libwebp

Total for 13 images: photos, gray photos, a logo, a scanned text, a 1600x1200
screenshot and a 1600x2300 gray page. Measured on one 4-core cloud machine against
`cwebp` 1.3.2 with `-lossless -exact`. Both encoders used one thread. Memory is the most that
each program took for the gray page.

| Encoder | Size | Time | Memory |
|---|---:|---:|---:|
| webp-tracer `Fast` | 4,361,314 | 2.6 s | 73 MB |
| webp-tracer `Default` | 4,198,288 | 5.5 s | 73 MB |
| webp-tracer `Best` | 4,090,928 | 29.9 s | 88 MB |
| cwebp `-q 25 -m 1` | 4,485,464 | 1.3 s | 86 MB |
| cwebp `-q 75 -m 4` | 4,214,286 | 2.7 s | 85 MB |
| cwebp `-q 100 -m 6` | 4,120,244 | 61.4 s | 96 MB |

Results differ between images. The scanned text is 4% larger with `Best` than with `cwebp -m 6`,
and the largest photo is 3% smaller.

With `Fast` and `Default`, `encode` needs less than 20 bytes of memory per pixel for images of half
a megapixel or more, and about 13 for most large ones. The pixels that you pass in come on top.

Decoding the same 13 images, summed over the files from `cwebp -m 4`, `cwebp -m 6` and
webp-tracer `Default`, took 0.36 s. `dwebp` 1.3.2 took 0.29 s for its decoding step.

## Lossy files compared with libwebp

### Decoding

Decoding 11 images (photos, a scan, a logo, a screenshot and a gray page) at qualities 75 and 90
took 0.31 s in total. `dwebp` 1.3.2 took 0.24 s for its decoding step.

### Encoding

The encoder is tuned for how images look, not for the smallest squared error. It spends more bits
where errors show, such as in smooth areas, and fewer in busy ones. It also keeps the brightness of
sharp edges between colors, although the format stores color at half the size.

Averages over 20 images that were not used for the tuning (photos, drawings, comic pages and
screenshots), at qualities 45, 68, 84 and 93. The sizes compare files of equal quality with those of
`cwebp -m 4` (BD-rate), and negative is smaller. CVVDP, here for a 24-inch Full HD display, and
SSIMULACRA2 estimate how much of the difference people see. PSNR only measures the squared error.

| Encoder | Size at equal CVVDP | at equal SSIMULACRA2 | at equal PSNR | Time |
|---|---:|---:|---:|---:|
| webp-tracer `Fast` | -19% | -13% | +15% | 1.4x |
| webp-tracer `Default` | -23% | -15% | +9% | 3.6x |
| webp-tracer `Best` | -23% | -16% | +8% | 9x |
| cwebp `-m 4` | 0 | 0 | 0 | 1x |
| cwebp `-m 4 -sharp_yuv` | -3% | -5% | -4% | 1.6x |
| cwebp `-m 6 -sharp_yuv` | -7% | -8% | -6% | 2.7x |

Black and white comic pages gain the least. With `Default` they are 6% smaller at equal CVVDP, while
the other kinds of images are all about 25% smaller.

At very low quality, a faint tint can be weaker than one step of the average color of a block.
The encoder passes the rounding errors on to the blocks around, so large areas keep their tint
instead of turning gray. At the file sizes of `cwebp -m 4` at qualities 2 to 35, the color error of
a 32x32 thumbnail is on average 4% higher than with libwebp for these images (`Default`).

`encode_lossy` needs about 10 bytes of memory per pixel for large images, or 15 with transparency.
The pixels that you pass in come on top.

## Tests

`cargo test` checks every pixel with a small decoder written for the tests. To check with
libwebp as well, install its command line tools and run `cargo test -- --ignored`.

Animations are compared frame by frame with libwebp's `anim_dump`, in both directions.

## License

MIT or Apache 2.0, at your option. The code is original. The constant tables of the lossy format
are the ones that its specification (RFC 6386) defines, with the values taken from libwebp.
The curve from quality to quantizer also follows libwebp,
whose notice is in `LICENSE-LIBWEBP`.
