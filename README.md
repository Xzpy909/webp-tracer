# webp-tracer

A lossless WebP encoder in pure Rust, with no dependencies and no `unsafe` code.

```rust
use webp_tracer::{encode, ColorType, Effort};

let webp = encode(&pixels, width, height, ColorType::Rgba8, Effort::Default)?;
```

It takes 8-bit RGB or RGBA pixels and returns a complete `.webp` file. Every pixel is kept
exactly, including the color of fully transparent ones.

`Effort` trades time for size: `Fast`, `Default` or `Best`.

To try it on a file, convert the image to PPM or PAM first:

```
ffmpeg -i input.png input.pam
cargo run --release --example ppm2webp -- input.pam output.webp best
```

## Compared with libwebp

Total for 13 images: photos, gray photos, a logo with transparency, a scanned text, a
1600x1200 screenshot and a 1600x2300 gray page. Measured on one 4-core cloud machine against
`cwebp` 1.3.2 with `-lossless -exact`. Both encoders used one thread.

| Encoder | Size | Time |
|---|---:|---:|
| webp-tracer `Fast` | 4,378,272 | 2.8 s |
| webp-tracer `Default` | 4,227,538 | 5.7 s |
| webp-tracer `Best` | 4,122,892 | 52.8 s |
| cwebp `-q 25 -m 1` | 4,485,464 | 1.2 s |
| cwebp `-q 75 -m 4` | 4,214,286 | 2.5 s |
| cwebp `-q 100 -m 6` | 4,120,244 | 60.9 s |

Results differ between images. `Best` can be slow on large pages with repeating patterns: the
gray page took 28 s, against 8 s for `cwebp -m 6`.

## Tests

`cargo test` checks every pixel with a small decoder written for the tests. To check with
libwebp as well, install its `dwebp` tool and run `cargo test -- --ignored`.

## Not included yet

Decoding, lossy encoding, animation, and metadata such as color profiles.

## License

MIT or Apache 2.0, at your option. Written from the public WebP lossless specification.
