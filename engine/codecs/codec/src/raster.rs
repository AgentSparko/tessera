//! Image decoding, resampling and parallel chunk helpers.

use crate::Error;
use std::borrow::Cow;
use std::sync::Mutex;

const PRECISION: u32 = 22;

/// Packed RGB image, three bytes per pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

/// Worker count from host parallelism and minimum work per thread.
pub fn workers(work: usize, min_chunk: usize) -> usize {
    let cpus = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    (work / min_chunk.max(1)).clamp(1, cpus)
}

/// Processes mutable chunks with dynamic work stealing across threads.
pub fn parallel_chunks<T: Send>(
    slice: &mut [T],
    chunk_len: usize,
    threads: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let it = Mutex::new(slice.chunks_mut(chunk_len).enumerate());
    let f = &f;
    std::thread::scope(|s| {
        for _ in 0..threads {
            let it = &it;
            s.spawn(move || {
                loop {
                    let next = it.lock().ok().and_then(|mut g| g.next());
                    let Some((idx, chunk)) = next else {
                        break;
                    };
                    f(idx, chunk);
                }
            });
        }
    });
}

/// Decodes PNG, JPEG, WebP, or GIF bytes into packed RGB.
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, Error> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("failed to decode image: {e}"))?
        .into_rgb8();
    let (width, height) = (img.width() as usize, img.height() as usize);
    if width == 0 || height == 0 {
        return Err("image has zero dimension".into());
    }
    Ok(RgbImage {
        width,
        height,
        pixels: img.into_raw(),
    })
}

/// An 8-bit RGBA PNG of `rgba`, `width` by `height` pixels.
pub fn encode_png(width: usize, height: usize, rgba: &[u8]) -> Result<Vec<u8>, Error> {
    use image::ImageEncoder;
    let (w, h) = (u32::try_from(width)?, u32::try_from(height)?);
    if Some(rgba.len()) != width.checked_mul(height).and_then(|n| n.checked_mul(4)) {
        let n = rgba.len();
        return Err(format!("{n} RGBA bytes for a {width}x{height} png").into());
    }
    let mut out = Vec::new();
    let png = image::codecs::png::PngEncoder::new(&mut out);
    png.write_image(rgba, w, h, image::ExtendedColorType::Rgba8)
        .map_err(|e| format!("failed to encode png: {e}"))?;
    Ok(out)
}

/// Deterministic synthetic RGB image for benchmarks and tests.
pub fn synthetic_rgb(width: usize, height: usize, seed: usize) -> RgbImage {
    let mut pixels = vec![0u8; width * height * 3];
    let wm = width.saturating_sub(1).max(1);
    let hm = height.saturating_sub(1).max(1);
    for y in 0..height {
        for x in 0..width {
            let off = (y * width + x) * 3;
            pixels[off] = ((x * 255 / wm + seed * 17) & 255) as u8;
            pixels[off + 1] = ((y * 255 / hm + seed * 31) & 255) as u8;
            pixels[off + 2] = (((x ^ y) + seed * 53) & 255) as u8;
        }
    }
    RgbImage {
        width,
        height,
        pixels,
    }
}

fn bicubic_tap(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

struct Coeffs {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    kk: Vec<i32>,
}

#[derive(Clone, Copy)]
enum Filter {
    Bilinear,
    Bicubic,
    Lanczos,
}

fn bilinear_tap(x: f64) -> f64 {
    (1.0 - x.abs()).max(0.0)
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = x * std::f64::consts::PI;
        px.sin() / px
    }
}

fn lanczos_tap(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 3.0 {
        sinc(ax) * sinc(ax / 3.0)
    } else {
        0.0
    }
}

fn build_coeffs(in_size: usize, out_size: usize, filter: Filter) -> Coeffs {
    let scale = (in_size as f32) as f64 / out_size as f64;
    let filter_scale = scale.max(1.0);
    let base_support = match filter {
        Filter::Bilinear => 1.0,
        Filter::Bicubic => 2.0,
        Filter::Lanczos => 3.0,
    };
    let support = base_support * filter_scale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    let mut tmp = vec![0.0f64; ksize];
    let inv = 1.0 / filter_scale;
    let shift = (1u32 << PRECISION) as f64;
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i32).max(0);
        let xmax = ((center + support + 0.5) as i32).min(in_size as i32) - xmin;
        let mut sum = 0.0;
        for x in 0..xmax {
            let d = ((x + xmin) as f64 - center + 0.5) * inv;
            let w = match filter {
                Filter::Bilinear => bilinear_tap(d),
                Filter::Bicubic => bicubic_tap(d),
                Filter::Lanczos => lanczos_tap(d),
            };
            tmp[x as usize] = w;
            sum += w;
        }
        let row = &mut kk[xx * ksize..(xx + 1) * ksize];
        for x in 0..xmax.max(0) as usize {
            if sum != 0.0 {
                tmp[x] /= sum;
            }
            let v = tmp[x] * shift;
            row[x] = if tmp[x] < 0.0 {
                (-0.5 + v) as i32
            } else {
                (0.5 + v) as i32
            };
        }
        bounds.push((xmin as usize, xmax.max(0) as usize));
    }
    Coeffs { ksize, bounds, kk }
}

#[inline]
fn clip8(v: i32) -> u8 {
    (v >> PRECISION).clamp(0, 255) as u8
}

/// Applies horizontal bicubic resampling to a contiguous stripe of rows.
fn horiz_band(src: &[u8], out: &mut [u8], w: usize, ow: usize, ch: &Coeffs) {
    let half = 1i32 << (PRECISION - 1);
    let in_row = w * 3;
    let out_row = ow * 3;
    for (irow, orow) in src.chunks_exact(in_row).zip(out.chunks_exact_mut(out_row)) {
        for xx in 0..ow {
            let (xmin, xmax) = ch.bounds[xx];
            let k = &ch.kk[xx * ch.ksize..xx * ch.ksize + xmax];
            let (mut s0, mut s1, mut s2) = (half, half, half);
            let slice = &irow[xmin * 3..(xmin + xmax) * 3];
            for (px, &kx) in slice.as_chunks::<3>().0.iter().zip(k) {
                s0 = s0.wrapping_add(i32::from(px[0]) * kx);
                s1 = s1.wrapping_add(i32::from(px[1]) * kx);
                s2 = s2.wrapping_add(i32::from(px[2]) * kx);
            }
            let dst = xx * 3;
            orow[dst] = clip8(s0);
            orow[dst + 1] = clip8(s1);
            orow[dst + 2] = clip8(s2);
        }
    }
}

/// Applies vertical bicubic resampling to a contiguous stripe of rows.
fn vert_band(tmp: &[u8], out: &mut [u8], tw: usize, y_start: usize, cv: &Coeffs, acc: &mut [i32]) {
    let half = 1i32 << (PRECISION - 1);
    let row_bytes = tw * 3;
    for (dy, orow) in out.chunks_exact_mut(row_bytes).enumerate() {
        let yy = y_start + dy;
        let (ymin, ymax) = cv.bounds[yy];
        let k = &cv.kk[yy * cv.ksize..yy * cv.ksize + ymax];
        acc.fill(half);
        for (y, &ky) in k.iter().enumerate() {
            let irow = &tmp[(ymin + y) * row_bytes..(ymin + y + 1) * row_bytes];
            for (a, &px) in acc.iter_mut().zip(irow) {
                *a = a.wrapping_add(i32::from(px) * ky);
            }
        }
        for (o, &a) in orow.iter_mut().zip(acc.iter()) {
            *o = clip8(a);
        }
    }
}

/// Pillow-exact 8-bit fixed-point bilinear resize on packed RGB.
pub fn resize_bilinear(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    resize_rgb(src, w, h, ow, oh, Filter::Bilinear)
}

/// Pillow-exact 8-bit fixed-point bicubic resize on packed RGB.
pub fn resize_bicubic(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    resize_rgb(src, w, h, ow, oh, Filter::Bicubic)
}

/// Pillow-exact 8-bit fixed-point Lanczos resize on packed RGB.
pub fn resize_lanczos(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    resize_rgb(src, w, h, ow, oh, Filter::Lanczos)
}

fn resize_rgb(src: &[u8], w: usize, h: usize, ow: usize, oh: usize, f: Filter) -> Vec<u8> {
    assert_eq!(src.len(), w * h * 3);
    if (w, h) == (ow, oh) {
        return src.to_vec();
    }
    let ch = build_coeffs(w, ow, f);
    let mut cv = build_coeffs(h, oh, f);
    let y_first = cv.bounds[0].0;
    let y_last = cv.bounds[oh - 1].0 + cv.bounds[oh - 1].1;
    let (tmp, tw) = if ow != w {
        for b in &mut cv.bounds {
            b.0 -= y_first;
        }
        let rows = y_last - y_first;
        let src_band = &src[y_first * w * 3..y_last * w * 3];
        let mut out = vec![0u8; ow * rows * 3];
        let n = workers(rows * ow, 32_768);
        if n <= 1 {
            horiz_band(src_band, &mut out, w, ow, &ch);
        } else {
            let tile_rows = 16usize;
            parallel_chunks(&mut out, tile_rows * ow * 3, n, |idx, out_s| {
                let r0 = idx * tile_rows;
                let r_cnt = out_s.len() / (ow * 3);
                let in_s = &src_band[r0 * w * 3..(r0 + r_cnt) * w * 3];
                horiz_band(in_s, out_s, w, ow, &ch);
            });
        }
        (Cow::Owned(out), ow)
    } else {
        (Cow::Borrowed(src), w)
    };
    if oh == h {
        return tmp.into_owned();
    }
    let mut out = vec![0u8; tw * oh * 3];
    let n = workers(oh * tw, 32_768);
    if n <= 1 {
        let mut acc = vec![0i32; tw * 3];
        vert_band(&tmp, &mut out, tw, 0, &cv, &mut acc);
    } else {
        let tile_rows = 16usize;
        let it = Mutex::new(out.chunks_mut(tile_rows * tw * 3).enumerate());
        let tmp_ref: &[u8] = &tmp;
        let cv = &cv;
        std::thread::scope(|s| {
            for _ in 0..n {
                let it = &it;
                s.spawn(move || {
                    let mut acc = vec![0i32; tw * 3];
                    loop {
                        let next = it.lock().ok().and_then(|mut g| g.next());
                        let Some((idx, out_s)) = next else {
                            break;
                        };
                        vert_band(tmp_ref, out_s, tw, idx * tile_rows, cv, &mut acc);
                    }
                });
            }
        });
    }
    out
}
