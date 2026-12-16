//! Parity harness for the rows=1 split-K decode kernel.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

const BLOCK: usize = 128;
const STRIPES: usize = 8;
const K: usize = 1024;
const K2: u32 = 8;
const BOOK: u32 = 3;
const SCALE: f64 = 1774.0 / 262144.0;

// f32 to f16 bits, nearest even, inf on overflow.
fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mag = b & 0x7FFF_FFFF;
    if mag > 0x7F80_0000 {
        return 0x7E00;
    }
    if mag >= 0x4780_0000 {
        return sign | 0x7C00;
    }
    let e = (mag >> 23) as i32;
    if e < 102 {
        return sign;
    }
    if e >= 113 {
        let mut mant = (mag & 0x7F_FFFF) >> 13;
        let rem = mag & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && mant & 1 != 0) {
            mant += 1;
            if mant == 0x400 {
                return sign | (((e as u16) - 111) << 10);
            }
        }
        return sign | (((e as u16) - 112) << 10) | mant as u16;
    }
    let m = (mag & 0x7F_FFFF) | 0x80_0000;
    let sh = 126 - e;
    let mut n = m >> sh;
    let rem = m & ((1 << sh) - 1);
    let hmid = 1 << (sh - 1);
    if rem > hmid || (rem == hmid && n & 1 != 0) {
        n += 1;
    }
    sign | n as u16
}

// f16 bits to f32, subnormals included.
fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let ae = i32::from((h >> 10) & 0x1F);
    let am = f32::from(h & 0x3FF);
    let mag = match ae {
        0 => am * 2.0f32.powi(-24),
        0x1F => {
            return if am != 0.0 {
                f32::NAN
            } else {
                sign * f32::INFINITY
            };
        }
        _ => (1024.0 + am) * 2.0f32.powi(ae - 25),
    };
    sign * mag
}

// The kernel's branchless e4m3-width narrow of one f16.
fn te4m3_fast(h: u16) -> f32 {
    let hh = u32::from(h);
    let r = ((hh + 0x003F + ((hh >> 7) & 1)) & 0xFF80) as u16;
    let x = f16_to_f32(h);
    let t = f16_to_f32(f32_to_f16(f16_to_f32(f32_to_f16(x.abs() + 2.0)) - 2.0));
    let s = if x.is_sign_negative() { -t } else { t };
    if hh & 0x7C00 < 0x2400 {
        s
    } else {
        f16_to_f32(r)
    }
}

// The same narrow written as rounding, for parity.
fn te4m3_ref(h: u16) -> f32 {
    let ae = (h >> 10) & 0x1F;
    let am = h & 0x3FF;
    if ae == 0x1F {
        return if am == 0 { f16_to_f32(h) } else { f32::NAN };
    }
    if ae >= 9 {
        let mut mant = am >> 7;
        let rem = am & 0x7F;
        if rem > 0x40 || (rem == 0x40 && mant & 1 != 0) {
            mant += 1;
        }
        let ae = ae + (mant >> 3);
        if ae >= 0x1F {
            return f16_to_f32((h & 0x8000) | 0x7C00);
        }
        return f16_to_f32((h & 0x8000) | (ae << 10) | ((mant & 7) << 7));
    }
    // Magnitudes under 2^-6 land on the 2^-9 grid.
    let x = f64::from(f16_to_f32(h).abs());
    let grid = x * 512.0;
    let floor = grid.floor();
    let frac = grid - floor;
    let odd = (floor as i64) & 1 != 0;
    let q = if frac > 0.5 || (frac == 0.5 && odd) {
        floor + 1.0
    } else {
        floor
    };
    let s = (q / 512.0) as f32;
    if h & 0x8000 != 0 { -s } else { s }
}

// Stream slot of tile element `(r, c)`.
fn tslot(r: usize, c: usize) -> u32 {
    let (r, c) = (r as u32, c as u32);
    8 * (4 * (c & 7) + ((r & 7) >> 1)) + 4 * (c >> 3) + 2 * (r >> 3) + (r & 1)
}

// First bit of code `j`'s state, wrapping in the ring.
fn tstart(j: u32) -> u32 {
    let ring = 128 * K2;
    let base = if BOOK >= 2 {
        K2 * ((j >> 1) + 1) + ring - 20
    } else {
        (K2 >> 1) * (j + 1) + ring - 16
    };
    if base >= ring { base - ring } else { base }
}

// Pseudo-random tile word `q` of tile `(ti, to)`.
fn tile_word(ti: usize, to: usize, q: usize) -> u32 {
    let mut h = (ti as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (to as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)
        ^ (q as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 29;
    h as u32
}

// The 16-bit window at bit `sh` of the word pair.
fn window_words(wa: u32, wb: u32, sh: u32) -> u32 {
    ((u64::from(wa) << sh) | (u64::from(wb) >> (32 - sh))) as u32
}

// pmul1x-f16 weight of one state, exact.
fn pmul1x_weight(st: u32, odd: u32) -> f64 {
    let a = st.wrapping_mul(0x1375_5EC1);
    let b = st.wrapping_mul(0xF8D9_B559);
    let sum = if odd != 0 {
        ((a >> 16) & 255) + (a >> 24) + (b & 255) + ((b >> 8) & 255)
    } else {
        (a & 255) + ((a >> 8) & 255) + ((b >> 16) & 255) + (b >> 24)
    };
    (f64::from(sum) - 510.0) * SCALE
}

// Flat dot: one window per output and K pair.
fn flat_out(x: &[f64], col: usize) -> f64 {
    let mut acc = 0.0;
    for (k, xv) in x.iter().enumerate() {
        let s = tstart(tslot((k & 15) >> 1 << 1, col & 15));
        let st = window_words(
            tile_word(k >> 4, col >> 4, (s >> 5) as usize),
            tile_word(k >> 4, col >> 4, (((s >> 5) + 1) % 32) as usize),
            s & 31,
        ) >> 12;
        acc += pmul1x_weight(st, (k & 1) as u32) * xv;
    }
    acc
}

// The split kernel: hoisted windows, `red[8][128]`, then 8 stripes.
fn split_red_out(x: &[f64], col: usize) -> f64 {
    let lane = col & 15;
    let slot = ((col & 127) >> 4) * 16 + lane;
    let mut shh = [0u32; 8];
    let mut qbase = 0u32;
    for (p, sh) in shh.iter_mut().enumerate() {
        let s = tstart(tslot(p * 2, lane));
        *sh = s & 31;
        if p == 0 {
            qbase = s >> 5;
        }
    }
    let blocks = K / BLOCK;
    let mut part = [0.0f64; STRIPES];
    for (stripe, out) in part.iter_mut().enumerate() {
        let mut red = [[0.0f64; BLOCK]; 8];
        for b in (stripe..blocks).step_by(STRIPES) {
            let cb = b * BLOCK;
            for (sg, row) in red.iter_mut().enumerate() {
                let ti = b * 8 + sg;
                let to = col >> 4;
                let wq: Vec<u32> = (0..5)
                    .map(|j| tile_word(ti, to, ((qbase + j) % 32) as usize))
                    .collect();
                let mut acc = 0.0;
                for p in 0..8 {
                    let wa = wq[p & 3];
                    let wb = wq[(p & 3) + 1];
                    let st = window_words(wa, wb, shh[p]) >> 12;
                    let xe = x[cb + 16 * sg + 2 * p];
                    let xo = x[cb + 16 * sg + 2 * p + 1];
                    acc += pmul1x_weight(st, 0) * xe + pmul1x_weight(st, 1) * xo;
                }
                row[slot] = acc;
            }
        }
        *out = red.iter().map(|row| row[slot]).sum();
    }
    part.iter().sum()
}

// The register butterfly: 3 word stages then 4 lane stages.
fn wht_reg(v: &mut [[f64; 8]; 16]) {
    for b in [1usize, 2, 4] {
        let t = *v;
        for (lane, out) in v.iter_mut().enumerate() {
            for i in 0..8 {
                let s = if i & b != 0 { -t[lane][i] } else { t[lane][i] };
                out[i] = t[lane][i ^ b] + s;
            }
        }
    }
    for m in [1usize, 2, 4, 8] {
        let t = *v;
        for (lane, out) in v.iter_mut().enumerate() {
            let s = if lane & m != 0 { -1.0 } else { 1.0 };
            for i in 0..8 {
                out[i] = t[lane ^ m][i] + s * t[lane][i];
            }
        }
    }
    let inv = 1.0 / (BLOCK as f64).sqrt();
    for row in v.iter_mut() {
        for slot in row.iter_mut() {
            *slot *= inv;
        }
    }
}

// The direct WHT matrix over the 128 columns.
fn wht_matrix(v: &[[f64; 8]; 16]) -> Vec<f64> {
    let inv = 1.0 / (BLOCK as f64).sqrt();
    let mut out = vec![0.0; BLOCK];
    for (idx, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (jl, row) in v.iter().enumerate() {
            for (j, src) in row.iter().enumerate() {
                let odd = (idx & (j * 16 + jl)).count_ones() % 2 == 1;
                acc += if odd { -src } else { *src };
            }
        }
        *slot = acc * inv;
    }
    out
}

// Kernel name to its `.ze_info` counters.
fn parse_ze_info(text: &str) -> BTreeMap<String, BTreeMap<String, u64>> {
    let mut out: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    let mut cur = String::new();
    for line in text.lines() {
        let body = match line.find(']') {
            Some(i) => line[i + 1..].trim(),
            None => line.trim(),
        };
        let Some((key, val)) = body.split_once(':') else {
            continue;
        };
        let key = key.trim().trim_start_matches('-').trim();
        let val = val.trim().trim_end_matches("\\n").trim().trim_matches('\'');
        if key.eq_ignore_ascii_case("name") {
            cur = val.to_string();
            out.entry(cur.clone()).or_default();
            continue;
        }
        let Ok(n) = val.parse::<u64>() else {
            continue;
        };
        if !cur.is_empty() {
            out.entry(cur.clone())
                .or_default()
                .insert(key.to_string(), n);
        }
    }
    out
}

fn count(info: &BTreeMap<String, BTreeMap<String, u64>>, kernel: &str, key: &str) -> u64 {
    info.get(kernel)
        .and_then(|k| k.get(key))
        .copied()
        .unwrap_or(0)
}

/// Compares register WHT and hoisted windows against flat dot.
pub fn wht_window_parity() {
    let mut v = [[0.0f64; 8]; 16];
    for (lane, row) in v.iter_mut().enumerate() {
        for (i, slot) in row.iter_mut().enumerate() {
            *slot = ((lane * 8 + i) as f64 * 0.37).sin() * 0.5;
        }
    }
    let direct = wht_matrix(&v);
    wht_reg(&mut v);
    for (idx, want) in direct.iter().enumerate() {
        let got = v[idx & 15][idx >> 4];
        assert!((got - want).abs() < 1e-6, "wht {idx}: {got} vs {want}");
    }
    for lane in 0..16 {
        for p in 0..8 {
            let sh = tstart(tslot(p * 2, lane)) & 31;
            assert_ne!(sh, 0, "window shift {p}/{lane}");
        }
    }
    let x: Vec<f64> = (0..K).map(|k| (k as f64 * 0.11).sin()).collect();
    for col in 0..BLOCK {
        let flat = flat_out(&x, col);
        let split = split_red_out(&x, col);
        let tol = 1e-9 * (1.0 + flat.abs());
        assert!((flat - split).abs() <= tol, "col {col}: {flat} vs {split}");
    }
}

/// Checks the branchless e4m3 narrow against its rounding form.
pub fn narrow_parity() {
    let mut cases = Vec::new();
    for ae in 0u16..=0x1E {
        for am in [0u16, 1, 0x40, 0x7F, 0x1FF, 0x3FF] {
            cases.push((ae << 10) | am);
            cases.push(0x8000 | (ae << 10) | am);
        }
    }
    for h in cases {
        let got = te4m3_fast(h).to_bits();
        let want = te4m3_ref(h).to_bits();
        assert_eq!(got, want, "narrow {h:#06x}");
    }
    assert!(te4m3_fast(0x7E00).is_nan() && te4m3_fast(0xFE00).is_nan());
    assert_eq!(te4m3_fast(0x7C00), f32::INFINITY);
    assert_eq!(te4m3_fast(0xFC00), f32::NEG_INFINITY);
    assert_eq!(te4m3_fast(0x0001).to_bits(), 0);
    assert_eq!(te4m3_fast(0x8001).to_bits(), 0x8000_0000);
    assert_eq!(te4m3_fast(0x3C7F).to_bits(), f16_to_f32(0x3C80).to_bits());
    assert_eq!(te4m3_fast(0x3C01).to_bits(), f16_to_f32(0x3C00).to_bits());
}

/// Compiles split and red kernels and checks `.ze_info` counters.
pub fn ocloc_ze_info_gates() {
    if Command::new("ocloc").arg("--version").output().is_err() {
        return;
    }
    let tag = std::process::id();
    let src = Path::new("/tmp").join(format!("decode_r1_gate_{tag}.cl"));
    let out = Path::new("/tmp").join(format!("decode_r1_gate_{tag}"));
    let bin = Path::new("/tmp").join(format!("decode_r1_gate_{tag}_bmg.bin"));
    std::fs::write(&src, crate::dense_meta(8, 0, 1, 8, 0, false).0).expect("write source");
    let args = [
        "compile",
        "-file",
        src.to_str().unwrap(),
        "-device",
        "bmg",
        "-output",
        out.to_str().unwrap(),
    ];
    let build = Command::new("ocloc").args(args).output().expect("ocloc");
    let mut text = String::new();
    if build.status.success() {
        let dump = Command::new("readelf")
            .args(["-p", ".ze_info", bin.to_str().unwrap()])
            .output()
            .expect("readelf");
        text = String::from_utf8_lossy(&dump.stdout).into_owned();
    }
    let spv = Path::new("/tmp").join(format!("decode_r1_gate_{tag}_bmg.spv"));
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&bin);
    let _ = std::fs::remove_file(&spv);
    assert!(
        build.status.success(),
        "ocloc: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let info = parse_ze_info(&text);
    let split = "intel_trellis_k8_b0_r1_s8";
    let red = "intel_trellis_k8_b0_r1_s8_red";
    assert!(
        info.contains_key(split) && info.contains_key(red),
        "kernels: {info:?}"
    );
    assert!(count(&info, split, "grf_count") <= 128, "split grf");
    assert!(count(&info, split, "slm_size") <= 4096, "split slm");
    assert_eq!(count(&info, split, "barrier_count"), 1, "split barrier");
    assert_eq!(count(&info, split, "spill_mem_size"), 0, "split spill");
    assert_eq!(count(&info, split, "scratch_mem_size"), 0, "split scratch");
    assert!(count(&info, red, "grf_count") <= 128, "red grf");
    assert_eq!(count(&info, red, "slm_size"), 0, "red slm");
    assert_eq!(count(&info, red, "barrier_count"), 0, "red barrier");
    assert_eq!(count(&info, red, "spill_mem_size"), 0, "red spill");
    assert_eq!(count(&info, red, "scratch_mem_size"), 0, "red scratch");
}
