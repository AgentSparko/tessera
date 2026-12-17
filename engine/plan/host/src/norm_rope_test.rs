//! Unit parity tests for SIMD RoPE host kernels.

use crate::norm_rope::{RopeArgs, rope_positions};

#[test]
fn rope_matches_scalar() {
    for adjacent in [false, true] {
        for (width, turned, theta) in [(64usize, 32usize, 1e4f32), (256, 128, 1e6)] {
            let positions = [0u32, 1, 7, 127, 1023, 100_000];
            let heads = 3usize;
            let total = positions.len() * heads * width;
            let mut got: Vec<f32> = (0..total)
                .map(|i| ((i * 37 + 13) % 251) as f32 * 0.01 - 1.25)
                .collect();
            let mut want = got.clone();
            for (p, &pos) in positions.iter().enumerate() {
                for h in 0..heads {
                    let base = (p * heads + h) * width;
                    for j in 0..turned {
                        let inv = (theta as f64).powf(-((2 * j) as f64) / width as f64);
                        let (sn, cs) = (pos as f64 * inv).sin_cos();
                        let (cs, sn) = (cs as f32, sn as f32);
                        let (i0, i1) = if adjacent {
                            (base + 2 * j, base + 2 * j + 1)
                        } else {
                            (base + j, base + j + width / 2)
                        };
                        let (a, b) = (want[i0], want[i1]);
                        want[i0] = a * cs - b * sn;
                        want[i1] = a * sn + b * cs;
                    }
                }
            }
            let pos_bytes: Vec<u8> = positions.iter().flat_map(|p| p.to_le_bytes()).collect();
            let mut out_bytes: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
            let cfg = RopeArgs {
                pos_skip: 0,
                heads,
                width,
                turned,
                p0: 0,
                take: positions.len(),
                theta,
                adjacent,
            };
            rope_positions(&mut out_bytes, &pos_bytes, &cfg);
            for (i, ch) in out_bytes.as_chunks::<4>().0.iter().enumerate() {
                got[i] = f32::from_le_bytes(*ch);
            }
            let max_err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "adj={adjacent} w={width} max_err={max_err:e}"
            );
        }
    }
}
