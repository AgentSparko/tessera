//! Unit tests for listed GEMM-tiled CPU attention.

use crate::attend::{Query, Rows, attend_f32};
use crate::attend_tiled::{AttendTiledArgs, attend_tiled_raw};

#[test]
fn listed_matches_scalar() {
    let (seqs, queries, keys, heads, kv_heads, width) = (2, 10, 12, 4, 2, 40);
    let q: Vec<f32> = (0..seqs * queries * heads * width)
        .map(|i| ((i * 17) % 97) as f32 * 0.02 - 1.0)
        .collect();
    let k: Vec<f32> = (0..seqs * keys * kv_heads * width)
        .map(|i| ((i * 23) % 89) as f32 * 0.02 - 0.9)
        .collect();
    let v: Vec<f32> = (0..seqs * keys * kv_heads * width)
        .map(|i| ((i * 31) % 83) as f32 * 0.02 - 0.8)
        .collect();
    let to_bytes = |xs: &[f32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let (qb, kb, vb) = (to_bytes(&q), to_bytes(&k), to_bytes(&v));
    let mut ids = Vec::with_capacity(seqs * queries * keys);
    for _ in 0..queries {
        for j in 0..keys {
            ids.push(if j < 7 { j as u32 } else { keys as u32 });
        }
    }
    for _ in 0..queries {
        for j in 0..keys {
            ids.push(if j % 2 == 0 { j as u32 } else { keys as u32 });
        }
    }
    let ib: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut got = vec![0u8; qb.len()];
    let cfg = AttendTiledArgs {
        q_skip: 0,
        k_skip: 0,
        v_skip: 0,
        ids_skip: 0,
        seqs,
        queries,
        keys,
        heads,
        kv_heads,
        width,
        before: keys,
        after: keys,
        scale: (width as f32).recip().sqrt(),
        q_tile: 8,
        k_tile: 32,
        picks: keys,
        t0: 0,
        take: seqs * kv_heads * (queries * (heads / kv_heads)).div_ceil(8),
    };
    // SAFETY: output slice matches query byte length.
    unsafe { attend_tiled_raw(got.as_mut_ptr(), got.len(), &qb, &kb, &vb, &ib, &cfg) };
    let mut want = vec![0u8; qb.len()];
    for s in 0..seqs {
        for t in 0..queries {
            for h in 0..heads {
                let kh = h / (heads / kv_heads);
                let qo = ((s * queries + t) * heads + h) * width;
                let rows = Rows {
                    out: &mut want,
                    q: &qb,
                    k: &kb,
                    v: &vb,
                    ids: &ib,
                };
                let query = Query {
                    out_at: qo,
                    q_at: qo,
                    k_at: (s * keys * kv_heads + kh) * width,
                    v_at: (s * keys * kv_heads + kh) * width,
                    stride: kv_heads * width,
                    from: 0,
                    to: keys,
                    width,
                    scale: cfg.scale,
                    list_at: (s * queries + t) * keys,
                    picks: keys,
                };
                attend_f32(rows, &query);
            }
        }
    }
    for (&a, &b) in got.as_chunks::<4>().0.iter().zip(want.as_chunks::<4>().0) {
        let (fa, fb) = (f32::from_le_bytes(a), f32::from_le_bytes(b));
        assert!((fa - fb).abs() < 1e-4, "mismatch {fa} vs {fb}");
    }
}
