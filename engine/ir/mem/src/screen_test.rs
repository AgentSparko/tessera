use crate::block::INT4_G32;
use crate::form::Form;
use crate::screen::{GROUP, HEAD, Int4Bf16, MIN_SCALE, RECORD, RECORD_BYTES, err_step};
use tessera_graph::F16;

/// Error codes bound INT4 values against the BF16 rows.
#[test]
fn codes_bound_bf16() {
    // -8.0078125 rounds to -8.0 in BF16.
    let mut data = vec![-8.0078125f32; RECORD];
    data.extend((0..RECORD).map(|i| (i as f32 * 0.37).sin() * 0.031));
    let packed = Int4Bf16.pack(&data);
    for (b, block) in data.chunks(GROUP).enumerate() {
        let rec = HEAD + b / 8 * RECORD_BYTES;
        let (codes, scale) = (rec + b % 8 * 16, rec + RECORD / 2 + b % 8 * 2);
        let int4 = [&packed[scale..scale + 2], &packed[codes..codes + 16]].concat();
        let s = f32::from(F16(u16::from_le_bytes([int4[0], int4[1]]))).abs();
        let mut err = 0.0f64;
        for j in 0..block.len() {
            let d = Int4Bf16.unpack(&packed, b * GROUP + j) - INT4_G32.unpack(&int4, j);
            err += f64::from(d) * f64::from(d);
        }
        let code = f64::from(packed[rec + RECORD / 2 + RECORD / GROUP * 2 + b % 8]);
        let bound = code * f64::from(s.max(MIN_SCALE) * err_step());
        assert!(err.sqrt() <= bound, "block {b}: {} > {bound}", err.sqrt());
    }
}

#[test]
fn elements_invert_bytes() {
    for n in [32, 256, 288, 8192] {
        assert_eq!(Int4Bf16.elements(Int4Bf16.bytes(n)), n);
    }
}

#[test]
fn share_tp4_slice() {
    use crate::screen::Screen as S;
    let (ib, v, k, rks) = (Int4Bf16, 1024usize, 256usize, 4usize);
    let per = v / rks;
    let data: Vec<f32> = (0..v * k)
        .map(|i| ((i as f32 * 0.137).sin()) * 0.05 * (1.0 + (i / k / per) as f32))
        .collect();
    let wh = ib.pack(&data);
    let pts = ib.split(&wh).unwrap();
    let wmax = |b: &[u8]| f32::from_le_bytes(b[8..12].try_into().unwrap());
    assert!(ib.count(&wh) == Some(v * k) && S.count(&pts[1]) == Some(v * k));
    for r in 0..rks {
        let f = r * per;
        let sl = ib.share(&wh, [1, v, k], [f, per]).unwrap();
        let rp = ib.pack(&data[f * k..(f + per) * k]);
        let sc = S.share(&pts[1], [1, v, k], [f, per]).unwrap();
        assert!(sl == rp && ib.count(&sl) == Some(per * k) && S.count(&sc) == Some(per * k));
        assert!(wmax(&sc) == wmax(&pts[1]) && wmax(&sc) >= wmax(&rp));
        assert_eq!(&sc[HEAD..], &ib.split(&rp).unwrap()[1][HEAD..]);
    }
    let (gb, g0, gr) = ([1, v * 2, 128], [1, 1, RECORD], [1, RECORD, 1]);
    assert!(ib.share(&wh, gb, [0, 1]).is_none() && S.share(&pts[1], gb, [0, 1]).is_none());
    assert!(ib.share(&wh, [1, v, k], [v, 1]).is_none());
    // Overflowing serialized counts return None without panicking.
    for huge in [1u64 << (usize::BITS - 1), u64::MAX] {
        let (bad, mut b16) = (huge.to_le_bytes(), [0u8; HEAD]);
        b16[..8].copy_from_slice(&bad);
        assert!(ib.count(&bad).is_none() && S.count(&bad).is_none() && ib.split(&bad).is_none());
        assert!(ib.share(&b16, g0, [0, 1]).is_none() && S.share(&b16, g0, [0, 1]).is_none());
    }
    // Truncated body, mismatched header count, and trailing bytes return None.
    let one = S.pack(&vec![0.25f32; RECORD]);
    let (mut zh, mut es, mut ew) = (one.clone(), one, wh);
    zh[..8].copy_from_slice(&0u64.to_le_bytes());
    [&mut es, &mut ew].into_iter().for_each(|b| b.push(0));
    assert!(ib.split(&zh).is_none() && S.share(&zh, gr, [0, RECORD]).is_none());
    assert!(ib.split(&es[..es.len() - 1]).is_none() && S.share(&es, gr, [0, RECORD]).is_none());
    assert!(ib.split(&ew).is_none() && ib.share(&ew, [1, v, k], [0, per]).is_none());
    // Zero-volume geometry returns an empty header without iterating outer.
    let z = ib.pack(&[]);
    assert!(ib.share(&z, [usize::MAX, 0, 1], [0, 0]) == Some(z.clone()));
    assert!(S.share(&z, [usize::MAX, 0, 1], [0, 0]) == Some(z));
}
