use crate::block::MXINT8;
use crate::form::{Form, named};
use crate::mxint8_soa::{
    ALIGN, BLOCK, HEAD_BYTES, Mxint8Soa, pack_matrix, pack_mxint8, parse_header,
};

fn unpack_mxint8(bytes: &[u8]) -> Option<Vec<u8>> {
    let hdr = parse_header(bytes)?;
    let elems = hdr.rows.checked_mul(hdr.cols)?;
    let groups = elems / BLOCK;
    let mut raw = vec![0u8; groups * 33];
    let q = &bytes[hdr.q_off..hdr.q_off + elems];
    let s = &bytes[hdr.s_off..hdr.s_off + groups];
    for (g, blk) in raw.as_chunks_mut::<33>().0.iter_mut().enumerate() {
        blk[0] = s[g];
        blk[1..].copy_from_slice(&q[g * BLOCK..(g + 1) * BLOCK]);
    }
    Some(raw)
}

#[test]
fn soa_matches_mxint8() {
    assert_eq!(named("mxint8_soa").unwrap().name(), "mxint8_soa");
    for (rows, cols) in [(16, 320), (32, 512), (24, 2048), (1, 128)] {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let s = if i % 3 == 0 { -1.0 } else { 1.0 };
                s * (((i * 41 + 7) % 500) as f32 / 125.0)
            })
            .collect();
        let raw_mx = MXINT8.pack(&data);
        let soa = pack_mxint8(&raw_mx, rows, cols);
        assert_eq!(soa, pack_matrix(&data, rows, cols));
        let h = parse_header(&soa).unwrap();
        assert_eq!((h.rows, h.cols, h.q_off), (rows, cols, HEAD_BYTES));
        assert_eq!(
            (h.q_off % ALIGN, h.s_off % ALIGN, soa.len() % ALIGN),
            (0, 0, 0)
        );
        assert!(Mxint8Soa.fits(rows * cols, &soa) && Mxint8Soa.fits_shape(&[rows, cols], &soa));
        assert!(Mxint8Soa.fits_shape(&[rows, cols], &Mxint8Soa.pack(&data)));
        assert_eq!(Mxint8Soa.count(&soa), Some(rows * cols));
        assert_eq!(unpack_mxint8(&soa), Some(raw_mx.clone()));
        let (want, got) = (MXINT8.unpack_all(&raw_mx), Mxint8Soa.unpack_all(&soa));
        assert!(
            got.len() == want.len()
                && got
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        for idx in [0, 1, 31, 32, cols - 1, rows * cols - 1] {
            assert_eq!(Mxint8Soa.unpack(&soa, idx).to_bits(), want[idx].to_bits());
        }
    }
}

#[test]
fn soa_share_gemv() {
    let (rows, cols) = (32, 320);
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 29 + 3) % 257) as f32 - 128.0) / 64.0)
        .collect();
    let raw = MXINT8.pack(&data);
    let soa = pack_mxint8(&raw, rows, cols);
    let rs = Mxint8Soa.share(&soa, [1, rows, cols], [8, 16]).unwrap();
    assert!(Mxint8Soa.fits_shape(&[16, cols], &rs));
    let r_ref = MXINT8.unpack_all(&MXINT8.pack(&data[8 * cols..24 * cols]));
    assert_eq!(Mxint8Soa.unpack_all(&rs), r_ref);
    let cs = Mxint8Soa.share(&soa, [rows, cols, 1], [64, 192]).unwrap();
    assert!(Mxint8Soa.fits_shape(&[rows, 192], &cs));
    let c_data: Vec<f32> = (0..rows)
        .flat_map(|r| data[r * cols + 64..r * cols + 256].iter().copied())
        .collect();
    assert_eq!(
        Mxint8Soa.unpack_all(&cs),
        MXINT8.unpack_all(&MXINT8.pack(&c_data))
    );
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) / 32.0)
        .collect();
    let h = parse_header(&soa).unwrap();
    let (qp, sp) = (&soa[h.q_off..h.q_off + rows * cols], &soa[h.s_off..]);
    for r in 0..rows {
        let (mut ds, mut dm) = (0.0f32, 0.0f32);
        let row = &raw[r * (cols / 32) * 33..(r + 1) * (cols / 32) * 33];
        for (g, blk) in row.as_chunks::<33>().0.iter().enumerate() {
            let ss = f32::from(tessera_graph::E8M0(sp[r * (cols / 32) + g]));
            let sm = f32::from(tessera_graph::E8M0(blk[0]));
            for j in 0..32 {
                ds = (ss * f32::from(qp[r * cols + g * 32 + j] as i8)).mul_add(x[g * 32 + j], ds);
                dm = (sm * f32::from(blk[1 + j] as i8)).mul_add(x[g * 32 + j], dm);
            }
        }
        assert_eq!(ds.to_bits(), dm.to_bits(), "row {r}");
    }
}

#[test]
fn soa_bad_share() {
    let soa = pack_matrix(&vec![1.0f32; 64], 2, 32);
    let mut bq = soa.clone();
    bq[16..24].copy_from_slice(&0u64.to_le_bytes());
    let mut bs = soa.clone();
    bs[24..32].copy_from_slice(&0u64.to_le_bytes());
    let (mut bm, mut ov) = (soa.clone(), soa.clone());
    bm[0] = b'X';
    ov.push(0);
    for b in [&bq[..], &bs[..], &bm[..], &soa[..soa.len() - 1], &ov[..]] {
        assert!(Mxint8Soa.share(b, [1, 2, 32], [0, 1]).is_none());
        assert!(Mxint8Soa.share(b, [2, 32, 1], [0, 32]).is_none());
    }
    let bad = Mxint8Soa.share(&soa, [2, 32, 1], [usize::MAX - 31, 32]);
    assert!(Mxint8Soa.share(&soa, [1, 2, 32], [usize::MAX, 1]).is_none() && bad.is_none());
    assert_eq!(
        (Mxint8Soa.bytes(usize::MAX), Mxint8Soa.bytes(usize::MAX - 1)),
        (usize::MAX, usize::MAX)
    );
    assert_eq!(Mxint8Soa.bytes_shape(&[usize::MAX, 2]), usize::MAX);
    assert_eq!(Mxint8Soa.bytes_shape(&[usize::MAX, 1]), usize::MAX);
    // Reject empty share dims exceeding u32::MAX.
    let e = pack_mxint8(&[], 1, 0);
    for (s, r) in [
        ([1, usize::MAX, 0], [0, usize::MAX]),
        ([usize::MAX, 0, 1], [0, 0]),
        ([1, 0, usize::MAX], [0, 0]),
        ([0, usize::MAX, 1], [0, usize::MAX]),
    ] {
        assert!(Mxint8Soa.share(&e, s, r).is_none());
    }
}
