use crate::block::MXFP8;
use crate::form::{Bf16, F16, Form};
use crate::mxfp8::{pack_f32_row, pack_mxfp8_scalar, pack_u16_row, widen_f16};

/// Every binary16 widens to the f16 form's value.
#[test]
fn widens_every_half() {
    for bits in 0u16..=u16::MAX {
        let (got, want) = (widen_f16(bits), F16.unpack(&bits.to_le_bytes(), 0));
        if want.is_nan() {
            assert!(got.is_nan(), "f16 {bits:#06x} expected NaN, got {got}");
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "f16 {bits:#06x}");
        }
    }
}

/// Zeros, subnormals, ties, overflow, Inf, NaN: same bytes as MXFP8.
#[test]
fn packs_like_mxfp8() {
    let mut mixed = std::array::from_fn(|i| ((i as f32) - 16.0) * 1.375);
    let special = [
        448.0,
        -448.0,
        0.5 / 512.0,
        1.5 / 512.0,
        7.5 / 512.0,
        1.0 / 64.0,
        f32::NAN,
        -0.0,
    ];
    mixed[..8].copy_from_slice(&special);
    let mut huge = [1.0e38f32; 32];
    huge[..3].copy_from_slice(&[-3.0e38, 0.0, f32::NAN]);
    let blocks = [
        [0.0; 32],
        [-0.0; 32],
        [f32::MAX; 32],
        [f32::INFINITY; 32],
        [f32::NAN; 32],
        mixed,
        huge,
    ];
    let flat: Vec<f32> = blocks.iter().flatten().copied().collect();
    let want = MXFP8.pack(&flat);
    // Inverted bytes expose any skipped block.
    let fresh = |want: &[u8]| want.iter().map(|b| !b).collect::<Vec<u8>>();
    let mut got = fresh(&want);
    for (blk, dst) in blocks.iter().zip(got.as_chunks_mut::<33>().0) {
        pack_mxfp8_scalar(blk, dst);
    }
    assert_eq!(got, want);
    let mut got = fresh(&want);
    pack_f32_row(&flat, got.as_chunks_mut::<33>().0);
    assert_eq!(got, want);
    // Bytes past the last whole block keep their old values.
    let mut tail = [0xAAu8; 66];
    pack_f32_row(&flat[..33], tail.as_chunks_mut::<33>().0);
    assert_eq!((&tail[..33], &tail[33..]), (&want[..33], &[0xAA; 33][..]));
    for half in [&Bf16 as &dyn Form, &F16] {
        let raw = half.pack(&flat);
        let want = MXFP8.pack(&half.unpack_all(&raw));
        let is_f16 = half.name() == "f16";
        let mut got = fresh(&want);
        pack_u16_row(&raw, got.as_chunks_mut::<33>().0, is_f16);
        assert_eq!(got, want, "{}", half.name());
        let mut tail = [0xAAu8; 66];
        pack_u16_row(&raw[..66], tail.as_chunks_mut::<33>().0, is_f16);
        assert_eq!((&tail[..33], &tail[33..]), (&want[..33], &[0xAA; 33][..]));
    }
}

/// `MXFP8P` reads MXFP8's values, and its splits keep scales.
#[test]
fn planar_matches_mxfp8() {
    use crate::mxfp8::{HEADER, MXFP8P, from_planar};
    let data: Vec<f32> = (0..4096)
        .map(|i| ((i * 37 % 1001) as f32 - 500.0) * 0.013)
        .collect();
    let (mx, planar) = (MXFP8.pack(&data), MXFP8P.pack(&data));
    assert_eq!(planar.len(), MXFP8P.bytes(data.len()));
    assert_eq!(from_planar(&planar, 0, data.len()), mx);
    for i in [0, 31, 32, 511, 512, 1500, 4095] {
        assert_eq!(
            MXFP8P.unpack(&planar, i).to_bits(),
            MXFP8.unpack(&mx, i).to_bits()
        );
    }
    let x = &data[..1024];
    let (p, m) = (MXFP8P.dot(x, &planar, 1024), MXFP8.dot(x, &mx, 1024));
    assert_eq!(p.to_bits(), m.to_bits());
    // Two rows of four, then half of every row.
    for (dims, part, from) in [([1, 4, 1024], [2, 2], 2048), ([4, 2, 512], [1, 1], 512)] {
        let got = MXFP8P.share(&planar, dims, part).expect("shares");
        let want: Vec<f32> = match dims[0] {
            1 => data[from..from + 2048].to_vec(),
            _ => data.chunks(1024).flat_map(|r| r[512..].to_vec()).collect(),
        };
        assert_eq!(got, MXFP8P.pack(&want));
        assert!(got[HEADER..].len() == want.len() / 32 * 33);
    }
    // Header count must match the payload size and alignment.
    assert!(MXFP8P.checks_bytes());
    assert!(MXFP8P.fits(data.len(), &planar));
    assert_eq!(MXFP8P.count(&planar), Some(data.len()));
    for bad_count in [0u64, 4064, 4097, 8192, u64::MAX] {
        let mut bad = planar.clone();
        bad[..8].copy_from_slice(&bad_count.to_le_bytes());
        assert!(!MXFP8P.fits(data.len(), &bad), "count={bad_count}");
        assert_eq!(MXFP8P.count(&bad), None, "count={bad_count}");
        assert_eq!(MXFP8P.share(&bad, [1, 4, 1024], [0, 2]), None);
    }
    assert!(!MXFP8P.fits(data.len(), &planar[..4]));
    assert_eq!(MXFP8P.count(&planar[..HEADER]), None);
}
