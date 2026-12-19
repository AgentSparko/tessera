use crate::block::{
    INT2_G32, INT4_G32, INT4_G128, INT8_G16, INT8_G64, INT8_G128, MXFP4, MXFP8, MXINT8, NVFP4,
    NVFP4_G16, Q4_0, Q8_0, join_nvfp4,
};
use crate::form::Form;

/// Each form keeps `data` within a share of its largest.
#[test]
fn blocks_round_trip() {
    let data: Vec<f32> = (0..128)
        .map(|i| ((i * 37) % 23) as f32 * 0.01 - 0.1)
        .collect();
    let forms = [
        (&Q8_0 as &dyn Form, 0.005),
        (&Q4_0, 0.07),
        (&NVFP4, 0.17),
        (&NVFP4_G16, 0.17),
        (&MXFP8, 0.07),
        (&MXINT8, 0.01),
        (&MXFP4, 0.17),
        (&INT4_G32, 0.07),
        (&INT4_G128, 0.07),
        (&INT2_G32, 0.35),
        (&INT8_G16, 0.005),
        (&INT8_G64, 0.005),
        (&INT8_G128, 0.005),
    ];
    for (form, share) in forms {
        let back = form.roundtrip(&data);
        let top = data.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        for (x, y) in data.iter().zip(&back) {
            assert!(
                (x - y).abs() <= top * share,
                "{}: {x} came back {y}",
                form.name()
            );
        }
        let bytes = form.pack(&data);
        assert_eq!(bytes.len(), form.bytes(128));
        // A dot matches the plain sum over the unpacked elements.
        let x: Vec<f32> = (0..128).map(|i| (i % 7) as f32 - 3.0).collect();
        let want: f32 = (0..128).map(|i| x[i] * form.unpack(&bytes, i)).sum();
        let got = form.dot(&x, &bytes, 0);
        assert!(
            (got - want).abs() <= 1e-4,
            "{}: {got} for {want}",
            form.name()
        );
    }
    assert_eq!(
        (Q8_0.bytes(64), Q4_0.bytes(64), NVFP4.bytes(64)),
        (68, 36, 40)
    );
    assert_eq!(
        (
            MXFP8.bytes(64),
            MXINT8.bytes(64),
            MXFP4.bytes(64),
            INT4_G128.bytes(128)
        ),
        (66, 66, 34, 66)
    );
    assert_eq!(
        (Q4_0.elements(36), NVFP4.offset(32), NVFP4.offset(0)),
        (64, 22, 0)
    );
    assert_eq!(
        (
            NVFP4_G16.bytes(64),
            NVFP4_G16.offset(32),
            NVFP4_G16.offset(0)
        ),
        (36, 18, 0)
    );
}

/// A part decodes as the same elements of the whole.
pub(crate) fn same_part(
    form: &dyn Form,
    bytes: &[u8],
    [outer, whole, inner]: [usize; 3],
    [first, count]: [usize; 2],
) {
    let part = form
        .share(bytes, [outer, whole, inner], [first, count])
        .unwrap();
    for o in 0..outer {
        for i in 0..count * inner {
            let at = (o * whole + first) * inner + i;
            let got = form.unpack(&part, o * count * inner + i);
            assert_eq!(got, form.unpack(bytes, at), "{} element {at}", form.name());
        }
    }
}

#[test]
fn shares_round_trip() {
    let data: Vec<f32> = (0..256)
        .map(|i| ((i * 37) % 23) as f32 * 0.01 - 0.1)
        .collect();
    for form in [
        &Q8_0 as &dyn Form,
        &Q4_0,
        &NVFP4,
        &NVFP4_G16,
        &MXFP8,
        &INT4_G32,
    ] {
        let bytes = form.pack(&data);
        same_part(form, &bytes, [2, 4, 32], [1, 2]);
        same_part(form, &bytes, [4, 2, 32], [1, 1]);
        // Half a block is no part.
        assert!(form.share(&bytes, [16, 2, 8], [1, 1]).is_none());
    }
    let a: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.05).collect();
    let b: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.12).collect();
    let (pa, pb) = (NVFP4.pack(&a), NVFP4.pack(&b));
    let same = join_nvfp4(&[pa.clone(), pa.clone()]);
    assert_eq!(&same[4..pa.len()], &pa[4..]);
    let mixed = join_nvfp4(&[pa.clone(), pb.clone()]);
    let want: Vec<f32> = NVFP4
        .unpack_all(&pa)
        .into_iter()
        .chain(NVFP4.unpack_all(&pb))
        .collect();
    for (got, exp) in NVFP4.unpack_all(&mixed).into_iter().zip(want) {
        assert!((got - exp).abs() <= 0.15, "{got} vs {exp}");
    }
}

#[test]
fn pack_and_dot_edges() {
    use crate::block::{FP8_G128, INT2_G128, Nibble};

    let forms: &[&dyn Form] = &[
        &Q8_0, &Q4_0, &NVFP4, &NVFP4_G16, &MXFP8, &MXFP4, &INT4_G32, &INT4_G128, &INT2_G32,
        &INT2_G128, &FP8_G128, &INT8_G16, &INT8_G64, &INT8_G128, &MXINT8,
    ];
    // Zero blocks must unpack to zero for every code bias.
    let zeros = vec![0.0f32; 128];
    for &form in forms {
        let packed = form.pack(&zeros);
        for i in 0..128 {
            assert_eq!(form.unpack(&packed, i), 0.0, "{} zero {i}", form.name());
        }
        assert_eq!(
            form.dot(&zeros, &packed, 0),
            0.0,
            "{} zero dot",
            form.name()
        );
    }
    // Partial trailing blocks and non-zero block offsets match unpack.
    let data: Vec<f32> = (0..165)
        .map(|i| ((i * 53) % 29) as f32 * 0.05 - 0.7)
        .collect();
    let x: Vec<f32> = (0..165).map(|i| ((i * 19) % 11) as f32 - 5.0).collect();
    for &form in forms {
        let packed = form.pack(&data);
        let at = form.block();
        let tail = &x[at..];
        let want: f32 = tail
            .iter()
            .enumerate()
            .map(|(i, xi)| xi * form.unpack(&packed, at + i))
            .sum();
        let got = form.dot(tail, &packed, at);
        assert!(
            (got - want).abs() <= 1e-3,
            "{} offset tail: {got} vs {want}",
            form.name()
        );
    }
    // Symmetric nibble scale preserves first-occurrence sign on ties.
    use crate::block::Encode;
    assert!(Nibble::scale(&[2.0, -2.0, 0.5]) < 0.0);
    assert!(Nibble::scale(&[-2.0, 2.0, 0.5]) > 0.0);
    // MXINT8 codes: infinities saturate to +-127, NaN packs zero.
    let mut edge = vec![0.25f32; 64];
    edge[..3].copy_from_slice(&[f32::NEG_INFINITY, f32::INFINITY, f32::NAN]);
    edge[32..].fill(f32::NAN);
    let packed = MXINT8.pack(&edge);
    let codes: Vec<u8> = [&packed[1..33], &packed[34..66]].concat();
    assert!(!codes.contains(&0x80), "mxint8 code -128");
    assert_eq!(&codes[..3], &[0x81, 0x7F, 0x00]);
    assert!(codes[32..].iter().all(|&c| c == 0), "mxint8 NaN block");
}

#[test]
fn mxfp4p_roundtrip() {
    use crate::block::MXFP4;
    use crate::mxfp4p::{MXFP4P, expert_bytes, repack_tensor};
    let (ex, rows, cols) = (4usize, 6usize, 64usize);
    let eb = expert_bytes(rows, cols);
    let raw: Vec<u8> = (0..ex * eb).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
    let planar = repack_tensor(&raw, [ex, rows, cols]);
    let blks = rows * (cols / 32);
    for e in 0..ex {
        let (src_q, src_s) = planar[e * eb..(e + 1) * eb].split_at(blks * 16);
        let mut unpacked = vec![0u8; eb];
        let (q_in, _) = src_q.as_chunks::<16>();
        let (dst, _) = unpacked.as_chunks_mut::<17>();
        for ((q, &s), blk) in q_in.iter().zip(src_s).zip(dst) {
            blk[0] = s;
            blk[1..].copy_from_slice(q);
        }
        assert_eq!(unpacked, raw[e * eb..(e + 1) * eb]);
    }
    let cut_raw = MXFP4.share(&raw, [ex, rows, cols], [2, 3]).unwrap();
    let cut_p = MXFP4P.share(&planar, [ex, rows, cols], [2, 3]).unwrap();
    assert_eq!(cut_p, repack_tensor(&cut_raw, [ex, 3, cols]));
    let bad = MXFP4P.share(&planar[..eb], [1, rows, cols], [0, 3]);
    let bad_c = MXFP4P.share(&planar, [ex * rows, cols, 1], [0, 32]);
    let ok_s = MXFP4P.shares(&[4, 256, 2304], 2, 576) && !MXFP4P.shares(&[4, 256, 2304], 2, 560);
    assert!(bad.is_none() && bad_c.is_none() && ok_s && !MXFP4P.packs() && MXFP4P.offset(0) == 0);
    assert!(std::panic::catch_unwind(|| MXFP4P.unpack(&planar, 0)).is_err());
    assert!(std::panic::catch_unwind(|| MXFP4P.unpack_all(&planar)).is_err());
    assert!(std::panic::catch_unwind(|| MXFP4P.offset(32)).is_err());
    assert!(std::panic::catch_unwind(|| MXFP4P.pack(&[0.0; 32])).is_err());
}
