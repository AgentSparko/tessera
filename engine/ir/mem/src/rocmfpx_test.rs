use crate::block_test::same_part;
use crate::form::Form;
use crate::rocmfpx::{
    FP2_BYTES, FP4_BYTES, FP4_FAST_BYTES, ROCMFP2, ROCMFP4, ROCMFP4_FAST, ue4m3_is_valid,
    ue4m3_to_f32,
};

// Golden vectors from upstream ROCmFPX C reference.
const GOLDEN_IN: [u32; 64] = [
    0x00000000, 0x3e7e6e28, 0x3e5078a4, 0x3d610ef0, 0xbdf93c1c, 0xbe71fcec, 0xbe6c0772, 0xbddb8e2c,
    0x3d90d817, 0x3e59b639, 0x3e7c0b61, 0x3e1dec20, 0xbc857ac6, 0xbe36c9f7, 0xbe7fbbf4, 0xbe46581e,
    0xbf0b89b5, 0x00000000, 0x40580d9a, 0x40486ee5, 0x3fa5531f, 0xbf9a79c2, 0xc045c5f5, 0xc0598373,
    0xbffccbad, 0x3ee917b6, 0x4029d25f, 0x405ff4ef, 0x4023f3bb, 0x3ea31c05, 0xc00590c6, 0xc05b72ae,
    0xbc5448e0, 0x00000000, 0x3bc73121, 0x3c600b7f, 0x3c6a4f29, 0x3bfa508c, 0xbb3f1fb1, 0xbc445e1d,
    0xbc74e01c, 0xbc289514, 0xb9cbdc8e, 0x3c1f167b, 0x3c737775, 0x3c4bc336, 0x3b70d7d0, 0xbbe40e13,
    0xc186dabb, 0xc1862acf, 0xc1023409, 0x4094927d, 0x4170ea87, 0x418e618a, 0x41377a93, 0xbf350831,
    0xc1485763, 0xc18fa1cf, 0xc163c857, 0xc050d775, 0x4115f85b, 0x4189dbf2, 0x41827927, 0x40e25dc4,
];

const GOLDEN_FP4_BYTES: [u8; 36] = [
    0xa0, 0x07, 0x76, 0x72, 0x4d, 0xcf, 0xef, 0xfc, 0xd3, 0x17, 0x67, 0x75, 0x69, 0x1e, 0xdf, 0xfe,
    0x14, 0x33, 0xfd, 0xf0, 0xc3, 0x36, 0x66, 0x74, 0x59, 0x0d, 0xee, 0xfd, 0xe0, 0xa4, 0x56, 0x75,
    0x72, 0x4c, 0x02, 0x46,
];

const GOLDEN_FP4_FAST_BYTES: [u8; 34] = [
    0xa0, 0x01, 0x71, 0x70, 0x40, 0xc9, 0xe9, 0xf0, 0xd0, 0x11, 0x61, 0x70, 0x60, 0x19, 0xd9, 0xf9,
    0x33, 0xf0, 0xf0, 0xc0, 0x30, 0x60, 0x70, 0x50, 0x00, 0xe0, 0xf0, 0xe0, 0xa0, 0x50, 0x70, 0x70,
    0x40, 0x46,
];

const GOLDEN_FP2_BYTES: [u8; 20] = [
    0xbe, 0x41, 0xfe, 0x01, 0xf9, 0x06, 0xf8, 0x0b, 0x1e, 0x3c, 0xe8, 0x1f, 0xd0, 0x6f, 0x90, 0x7f,
    0x40, 0xbe, 0x03, 0x50,
];

fn fnv1a_u32s(vals: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &v in vals {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

#[test]
fn golden_reference_bit_exact() {
    let input: Vec<f32> = GOLDEN_IN.iter().map(|&b| f32::from_bits(b)).collect();
    let cases: [(&dyn Form, &[u8], u64); 3] = [
        (&ROCMFP4, &GOLDEN_FP4_BYTES, 0x73478a3ac4644977),
        (&ROCMFP4_FAST, &GOLDEN_FP4_FAST_BYTES, 0xd3b03bf1b3cb1b79),
        (&ROCMFP2, &GOLDEN_FP2_BYTES, 0x572a20e85ed64205),
    ];
    for (form, want_bytes, want_hash) in cases {
        let got_bytes = form.pack(&input);
        assert_eq!(
            got_bytes.as_slice(),
            want_bytes,
            "{} pack bytes",
            form.name()
        );
        let got_out: Vec<u32> = (0..64)
            .map(|i| form.unpack(&got_bytes, i).to_bits())
            .collect();
        assert_eq!(
            fnv1a_u32s(&got_out),
            want_hash,
            "{} unpack digest",
            form.name()
        );
    }
}

#[test]
fn ue4m3_half_e4m3() {
    assert!(ue4m3_is_valid(0x00) && ue4m3_is_valid(0x7e));
    assert!(!ue4m3_is_valid(0x7f) && !ue4m3_is_valid(0x80) && !ue4m3_is_valid(0xff));
    assert_eq!(ue4m3_to_f32(0x00), 0.0);
    assert_eq!(ue4m3_to_f32(0x01), 1.0 / 1024.0);
    assert_eq!(ue4m3_to_f32(0x7e), 224.0);
    for bad in 0x7fu8..=0xffu8 {
        assert_eq!(ue4m3_to_f32(bad), 0.0);
    }
    // Every finite UE4M3 value equals 0.5 * OCP E4M3(e).
    for e in 0x00u8..=0x7eu8 {
        let ocp: f32 = tessera_graph::E4M3(e).into();
        assert_eq!(ue4m3_to_f32(e), 0.5 * ocp, "e={e:#04x}");
    }
}

#[test]
fn dot_share_and_edges() {
    let data: Vec<f32> = (0..256)
        .map(|i| ((i * 37) % 23) as f32 * 0.02 - 0.2)
        .collect();
    let x: Vec<f32> = (0..256).map(|i| (i % 7) as f32 - 3.0).collect();
    let zeros = vec![0.0f32; 128];

    for (form, blk_bytes) in [
        (&ROCMFP4 as &dyn Form, FP4_BYTES),
        (&ROCMFP4_FAST, FP4_FAST_BYTES),
        (&ROCMFP2, FP2_BYTES),
    ] {
        let bytes = form.pack(&data);
        assert_eq!(bytes.len(), form.bytes(256));
        assert_eq!(form.bytes(64), 2 * blk_bytes);
        assert_eq!(form.elements(2 * blk_bytes), 64);
        assert_eq!(form.offset(32), blk_bytes);
        assert_eq!(form.offset(0), 0);

        let want: f32 = (0..256).map(|i| x[i] * form.unpack(&bytes, i)).sum();
        let got = form.dot(&x, &bytes, 0);
        assert!(
            (got - want).abs() <= 1e-4,
            "{}: {got} vs {want}",
            form.name()
        );

        // Tail dot (< 32 elements)
        let tail_want: f32 = (0..19).map(|i| x[i] * form.unpack(&bytes, 32 + i)).sum();
        let tail_got = form.dot(&x[..19], &bytes, 32);
        assert!(
            (tail_got - tail_want).abs() <= 1e-4,
            "{} tail: {tail_got} vs {tail_want}",
            form.name()
        );

        // Share slicing
        same_part(form, &bytes, [2, 4, 32], [1, 2]);
        same_part(form, &bytes, [4, 2, 32], [1, 1]);
        assert!(form.share(&bytes, [16, 2, 8], [1, 1]).is_none());

        // Zero blocks unpack and dot to exact zero
        let zp = form.pack(&zeros);
        for i in 0..128 {
            assert_eq!(form.unpack(&zp, i), 0.0, "{} zero {i}", form.name());
        }
        assert_eq!(form.dot(&zeros, &zp, 0), 0.0);
    }
}
