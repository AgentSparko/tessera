//! Tests for `mx4_kn` geometry and transpose math.

use tessera_codegen::form::named;
use tessera_steps::mx4_kn::{req_of, spans_overlap};
use tessera_steps::{Slot, pack_shape};

#[test]
fn mx4_kn_reqs() {
    let (dims, shape) = pack_shape(&[4, 768, 1024], 4 * 768 * 1024);
    let w = Slot {
        buffer: 1,
        offset: 256,
        len: 4 * 768 * 1024,
        form: named("mxfp4").unwrap(),
        dims,
        shape,
    };
    assert_eq!(req_of(w).unwrap().bytes, 4 * 768 * 32 * 17);
    let mut bad = w;
    bad.shape[1] = 764;
    assert!(req_of(bad).is_none());
    assert!(spans_overlap(100, 50, 140, 20) && !spans_overlap(100, 50, 150, 20));
    assert!(!spans_overlap(100, 50, 120, 0));

    let (n, kb_n) = (16usize, 2usize);
    let lut = [
        0.0f32, 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
    ];
    let src: Vec<u8> = (0..n * kb_n * 17)
        .map(|i| {
            if i % 17 == 0 {
                125 + (i % 5) as u8
            } else {
                (i * 37 + 11) as u8
            }
        })
        .collect();
    let (mut dq, mut ds) = (vec![0u32; kb_n * 32 * (n / 8)], vec![0u8; kb_n * n]);
    for kb in 0..kb_n {
        for wi in 0..n / 8 {
            for lane in 0..32 {
                let mut q = 0u32;
                for j in 0..8 {
                    let b = src[((wi * 8 + j) * kb_n + kb) * 17 + 1 + lane / 2];
                    q |= (((b >> ((lane & 1) * 4)) & 0xF) as u32) << (j * 4);
                }
                dq[(kb * 32 + lane) * (n / 8) + wi] = q;
            }
            for j in 0..8 {
                ds[kb * n + wi * 8 + j] = src[((wi * 8 + j) * kb_n + kb) * 17];
            }
        }
    }
    for col in 0..n {
        let (mut want, mut got) = (0.0f32, 0.0f32);
        for ki in (0..kb_n * 32).step_by(7) {
            let xk = (ki as f32 + 1.0) * 0.1;
            let bo = (col * kb_n + ki / 32) * 17;
            let ns = (src[bo + 1 + (ki & 31) / 2] >> ((ki & 1) * 4)) & 0xF;
            want = (lut[ns as usize] * f32::from_bits((src[bo] as u32) << 23)).mul_add(xk, want);
            let nd = ((dq[ki * (n / 8) + col / 8] >> ((col & 7) * 4)) & 0xF) as usize;
            let s = f32::from_bits((ds[(ki / 32) * n + col] as u32) << 23);
            got = (lut[nd] * s).mul_add(xk, got);
        }
        assert_eq!(got.to_bits(), want.to_bits());
    }
}
