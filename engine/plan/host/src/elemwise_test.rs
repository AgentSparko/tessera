//! Unit parity tests for `cpu_elemwise` host kernels.

use crate::elemwise::{
    ElemwiseArgs, MODE_ADD, MODE_ADD_MUL_SCALAR, MODE_MUL_SCALAR, MODE_SCALE, elemwise_slice,
};

#[test]
fn elemwise_modes_match_scalar() {
    let n = 137usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.13 - 8.0).collect();
    let b: Vec<f32> = (0..n)
        .map(|i| ((i * 7 + 3) % 41) as f32 * 0.2 - 4.0)
        .collect();
    let s = 0.375f32;
    let ab: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bb: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sb = s.to_le_bytes();
    for mode in [MODE_ADD, MODE_SCALE, MODE_MUL_SCALAR, MODE_ADD_MUL_SCALAR] {
        let mut ob = vec![0u8; n * 4];
        let cfg = ElemwiseArgs {
            a_skip: 0,
            b_skip: 0,
            s_skip: 0,
            start: 0,
            take: n,
            scale: s,
            mode,
        };
        elemwise_slice(&mut ob, &ab, &bb, &sb, &cfg);
        for (i, ch) in ob.as_chunks::<4>().0.iter().enumerate() {
            let got = f32::from_le_bytes(*ch);
            let want = match mode {
                MODE_ADD => a[i] + b[i],
                MODE_SCALE | MODE_MUL_SCALAR => a[i] * s,
                _ => (a[i] + b[i]) * s,
            };
            assert!((got - want).abs() < 1e-6, "mode={mode} i={i}");
        }
    }
}
