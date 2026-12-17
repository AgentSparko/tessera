//! Unit parity tests for SIMD `GeGLU` and `SwiGLU` host kernels.

use crate::gated_act::gated_act_slice;

#[test]
fn gated_act_matches_reference() {
    let n = 137usize;
    let gate: Vec<f32> = (0..n).map(|i| (i as f32 - 68.0) * 0.45).collect();
    let up: Vec<f32> = (0..n)
        .map(|i| ((i * 19 + 7) % 97) as f32 * 0.03 - 1.4)
        .collect();
    let g_bytes: Vec<u8> = gate.iter().flat_map(|v| v.to_le_bytes()).collect();
    let u_bytes: Vec<u8> = up.iter().flat_map(|v| v.to_le_bytes()).collect();
    for is_silu in [false, true] {
        let mut o_bytes = vec![0u8; n * 4];
        gated_act_slice(&mut o_bytes, &g_bytes, &u_bytes, [0, 0], 0, n, is_silu);
        let mut max_err = 0.0f32;
        for (i, ch) in o_bytes.as_chunks::<4>().0.iter().enumerate() {
            let got = f32::from_le_bytes(*ch);
            let x = f64::from(gate[i]);
            let y = f64::from(up[i]);
            let act = if is_silu {
                x / (1.0 + (-x).exp())
            } else {
                let k0 = (2.0 / std::f64::consts::PI).sqrt();
                0.5 * x * (1.0 + (k0 * (x + 0.044_715 * x * x * x)).tanh())
            };
            let want = (act * y) as f32;
            max_err = max_err.max((got - want).abs());
        }
        assert!(max_err < 1e-4, "silu={is_silu} max_err={max_err:e}");
    }
}
