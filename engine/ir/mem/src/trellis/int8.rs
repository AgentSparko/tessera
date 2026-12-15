//! Host int8 codes for rotated pmul1x-f16 trellis matmuls.

/// Int8 code of step `S - 510`, ties toward zero.
pub fn weight_code(d: i32) -> i32 {
    let e = d + 1;
    (e - (e >> 31)) >> 2
}

/// Int8 codes and dequant scale of one rotated span.
pub fn quantize(v: &[f32]) -> (Vec<i32>, f32) {
    let amax = v.iter().fold(0f32, |a, x| a.max(x.abs()));
    let s = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let q = v
        .iter()
        .map(|x| ((x * s).round_ties_even() as i32).clamp(-127, 127));
    (q.collect(), amax / 127.0)
}
