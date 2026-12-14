//! DSL kernels for fused AdaLN and gated residual.

use tessera_codegen::prelude::*;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Launch, Shape, Step};

pub(super) fn pick_warps(width: usize, lanes: usize, wide: bool) -> usize {
    let steps = if wide { width / 4 } else { width };
    let max_w = (256 / lanes).clamp(1, 8);
    steps.div_ceil(lanes * 4).clamp(1, max_w)
}

pub(super) fn make_launch(
    body: &tessera_codegen::ir::Body,
    step: &Step,
    shape: Shape,
    scalars: &[(&str, Arg)],
    reads: &[Arg],
) -> Vec<Launch> {
    use tessera_codegen::ir::Param;
    let mut ri = 0usize;
    let mut args = Vec::with_capacity(body.params.len());
    for p in &body.params {
        args.push(match p {
            Param::Buffer { writes: true, .. } => step.out(),
            Param::Buffer { .. } => {
                let a = reads[ri].clone();
                ri += 1;
                a
            }
            Param::Scalar { name, .. } => scalars
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| panic!("unexpected scalar `{name}`")),
            _ => continue,
        });
    }
    vec![Launch { args, shape }]
}

/// Fused LayerNorm and AdaLN over 1-3 row segments.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub(super) fn adaln_kern(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(m_form)] m0: Buf<Dyn>,
    #[form(m_form)] m1: Buf<Dyn>,
    #[form(m_form)] m2: Buf<Dyn>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    seqs: u32,
    rows: u32,
    width: u32,
    r0: u32,
    r1: u32,
    ms0: u32,
    ms1: u32,
    ms2: u32,
    sc0: u32,
    sh0: u32,
    sc1: u32,
    sh1: u32,
    sc2: u32,
    sh2: u32,
    ps0: u32,
    ps1: u32,
    ps2: u32,
    eps: f32,
    #[build] segs: u32,
    #[build] has_shift: bool,
    #[build] wide: bool,
    #[build] lanes: u32,
    #[build] warps: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] m_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
) {
    let group_w = warps * lanes;
    let blk = gid() / group_w;
    if blk >= seqs * rows {
        return;
    }
    let tid = lid();
    let seq = blk / rows;
    let row = blk - seq * rows;
    let base = blk as u64 * width as u64;
    let ref_v = x[base];
    let mut s = 0.0f32;
    let mut sq = 0.0f32;
    if wide {
        let stride = group_w * 4u32;
        for col in ((tid * 4u32)..width).by(stride) {
            let v = x.load4(base + col as u64);
            let d0 = v.x - ref_v;
            let d1 = v.y - ref_v;
            let d2 = v.z - ref_v;
            let d3 = v.w - ref_v;
            s += (d0 + d1) + (d2 + d3);
            sq += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
    } else {
        for col in (tid..width).by(group_w) {
            let d = x[base + col as u64] - ref_v;
            s += d;
            sq += d * d;
        }
    }
    s = sum32(s);
    sq = sum32(sq);
    let mut mean = 0.0f32;
    let mut inv = 0.0f32;
    if warps > 1 {
        let mut sh_s = shared::<f32>(warps);
        let mut sh_q = shared::<f32>(warps);
        if lane() == 0 {
            sh_s[tid / lanes] = s;
            sh_q[tid / lanes] = sq;
        }
        barrier();
        let mut ts = 0.0f32;
        let mut tq = 0.0f32;
        for wi in 0..warps {
            ts += sh_s[wi];
            tq += sh_q[wi];
        }
        let d_mean = ts / width as f32;
        mean = ref_v + d_mean;
        inv = rsqrt(max(0.0f32, tq / width as f32 - d_mean * d_mean) + eps);
    } else {
        let d_mean = s / width as f32;
        mean = ref_v + d_mean;
        inv = rsqrt(max(0.0f32, sq / width as f32 - d_mean * d_mean) + eps);
    }
    let seg = if segs == 1u32 {
        0u32
    } else {
        if row < r0 {
            0u32
        } else {
            if segs == 2u32 || row < r0 + r1 {
                1u32
            } else {
                2u32
            }
        }
    };
    let m_off0 = if ps0 != 0u32 {
        seq as u64 * ms0 as u64
    } else {
        0u64
    };
    let m_off1 = if ps1 != 0u32 {
        seq as u64 * ms1 as u64
    } else {
        0u64
    };
    let m_off2 = if ps2 != 0u32 {
        seq as u64 * ms2 as u64
    } else {
        0u64
    };
    if wide {
        let stride = group_w * 4u32;
        for col in ((tid * 4u32)..width).by(stride) {
            let v = x.load4(base + col as u64);
            let n0 = (v.x - mean) * inv;
            let n1 = (v.y - mean) * inv;
            let n2 = (v.z - mean) * inv;
            let n3 = (v.w - mean) * inv;
            let mut g = F32x4::new(0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut b = F32x4::new(0.0f32, 0.0f32, 0.0f32, 0.0f32);
            if segs == 1u32 {
                g = m0.load4(m_off0 + sc0 as u64 + col as u64);
                if has_shift {
                    b = m1.load4(m_off1 + sh0 as u64 + col as u64);
                }
            } else {
                if seg == 0u32 {
                    g = m0.load4(m_off0 + sc0 as u64 + col as u64);
                    if has_shift {
                        b = m0.load4(m_off0 + sh0 as u64 + col as u64);
                    }
                } else {
                    if seg == 1u32 {
                        g = m1.load4(m_off1 + sc1 as u64 + col as u64);
                        if has_shift {
                            b = m1.load4(m_off1 + sh1 as u64 + col as u64);
                        }
                    } else {
                        g = m2.load4(m_off2 + sc2 as u64 + col as u64);
                        if has_shift {
                            b = m2.load4(m_off2 + sh2 as u64 + col as u64);
                        }
                    }
                }
            }
            let y = F32x4::new(
                n0 * g.x + n0 + b.x,
                n1 * g.y + n1 + b.y,
                n2 * g.z + n2 + b.z,
                n3 * g.w + n3 + b.w,
            );
            out.store4(base + col as u64, y);
        }
    } else {
        for col in (tid..width).by(group_w) {
            let n = (x[base + col as u64] - mean) * inv;
            let mut gv = 0.0f32;
            let mut bv = 0.0f32;
            if segs == 1u32 {
                gv = m0[m_off0 + sc0 as u64 + col as u64];
                if has_shift {
                    bv = m1[m_off1 + sh0 as u64 + col as u64];
                }
            } else {
                if seg == 0u32 {
                    gv = m0[m_off0 + sc0 as u64 + col as u64];
                    if has_shift {
                        bv = m0[m_off0 + sh0 as u64 + col as u64];
                    }
                } else {
                    if seg == 1u32 {
                        gv = m1[m_off1 + sc1 as u64 + col as u64];
                        if has_shift {
                            bv = m1[m_off1 + sh1 as u64 + col as u64];
                        }
                    } else {
                        gv = m2[m_off2 + sc2 as u64 + col as u64];
                        if has_shift {
                            bv = m2[m_off2 + sh2 as u64 + col as u64];
                        }
                    }
                }
            }
            out[base + col as u64] = n * gv + n + bv;
        }
    }
}

/// Fused gated residual over 1-3 row segments.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub(super) fn gated_kern(
    #[form(x_form)] xs: Buf<Dyn>,
    #[form(a_form)] a: Buf<Dyn>,
    #[form(b_form)] b: Buf<Dyn>,
    #[form(g_form)] g0: Buf<Dyn>,
    #[form(g_form)] g1: Buf<Dyn>,
    #[form(g_form)] g2: Buf<Dyn>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    total: u32,
    rows: u32,
    w_step: u32,
    r0: u32,
    r1: u32,
    gs0: u32,
    gs1: u32,
    gs2: u32,
    go0: u32,
    go1: u32,
    go2: u32,
    ps0: u32,
    ps1: u32,
    ps2: u32,
    #[build] segs: u32,
    #[build] has_b: bool,
    #[build] wide: bool,
    #[build] multi_seq: bool,
    #[build] x_form: &'static dyn Stored,
    #[build] a_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] g_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
) {
    let i = gid();
    if i >= total {
        return;
    }
    let c = i % w_step;
    let row_all = i / w_step;
    let seq = if multi_seq { row_all / rows } else { 0u32 };
    let row = if multi_seq {
        row_all - seq * rows
    } else {
        row_all
    };
    let seg = if segs == 1u32 {
        0u32
    } else {
        if row < r0 {
            0u32
        } else {
            if segs == 2u32 || row < r0 + r1 {
                1u32
            } else {
                2u32
            }
        }
    };
    let col = if wide { c as u64 * 4u64 } else { c as u64 };
    let mut g_off = 0u64;
    if seg == 0u32 {
        let base = if ps0 != 0u32 {
            seq as u64 * gs0 as u64
        } else {
            0u64
        };
        g_off = base + go0 as u64 + col;
    } else {
        if seg == 1u32 {
            let base = if ps1 != 0u32 {
                seq as u64 * gs1 as u64
            } else {
                0u64
            };
            g_off = base + go1 as u64 + col;
        } else {
            let base = if ps2 != 0u32 {
                seq as u64 * gs2 as u64
            } else {
                0u64
            };
            g_off = base + go2 as u64 + col;
        }
    }
    if wide {
        let idx = i as u64 * 4u64;
        let vx = xs.load4(idx);
        let va = a.load4(idx);
        let mut y0 = va.x;
        let mut y1 = va.y;
        let mut y2 = va.z;
        let mut y3 = va.w;
        if has_b {
            let vb = b.load4(idx);
            y0 += vb.x;
            y1 += vb.y;
            y2 += vb.z;
            y3 += vb.w;
        }
        let mut g = F32x4::new(0.0f32, 0.0f32, 0.0f32, 0.0f32);
        if seg == 0u32 {
            g = g0.load4(g_off);
        } else {
            if seg == 1u32 {
                g = g1.load4(g_off);
            } else {
                g = g2.load4(g_off);
            }
        }
        out.store4(
            idx,
            F32x4::new(
                vx.x + y0 * g.x,
                vx.y + y1 * g.y,
                vx.z + y2 * g.z,
                vx.w + y3 * g.w,
            ),
        );
    } else {
        let idx = i as u64;
        let mut y = a[idx];
        if has_b {
            y += b[idx];
        }
        let mut g = 0.0f32;
        if seg == 0u32 {
            g = g0[g_off];
        } else {
            if seg == 1u32 {
                g = g1[g_off];
            } else {
                g = g2[g_off];
            }
        }
        out[idx] = xs[idx] + y * g;
    }
}
