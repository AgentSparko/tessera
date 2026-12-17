//! Native host kernels for vector elemwise ops.

use crate::exec::ArgVal;

/// Elemwise op mode encoded in the launch argument.
pub const MODE_ADD: u32 = 0;
pub const MODE_SCALE: u32 = 1;
pub const MODE_MUL_SCALAR: u32 = 2;
pub const MODE_ADD_MUL_SCALAR: u32 = 3;

/// Slice configuration for `elemwise_slice`.
#[derive(Clone, Copy, Debug)]
pub struct ElemwiseArgs {
    pub a_skip: usize,
    pub b_skip: usize,
    pub s_skip: usize,
    pub start: usize,
    pub take: usize,
    pub scale: f32,
    pub mode: u32,
}

#[inline(always)]
fn run_f32_core(a: &[f32], b: &[f32], out: &mut [f32], scale: f32, mode: u32) {
    match mode {
        MODE_ADD => {
            for ((&x, &y), o) in a.iter().zip(b).zip(out) {
                *o = x + y;
            }
        }
        MODE_SCALE | MODE_MUL_SCALAR => {
            for (&x, o) in a.iter().zip(out) {
                *o = x * scale;
            }
        }
        MODE_ADD_MUL_SCALAR => {
            for ((&x, &y), o) in a.iter().zip(b).zip(out) {
                *o = (x + y) * scale;
            }
        }
        _ => panic!("unknown cpu_elemwise mode {mode}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn run_f32_avx512(a: &[f32], b: &[f32], out: &mut [f32], scale: f32, mode: u32) {
    run_f32_core(a, b, out, scale, mode);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32], scale: f32, mode: u32) {
    run_f32_core(a, b, out, scale, mode);
}

#[inline(always)]
fn run_f32(a: &[f32], b: &[f32], out: &mut [f32], scale: f32, mode: u32) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") {
        // SAFETY: runtime check confirmed AVX-512F support.
        unsafe { run_f32_avx512(a, b, out, scale, mode) };
        return;
    } else if std::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime check confirmed AVX2 support.
        unsafe { run_f32_avx2(a, b, out, scale, mode) };
        return;
    }
    run_f32_core(a, b, out, scale, mode);
}

fn copy_f32(src: &[u8], dst: &mut [f32]) {
    for (d, ch) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
        *d = f32::from_le_bytes(*ch);
    }
}

/// Runs one slice of `cpu_elemwise` into `out_dst`.
pub fn elemwise_slice(
    out_dst: &mut [u8],
    a_buf: &[u8],
    b_buf: &[u8],
    s_buf: &[u8],
    cfg: &ElemwiseArgs,
) {
    if cfg.take == 0 {
        return;
    }
    let scale = match cfg.mode {
        MODE_MUL_SCALAR | MODE_ADD_MUL_SCALAR => {
            let so = cfg.s_skip * 4;
            f32::from_le_bytes(s_buf[so..so + 4].try_into().expect("4 bytes"))
        }
        _ => cfg.scale,
    };
    let bytes = cfg.take * 4;
    let a_off = (cfg.a_skip + cfg.start) * 4;
    let ab = &a_buf[a_off..a_off + bytes];
    let has_b = matches!(cfg.mode, MODE_ADD | MODE_ADD_MUL_SCALAR);
    let bb = if has_b {
        let b_off = (cfg.b_skip + cfg.start) * 4;
        &b_buf[b_off..b_off + bytes]
    } else {
        ab
    };
    // SAFETY: f32 has no invalid bit patterns.
    let (ah, af, _) = unsafe { ab.align_to::<f32>() };
    let (bh, bf, _) = unsafe { bb.align_to::<f32>() };
    let (oh, of, _) = unsafe { out_dst[..bytes].align_to_mut::<f32>() };
    if ah.is_empty() && bh.is_empty() && oh.is_empty() && of.len() == cfg.take {
        run_f32(af, bf, of, scale, cfg.mode);
        return;
    }
    let mut at = vec![0.0f32; cfg.take];
    let mut bt = vec![0.0f32; if has_b { cfg.take } else { 0 }];
    let mut ot = vec![0.0f32; cfg.take];
    copy_f32(ab, &mut at);
    if has_b {
        copy_f32(bb, &mut bt);
        run_f32(&at, &bt, &mut ot, scale, cfg.mode);
    } else {
        run_f32(&at, &at, &mut ot, scale, cfg.mode);
    }
    for (dst, &v) in out_dst[..bytes].as_chunks_mut::<4>().0.iter_mut().zip(&ot) {
        *dst = v.to_le_bytes();
    }
}

fn buf_arg(arg: &ArgVal) -> (usize, usize) {
    match *arg {
        ArgVal::Buf { at, skip, .. } => (at, skip),
        _ => panic!("expected buffer argument"),
    }
}

fn u32_arg(arg: &ArgVal) -> u32 {
    match *arg {
        ArgVal::U32(v) => v,
        _ => panic!("expected u32 argument"),
    }
}

/// Lockstep host dispatch for `cpu_elemwise`.
pub(crate) fn exec_elemwise(args: &[ArgVal], buffers: &mut [&mut [u8]]) {
    assert_eq!(args.len(), 8);
    let (a_at, a_skip) = buf_arg(&args[0]);
    let (b_at, b_skip) = buf_arg(&args[1]);
    let (s_at, s_skip) = buf_arg(&args[2]);
    let (o_at, o_skip) = buf_arg(&args[3]);
    let len = u32_arg(&args[4]) as usize;
    let scale = match args[6] {
        ArgVal::F32(v) => v,
        _ => panic!("expected f32 scale"),
    };
    let mode = u32_arg(&args[7]);
    let (ap, al) = (buffers[a_at].as_ptr(), buffers[a_at].len());
    let (bp, bl) = (buffers[b_at].as_ptr(), buffers[b_at].len());
    let (sp, sl) = (buffers[s_at].as_ptr(), buffers[s_at].len());
    let start = o_skip * 4;
    let bytes = len * 4;
    assert!(start + bytes <= buffers[o_at].len());
    // SAFETY: input buffers are read-only and output range is bounds-checked.
    let (a_buf, b_buf, s_buf) = unsafe {
        (
            std::slice::from_raw_parts(ap, al),
            std::slice::from_raw_parts(bp, bl),
            std::slice::from_raw_parts(sp, sl),
        )
    };
    let cfg = ElemwiseArgs {
        a_skip,
        b_skip,
        s_skip,
        start: 0,
        take: len,
        scale,
        mode,
    };
    elemwise_slice(
        &mut buffers[o_at][start..start + bytes],
        a_buf,
        b_buf,
        s_buf,
        &cfg,
    );
}
