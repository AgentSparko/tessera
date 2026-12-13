//! SIMD CPU depthwise 2D convolution with optional bias and SiLU.

use tessera_codegen::form::Read;
use tessera_codegen::prelude::*;
use tessera_linear::find_dwconv;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, GUESS, Kernel, Launch, Shape, Step, T, Tree, ZoneKind, source};

const TARGET_TASKS: usize = 48;

/// One thread per strip of spatial pixels.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn cpu_dwconv(
    x: Buf<F32>,
    ids: Buf<U32>,
    #[form(form)] w: Buf<Dyn>,
    bias: Buf<F32>,
    resid: Buf<F32>,
    mut out: BufMut<F32>,
    total_rows: u32,
    pixels: u32,
    in_pixels: u32,
    channels: u32,
    taps_flags: u32,
    strip: u32,
    #[build] form: &'static dyn Stored,
) {
    let row0 = gid() * strip;
    if row0 >= total_rows {
        return;
    }
    let rows = if total_rows - row0 < strip {
        total_rows - row0
    } else {
        strip
    };
    out.dw_conv(
        x, ids, w, bias, resid, row0, rows, pixels, in_pixels, channels, taps_flags,
    );
}

/// Fused CPU depthwise conv over gathered neighbours.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_dwconv",
    sizes = [self.batch * self.pixels, self.channels, self.taps],
    work = self.batch * self.pixels * self.channels * self.taps,
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    accepts = dw_accepts,
    source = source("cpu_dwconv", cpu_dwconv_ir(self.form)),
    launches = dw_launches,
)]
struct CpuDwConv {
    batch: usize,
    in_pixels: usize,
    pixels: usize,
    channels: usize,
    taps: usize,
    flags: u32,
    form: &'static dyn Stored,
}

fn dw_accepts(k: &CpuDwConv, input: usize, form: &dyn Stored) -> bool {
    if input == 2 {
        form.name() == k.form.name()
    } else {
        !form.narrow()
    }
}

fn dw_launches(k: &CpuDwConv, step: &Step) -> Vec<Launch> {
    let total_rows = k.batch * k.pixels;
    let max_stripes = total_rows.div_ceil(16).max(1);
    let stripes = TARGET_TASKS.min(max_stripes);
    let strip = total_rows.div_ceil(stripes);
    let has_b = (k.flags & 1) != 0;
    let has_r = (k.flags & 4) != 0;
    let bias = step.read(if has_b { 3 } else { 0 });
    let resid = step.read(if has_r { 3 + usize::from(has_b) } else { 0 });
    let taps_flags = ((k.taps as u32) << 4) | (k.flags & 15);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        bias,
        resid,
        step.out(),
        Arg::count(total_rows),
        Arg::count(k.pixels),
        Arg::count(k.in_pixels),
        Arg::count(k.channels),
        Arg::value(&taps_flags),
        Arg::count(strip),
    ];
    let shape = Shape::Grid {
        across: stripes,
        down: 1,
        threads: 1,
    };
    vec![Launch { args, shape }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let dw = find_dwconv(tree, at)?;
    let wf = tree.node(dw.w).form;
    let ok_w = matches!(wf.read(), Read::F32 | Read::Bf16 | Read::F16 | Read::Fp8);
    let ok_b = dw.bias.is_none_or(|b| tree.node(b).form.name() == "f32");
    let ok_r = dw.resid.is_none_or(|r| tree.node(r).form.name() == "f32");
    let total_rows = dw.batch.checked_mul(dw.pixels)?;
    let total = total_rows.checked_mul(dw.channels)?;
    if !ok_w
        || !ok_b
        || !ok_r
        || tree.node(dw.src).form.name() != "f32"
        || tree.node(at).form.name() != "f32"
        || u32::try_from(total_rows).is_err()
        || u32::try_from(dw.in_pixels).is_err()
        || u32::try_from(dw.channels).is_err()
        || dw.taps > (u32::MAX as usize >> 4)
    {
        return None;
    }
    let flags = u32::from(dw.bias.is_some())
        | if dw.silu { 2 } else { 0 }
        | if dw.resid.is_some() { 4 } else { 0 };
    let k = CpuDwConv {
        batch: dw.batch,
        in_pixels: dw.in_pixels,
        pixels: dw.pixels,
        channels: dw.channels,
        taps: dw.taps,
        flags,
        form: wf,
    };
    Some(vec![Draft::new(k, dw.reads(), total)])
}

tessera_lower::rule!("cpu_dwconv", propose);
