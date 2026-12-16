//! A narrow value as floats, for kernels that read floats.

use crate::Kernel;
use crate::Step;
use crate::form::{F32_FORM, Load as Stored};
use crate::{Arg, Launch, Shape, Source};
use tessera_codegen::prelude::*;
use tessera_work::Load;

fn is_wide(len: usize, form: &dyn Stored) -> bool {
    len.is_multiple_of(4) && matches!(form.name(), "bf16" | "f16" | "f32" | "fp8")
}

/// One thread per element, widened to f32.
#[kernel]
fn widen(
    #[form(form)] x: Buf<Dyn>,
    mut out: BufMut<F32>,
    len: u32,
    #[build] form: &'static dyn Stored,
) {
    if gid() >= len {
        return;
    }
    out[gid() as u64] = x[gid() as u64];
}

/// Four elements per thread, converted between two scalar forms.
#[kernel]
fn cast_x4(
    #[form(in_form)] x: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    quads: u32,
    #[build] in_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    if gid() >= quads {
        return;
    }
    let base = gid() as u64 * 4u64;
    let v = x.load4(base);
    out.store4(base, F32x4::new(v.x, v.y, v.z, v.w));
}

/// Widens `len` elements of `form` to f32.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = crate,
    name = "widen",
    sizes = [],
    work = self.len,
    launches = widen_launches,
    shape = Shape::Line(widen_count(self)),
    source = widen_source,
    load = widen_load,
    load_key = crate::load_key((self.len, self.form.name())),
    accepts = widen_accepts,
)]
pub struct Widen {
    pub len: usize,
    pub form: &'static dyn Stored,
}

fn widen_body(k: &Widen) -> tessera_codegen::ir::Body {
    if is_wide(k.len, k.form) {
        cast_x4_ir(k.form, F32_FORM)
    } else {
        widen_ir(k.form)
    }
}

fn widen_count(k: &Widen) -> usize {
    if is_wide(k.len, k.form) {
        k.len / 4
    } else {
        k.len
    }
}

fn widen_launches(k: &Widen, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(widen_count(k))],
        shape: Shape::Line(widen_count(k)),
    }]
}

fn widen_source(k: &Widen) -> Source {
    let tag = if is_wide(k.len, k.form) { "_x4" } else { "" };
    Source::named(widen_body(k), format!("plan_widen{tag}_{}", k.form.name()))
}

fn cast_load(len: usize, trip: crate::Ops, read: f64, written: f64) -> Option<Load> {
    Some(Load {
        threads: len,
        group: 256,
        trips: 1.0,
        trip,
        reads: vec![read],
        written,
        flight: 4.0,
        ..Load::default()
    })
}

fn widen_load(k: &Widen, _: usize) -> Option<Load> {
    cast_load(
        widen_count(k),
        widen_body(k).trip(),
        k.form.bytes(k.len) as f64,
        4.0 * k.len as f64,
    )
}

fn widen_accepts(k: &Widen, _: usize, form: &dyn Stored) -> bool {
    form.name() == k.form.name()
}

/// One thread per element, narrowed from f32.
#[kernel]
fn narrow(
    x: Buf<F32>,
    #[form(form)] mut out: BufMut<Dyn>,
    len: u32,
    #[build] form: &'static dyn Stored,
) {
    if gid() >= len {
        return;
    }
    out[gid() as u64] = x[gid() as u64];
}

/// One thread per 32-element block, narrowed to OCP mxfp8.
#[kernel]
fn narrow_mxfp8(x: Buf<F32>, mut out: BufMut<U8>, blocks: u32) {
    if gid() >= blocks {
        return;
    }
    let src = gid() as u64 * 32;
    let mut amax = 0.0f32;
    for j in 0..32u32 {
        let v = f32::from_bits(x[src + j as u64].to_bits() & 0x7fff_ffffu32);
        amax = max(amax, v);
    }
    let bits = (amax * 0.002232142857f32).to_bits();
    let mut e = bits >> 23;
    if (bits & 0x7f_ffffu32) != 0 {
        e += 1;
    }
    if amax == 0.0f32 {
        e = 127;
    }
    if e < 1 {
        e = 1;
    }
    if e > 253 {
        e = 253;
    }
    let inv = f32::from_bits((254 - e) << 23);
    let dst = gid() as u64 * 33;
    out[dst] = e;
    for j in 0..32u32 {
        out[dst + 1 + j as u64] = to_e4m3(x[src + j as u64] * inv);
    }
}

/// Narrows `len` floats into `form`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = crate,
    name = "narrow",
    sizes = [],
    work = self.len,
    launches = narrow_launches,
    shape = Shape::Line(narrow_count(self)),
    source = narrow_source,
    load = narrow_load,
    load_key = crate::load_key((self.len, self.form.name())),
    emits = narrow_emits,
)]
pub(crate) struct Narrow {
    pub len: usize,
    pub form: &'static dyn Stored,
}

fn narrow_body(k: &Narrow) -> tessera_codegen::ir::Body {
    match k.form.name() {
        "mxfp8" => narrow_mxfp8_ir(),
        _ if is_wide(k.len, k.form) => cast_x4_ir(F32_FORM, k.form),
        _ => narrow_ir(k.form),
    }
}

fn narrow_count(k: &Narrow) -> usize {
    match k.form.name() {
        "mxfp8" => k.len.div_ceil(32),
        _ if is_wide(k.len, k.form) => k.len / 4,
        _ => k.len,
    }
}

fn narrow_launches(k: &Narrow, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(narrow_count(k))],
        shape: Shape::Line(narrow_count(k)),
    }]
}

fn narrow_source(k: &Narrow) -> Source {
    let tag = if is_wide(k.len, k.form) { "_x4" } else { "" };
    Source::named(
        narrow_body(k),
        format!("plan_narrow{tag}_{}", k.form.name()),
    )
}

fn narrow_load(k: &Narrow, _: usize) -> Option<Load> {
    cast_load(
        narrow_count(k),
        narrow_body(k).trip(),
        4.0 * k.len as f64,
        k.form.bytes(k.len) as f64,
    )
}

fn narrow_emits(k: &Narrow, form: &dyn Stored) -> bool {
    form.name() == k.form.name()
}
