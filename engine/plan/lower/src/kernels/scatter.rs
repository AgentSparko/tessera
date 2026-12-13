//! Writes rows into kept rows by slot and position.

use crate::Kernel;
use crate::Step;
use crate::form::{Load as Stored, plain, writable};
use crate::tree::{T, Tree};
use crate::{Arg, Launch, Shape, Source};
use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;

/// Row `r` lands in its slot's kept row.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn scatter(
    #[form(in_form)] x: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    rows: u32,
    width: u32,
    #[build] in_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] wide: bool,
    #[build] shift: u32,
) {
    if wide {
        let quads = width / 4;
        if gid() >= rows * quads {
            return;
        }
        let r = if shift > 0 {
            gid() >> shift
        } else {
            gid() / quads
        };
        let j4 = if shift > 0 {
            gid() & ((1u32 << shift) - 1)
        } else {
            gid() % quads
        };
        // Only the last of repeated rows writes.
        if r + 1u32 < rows
            && slots[(r + 1u32) as u64] == slots[r as u64]
            && positions[(r + 1u32) as u64] == positions[r as u64]
        {
            return;
        }
        let dst =
            kept_row(slots[r as u64], positions[r as u64]) as u64 * width as u64 + j4 as u64 * 4u64;
        let v = x.load4(gid() as u64 * 4u64);
        out.store4(dst, F32x4::new(v.x, v.y, v.z, v.w));
    } else {
        if gid() >= rows * width {
            return;
        }
        let r = gid() / width;
        let j = gid() % width;
        // Only the last of repeated rows writes.
        if r + 1u32 < rows
            && slots[(r + 1u32) as u64] == slots[r as u64]
            && positions[(r + 1u32) as u64] == positions[r as u64]
        {
            return;
        }
        let at = kept_row(slots[r as u64], positions[r as u64]) as u64 * width as u64 + j as u64;
        out[at] = x[gid() as u64];
    }
}

/// Quantizes rows into MLA INT4 or group-32 INT4 kept rows.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn scatter_int4(
    #[form(in_form)] x: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<U8>,
    rows: u32,
    groups: u32,
    #[build] in_form: &'static dyn Stored,
    #[build] rope: bool,
    #[build] interleaved: bool,
) {
    if gid() >= rows * groups {
        return;
    }
    let r = gid() / groups;
    let g = gid() % groups;
    // Only the last of repeated rows writes.
    if r + 1u32 < rows
        && slots[(r + 1u32) as u64] == slots[r as u64]
        && positions[(r + 1u32) as u64] == positions[r as u64]
    {
        return;
    }
    let src_row = r as u64 * (groups as u64 * 32u64 + if rope { 64u64 } else { 0u64 });
    let dst_row = kept_row(slots[r as u64], positions[r as u64]) as u64
        * (groups as u64 * 18u64 + if rope { 128u64 } else { 0u64 });
    let lat_at = src_row + g as u64 * 32u64;
    let mut vals = [0.0f32; 32];
    let mut neg_lo = 0.0f32;
    let mut hi = 0.0f32;
    for j in 0..32u32 {
        let v = x[lat_at + j as u64];
        vals[j as usize] = v;
        neg_lo = max(neg_lo, -v);
        hi = max(hi, v);
    }
    let raw = if neg_lo >= hi {
        max(neg_lo / 8.0f32, hi / 7.0f32)
    } else {
        -max(hi / 8.0f32, neg_lo / 7.0f32)
    };
    let s_bits = to_f16(raw);
    let scale = s_bits.f16(0u32);
    let inv = if scale == 0.0f32 {
        0.0f32
    } else {
        1.0f32 / scale
    };
    let s_at = if interleaved {
        dst_row + g as u64 * 18u64
    } else {
        dst_row + groups as u64 * 16u64 + g as u64 * 2u64
    };
    out[s_at] = s_bits & 0xffu32;
    out[s_at + 1u64] = (s_bits >> 8u32) & 0xffu32;
    let c_at = if interleaved {
        dst_row + g as u64 * 18u64 + 2u64
    } else {
        dst_row + g as u64 * 16u64
    };
    for j in 0..16u32 {
        let q0 = clamp(vals[(j * 2u32) as usize] * inv + 8.5f32, 0.0f32, 15.0f32) as u32;
        let q1 = clamp(
            vals[(j * 2u32 + 1u32) as usize] * inv + 8.5f32,
            0.0f32,
            15.0f32,
        ) as u32;
        out[c_at + j as u64] = (q0 & 0xfu32) | ((q1 & 0xfu32) << 4u32);
    }
    if rope {
        let r_src = src_row + 512u64 + g as u64 * 4u64;
        let r_dst = dst_row + 288u64 + g as u64 * 8u64;
        for w in 0..2u32 {
            let s = r_src + w as u64 * 2u64;
            let p = bf16_pair(x[s + 1u64], x[s]);
            for b in 0..4u32 {
                out[r_dst + w as u64 * 4u64 + b as u64] = (p >> (b * 8u32)) & 0xffu32;
            }
        }
    }
}

/// Quantizes rows into headless group-16 NVFP4 kept rows.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn scatter_nvfp4(
    #[form(in_form)] x: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<U8>,
    rows: u32,
    groups: u32,
    #[build] in_form: &'static dyn Stored,
) {
    if gid() >= rows * groups {
        return;
    }
    let r = gid() / groups;
    let g = gid() % groups;
    // Only the last of repeated rows writes.
    if r + 1u32 < rows
        && slots[(r + 1u32) as u64] == slots[r as u64]
        && positions[(r + 1u32) as u64] == positions[r as u64]
    {
        return;
    }
    let src = (r as u64 * groups as u64 + g as u64) * 16u64;
    let dst = kept_row(slots[r as u64], positions[r as u64]) as u64 * groups as u64 * 9u64
        + g as u64 * 9u64;
    let mut vals = [0.0f32; 16];
    let mut amax = 0.0f32;
    for j in 0..16u32 {
        let v = x[src + j as u64];
        vals[j as usize] = v;
        amax = max(amax, max(v, -v));
    }
    let s_bits = to_e4m3(amax / 6.0f32);
    let scale = s_bits.e4m3(0u32);
    let inv = if scale == 0.0f32 {
        0.0f32
    } else {
        1.0f32 / scale
    };
    out[dst] = s_bits & 0xffu32;
    for j in 0..8u32 {
        let q0 = to_e2m1(vals[(j * 2u32) as usize] * inv);
        let q1 = to_e2m1(vals[(j * 2u32 + 1u32) as usize] * inv);
        out[dst + 1u64 + j as u64] = (q0 & 0xfu32) | ((q1 & 0xfu32) << 4u32);
    }
}

/// `rows` of `width` elements into `slots` of `context` rows.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = crate,
    name = "scatter",
    sizes = [],
    work = self.rows * self.width,
    accepts = scatter_accepts,
    emits = scatter_emits,
    source = scatter_source,
    launches = scatter_launches,
)]
pub(crate) struct Scatter {
    pub rows: usize,
    pub width: usize,
    pub slots: usize,
    pub context: usize,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub input: &'static dyn Stored,
    pub output: &'static dyn Stored,
    pub wide: bool,
}

impl Scatter {
    fn shift(&self) -> u32 {
        let quads = self.width / 4;
        if self.wide && quads > 1 && quads.is_power_of_two() {
            quads.trailing_zeros()
        } else {
            0
        }
    }

    /// The scatter that runs append node `t` into kept `index`.
    pub(crate) fn at(tree: &Tree, t: T, index: u32) -> Option<Scatter> {
        let (_, kept, context) = tree.kept_layout(index)?;
        let node = tree.node(t);
        let all = &node.shape;
        let width: usize = all[2..].iter().product();
        let src = node.args[0];
        let (sf, nf) = (tree.node(src).form, node.form);
        let (input, output) = match nf.name() {
            "u32" if sf.name() == "u32" => (sf, nf),
            "u32" => return None,
            "int4" if width == 576 => (plain(sf), nf),
            "int4_512" if width == 512 => (plain(sf), nf),
            "int4_g32" if width > 0 && width.is_multiple_of(32) => (plain(sf), nf),
            "nvfp4_g16" if width > 0 && width.is_multiple_of(16) => (plain(sf), nf),
            "int4" | "int4_512" | "int4_g32" | "nvfp4" | "nvfp4_g16" => return None,
            _ => (plain(sf), writable(nf)),
        };
        let wide = width.is_multiple_of(4)
            && matches!(input.name(), "f32" | "bf16" | "f16" | "fp8")
            && matches!(output.name(), "f32" | "bf16" | "fp8");
        Some(Scatter {
            rows: tree.elements(src) / width,
            width,
            slots: all[0],
            context,
            kept,
            sparse: tree.is_sparse_kept(index),
            input,
            output,
            wide,
        })
    }
}

fn scatter_accepts(k: &Scatter, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.input.name(),
        _ => !form.narrow(),
    }
}

fn scatter_emits(k: &Scatter, form: &dyn Stored) -> bool {
    form.name() == k.output.name()
}

fn scatter_source(k: &Scatter) -> Source {
    let (o, kn, i) = (k.output.name(), k.kept.name(), k.input.name());
    let packed = match o {
        "nvfp4_g16" => Some(scatter_nvfp4_ir(k.input)),
        "int4" | "int4_512" | "int4_g32" => {
            Some(scatter_int4_ir(k.input, o == "int4", o == "int4_g32"))
        }
        _ => None,
    };
    if let Some(ir) = packed {
        return Source::named(
            kept::attach(ir, k.kept),
            format!("plan_scatter_{o}_{kn}_{i}"),
        );
    }
    let shift = k.shift();
    let body = kept::attach(scatter_ir(k.input, k.output, k.wide, shift), k.kept);
    let suffix = match (k.wide, shift) {
        (true, s) if s > 0 => format!("_x4_s{s}"),
        (true, _) => "_x4".into(),
        (false, _) => String::new(),
    };
    let entry = match (i, o) {
        ("f32", "f32") => format!("plan_scatter{suffix}_{kn}"),
        (a, b) => format!("plan_scatter{suffix}_{kn}_{a}_{b}"),
    };
    Source::named(body, entry)
}

fn scatter_launches(k: &Scatter, step: &Step) -> Vec<Launch> {
    let values = k.kept.values(k.slots, k.context);
    let kept = values.into_iter().map(|v| Arg::count(v as usize));
    let args = [step.read(0), step.read(1), step.read(2), step.out()];
    let table = step.kept_for(k.kept, !k.sparse);
    // Columns passed and threads per row.
    let (cols, per_row) = match k.output.name() {
        "int4" => (16, 16),
        "nvfp4_g16" => (k.width / 16, k.width / 16),
        "int4_512" | "int4_g32" => (k.width / 32, k.width / 32),
        _ if k.wide => (k.width, k.width / 4),
        _ => (k.width, k.width),
    };
    let sizes = [k.rows, cols].map(Arg::count);
    let args = args.into_iter().chain(table).chain(sizes).chain(kept);
    vec![Launch {
        args: args.collect(),
        shape: Shape::Line(k.rows * per_row),
    }]
}
