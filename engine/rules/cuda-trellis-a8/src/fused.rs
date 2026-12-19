//! Fused norm and multi-suh int8 activation prep kernel.

use crate::{A8_CUH, STREAM_BYTES, TILE_WORDS};
use tessera_device::io::{BLOCK, THREADS, cuda_needs, x_accepts};
use tessera_device::{f32_only, io_defs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Shape, Step};

tessera_device::device_module!(
    a8_fused_source,
    a8_fused_source_with = Cuda(
        "a8_prep_fused.kernel",
        include_str!("a8_prep_fused.cu"),
        &[("a8.cuh", A8_CUH)]
    )
);

/// Fused norm flags and inputs for `fused_prep_draft`.
#[derive(Clone, Copy)]
pub struct FusedSpec {
    pub m: usize,
    pub k: usize,
    pub mode: u32,
    pub count: usize,
    pub eps: f32,
    pub flags: u32,
    pub x_bf16: bool,
    pub min_blocks: Option<u32>,
}

/// Output words of one A8 slot with scales.
fn fused_slot_words(m: usize, k: usize, mode: u32) -> usize {
    let (tiles, blocks) = (m.div_ceil(64), k / BLOCK);
    let sx = if mode == 1 { 64 } else { 64 * blocks };
    tiles * (blocks * 8 * TILE_WORDS + sx)
}

/// Builds a fused norm / multi-suh A8 prep draft.
pub fn fused_prep_draft(spec: FusedSpec, reads: Vec<Read>) -> Draft {
    let out_bytes = spec.count * spec.m.saturating_mul(spec.k);
    let stream_out = out_bytes >= STREAM_BYTES;
    let kernel = A8PrepFused {
        m: spec.m,
        k: spec.k,
        mode: spec.mode,
        count: spec.count,
        eps: spec.eps,
        flags: spec.flags,
        x_bf16: spec.x_bf16,
        stream_out,
        min_blocks: spec.min_blocks,
    };
    Draft::new(
        kernel,
        reads,
        spec.count * fused_slot_words(spec.m, spec.k, spec.mode),
    )
}

/// Input slots of norm weight, norm bias and first suh.
pub fn norm_input_slots(flags: u32) -> (Option<usize>, Option<usize>, usize) {
    let w = ((flags & 1) != 0).then_some(1);
    let next = 1 + usize::from(w.is_some());
    let b = ((flags & 4) != 0).then_some(next);
    (w, b, next + usize::from(b.is_some()))
}

/// Checks input forms for fused norm / multi-suh prep kernels.
pub fn norm_accepts(flags: u32, x_bf16: bool, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        return x_accepts(x_bf16, form);
    }
    let (w, b, _) = norm_input_slots(flags);
    for (slot, bf) in [(w, 2), (b, 8)] {
        if slot == Some(input) {
            return x_accepts((flags & bf) != 0, form);
        }
    }
    form.name() == "f32"
}

fn fused_name(p: &A8PrepFused) -> &'static str {
    let has_norm = (p.flags & 32) != 0;
    let center = (p.flags & 16) != 0;
    match (has_norm, center, p.count) {
        (true, true, _) => "trellis_prep_a8_ln",
        (true, false, 1) => "trellis_prep_a8_rms",
        (true, false, 2) => "trellis_prep_a8_rms2",
        (true, false, _) => "trellis_prep_a8_rms3",
        (false, _, 2) => "trellis_prep_a8_pair",
        (false, _, _) => "trellis_prep_a8_multi",
    }
}

fn group_g(nb: usize) -> usize {
    if nb.is_multiple_of(4) {
        4
    } else if nb.is_multiple_of(2) {
        2
    } else {
        1
    }
}

fn fused_smem(p: &A8PrepFused) -> usize {
    let has_norm = (p.flags & 32) != 0;
    if p.mode == 2 && !has_norm {
        TILE_WORDS * 4 + 32
    } else {
        let g = group_g(p.k / BLOCK);
        let sx = if p.mode == 1 { 32 } else { g * 32 };
        g * TILE_WORDS * 4 + sx
    }
}

fn fused_defs(p: &A8PrepFused) -> Vec<(&'static str, usize)> {
    let has_norm = (p.flags & 32) != 0;
    let mut defs = vec![
        ("A8_GRAN", p.mode as usize),
        ("A8_FUSED_NORM", usize::from(has_norm)),
        ("A8_FUSED_COUNT", p.count),
    ];
    if p.mode == 1 || has_norm {
        defs.push(("A8_FUSED_NBLK", p.k / BLOCK));
    }
    if p.stream_out {
        defs.push(("A8_PREP_STREAM", 1));
    }
    if let Some(v) = p.min_blocks {
        defs.push(("A8_PREP_BLK", v as usize));
    }
    io_defs(defs, p.x_bf16, false, false)
}

/// Fused norm and multi-suh int8 activation prep.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = fused_name(self),
    sizes = [self.m, self.k, self.count],
    work = self.m * self.k * self.count,
    accepts = norm_accepts(self.flags, self.x_bf16, input, form),
    emits = f32_only,
    needs = cuda_needs(fused_smem(self)),
    order = Order::PerConfig,
    source = a8_fused_source_with("a8_prep_fused", fused_defs(self)),
    launches = fused_launches,
    load = fused_load,
    load_key = tessera_lower::load_key((
        self.m, self.k, self.mode, self.count, self.flags, self.x_bf16,
        self.stream_out, self.min_blocks,
    )),
    shared,
    unproven,
)]
struct A8PrepFused {
    m: usize,
    k: usize,
    mode: u32,
    count: usize,
    eps: f32,
    flags: u32,
    x_bf16: bool,
    stream_out: bool,
    min_blocks: Option<u32>,
}

fn fused_load(p: &A8PrepFused, _: usize) -> Option<Load> {
    let has_norm = (p.flags & 32) != 0;
    let across = if p.mode == 2 && !has_norm {
        p.k / BLOCK
    } else {
        1
    };
    let elem = |bf: bool| if bf { 2usize } else { 4 };
    let mut reads = vec![(elem(p.x_bf16) * p.m * p.k) as f64];
    for (has, bf) in [(1, 2), (4, 8)] {
        if (p.flags & has) != 0 {
            reads.push((elem((p.flags & bf) != 0) * p.k) as f64);
        }
    }
    reads.extend(std::iter::repeat_n((4 * p.k) as f64, p.count));
    Some(Load {
        threads: across * p.m.div_ceil(8) * THREADS,
        group: THREADS,
        trips: 1.0,
        reads,
        written: (p.count * p.m * p.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn fused_launches(p: &A8PrepFused, step: &Step) -> Vec<Launch> {
    let has_norm = (p.flags & 32) != 0;
    let across = if p.mode == 2 && !has_norm {
        p.k / BLOCK
    } else {
        1
    };
    let shape = Shape::Grid {
        across,
        down: p.m.div_ceil(8),
        threads: THREADS,
    };
    let (w, b, suh0) = norm_input_slots(p.flags);
    let opt = |slot: Option<usize>| slot.map_or(step.read(0), |i| step.read(i));
    let suh = |i: usize| step.read(suh0 + if p.count > i { i } else { 0 });
    vec![Launch {
        args: vec![
            step.read(0),
            opt(w),
            opt(b),
            suh(0),
            suh(1),
            suh(2),
            suh(3),
            step.out(),
            Arg::count(p.m),
            Arg::count(p.k),
            Arg::value(&p.eps),
            Arg::value(&p.flags),
        ],
        shape,
    }]
}
