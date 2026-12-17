//! Trellis split-K reductions and input rotation.

use super::{DTR_SMEM, dtr_needs, elem, prefill_defs, prefill_source_with};
use crate::{f32_only, io_defs};
use tessera_device::cuda_prefixed;
use tessera_device::epilogue::rot_out;
use tessera_graph::Order;
use tessera_linear::io::{
    BLOCK, RocmSource, THREADS, epi_accepts, epi_args, push_epi_reads, rocm_needs, x_accepts,
};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Kernel, Launch, Load, Shape, Step};

pub(crate) fn reduce_load_for(
    m: usize,
    n: usize,
    ks: usize,
    turned: bool,
    y_bf16: bool,
) -> Option<Load> {
    let mut reads = vec![(4 * ks * m * n) as f64];
    if turned {
        reads.push((4 * n) as f64);
    }
    Some(Load {
        threads: (n / BLOCK) * THREADS,
        group: THREADS,
        trips: ks as f64,
        reads,
        written: (elem(y_bf16) * m * n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

/// Split-K trellis reduction with output rotation and epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm.is_some() { "rocm_trellis_reduce_epi" } else { "trellis_reduce_epi" },
    sizes = [self.m, self.n, self.ks],
    work = self.m * self.n * self.ks,
    accepts = cred_accepts,
    emits = cred_emits,
    needs = if self.rocm.is_some() {
        rocm_needs(if rot_out(self.mode) { 2048 } else { 0 }, THREADS, false)
    } else {
        dtr_needs(if rot_out(self.mode) { 2048 } else { 0 })
    },
    order = Order::PerConfig,
    source = if let Some(src) = self.rocm.0 {
        tessera_lower::Source::rocm(
            cuda_prefixed(src, io_defs([], false, self.y_bf16, self.o_bf16)),
            "rocm_dtr_reduce_epi",
        )
    } else {
        prefill_source_with(
            "dtr_reduce_epi",
            prefill_defs(
                false,
                self.mx8,
                true,
                self.min_blocks.map(|v| ("DTR_RED_BLK", v)),
                [false, self.y_bf16, self.o_bf16],
            ),
        )
    },
    launches = cred_launches,
    load = cred_load,
    load_key = tessera_lower::load_key((
        self.m, self.n, self.ks, self.turned, self.mode, self.mx8, self.min_blocks,
        self.y_bf16, self.o_bf16, self.rocm.is_some(),
    )),
    unproven,
)]
pub(crate) struct TrellisRedEpi {
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) ks: usize,
    pub(crate) turned: bool,
    pub(crate) mode: u32,
    pub(crate) mx8: bool,
    pub(crate) min_blocks: Option<u32>,
    pub(crate) y_bf16: bool,
    pub(crate) o_bf16: bool,
    pub(crate) rocm: RocmSource,
}

fn cred_accepts(r: &TrellisRedEpi, input: usize, form: &dyn Stored) -> bool {
    let other_at = 1 + usize::from(r.turned);
    if input >= other_at {
        return epi_accepts(r.mode, input, other_at, r.o_bf16, form);
    }
    form.name() == "f32"
}

fn cred_emits(r: &TrellisRedEpi, form: &dyn Stored) -> bool {
    x_accepts(r.y_bf16, form)
}

fn cred_load(r: &TrellisRedEpi, _: usize) -> Option<Load> {
    let mut load = reduce_load_for(r.m, r.n, r.ks, r.turned, r.y_bf16)?;
    push_epi_reads(&mut load.reads, r.mode, r.o_bf16, r.m, r.n);
    if rot_out(r.mode) {
        load.reads.push((4 * r.n) as f64);
    }
    Some(load)
}

fn cred_launches(r: &TrellisRedEpi, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((r.n / BLOCK, r.m.div_ceil(8)), THREADS);
    let svh = if r.turned { step.read(1) } else { step.read(0) };
    let (other, bias) = epi_args(
        step,
        1 + usize::from(r.turned),
        r.mode,
        true,
        rot_out(r.mode),
    );
    let mut args = vec![step.read(0), svh, other, bias, step.out()];
    args.extend([r.m, r.n, r.ks, usize::from(r.turned)].map(Arg::count));
    args.push(Arg::value(&r.mode));
    crate::one_launch(args, shape)
}

/// Rotates and quantizes dense inputs once per 64x128 block.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm.is_some() {
        "rocm_trellis_prep"
    } else if self.mx8 {
        "trellis_prep"
    } else {
        "trellis_prep_f16"
    },
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = prep_accepts,
    emits = f32_only,
    needs = if self.rocm.is_some() {
        rocm_needs(16 * 1024, THREADS, true)
    } else {
        dtr_needs(DTR_SMEM)
    },
    order = Order::PerConfig,
    source = if let Some(src) = self.rocm.0 {
        tessera_lower::Source::rocm(
            cuda_prefixed(src, io_defs([], self.x_bf16, false, false)),
            "rocm_dtr_prep",
        )
    } else {
        prefill_source_with(
            if self.mx8 { "dtr_prep" } else { "dtr_prep_f16" },
            prefill_defs(
                false,
                self.mx8,
                true,
                self.min_blocks.map(|v| ("DTR_PREP_BLK", v)),
                [self.x_bf16, false, false],
            ),
        )
    },
    launches = prep_launches,
    load = prep_load,
    load_key = tessera_lower::load_key((
        self.m, self.k, self.min_blocks, self.turned, self.mx8, self.x_bf16, self.rocm.is_some(),
    )),
    shared,
    unproven,
)]
pub struct TrellisPrep {
    pub m: usize,
    pub k: usize,
    pub min_blocks: Option<u32>,
    pub turned: bool,
    pub mx8: bool,
    pub x_bf16: bool,
    pub rocm: RocmSource,
}

fn prep_accepts(p: &TrellisPrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(p.x_bf16, form),
        _ => form.name() == "f32",
    }
}

fn prep_load(p: &TrellisPrep, _: usize) -> Option<Load> {
    let groups = (p.k / BLOCK) * p.m.div_ceil(64);
    let mut reads = vec![(elem(p.x_bf16) * p.m * p.k) as f64];
    if p.turned {
        reads.push((4 * p.k) as f64);
    }
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: 1.0,
        reads,
        written: (p.m * p.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_launches(p: &TrellisPrep, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((p.k / BLOCK, p.m.div_ceil(64)), THREADS);
    let suh = if p.turned { step.read(1) } else { step.read(0) };
    let mut args = vec![step.read(0), suh, step.out()];
    args.extend([p.m, p.k, usize::from(p.turned)].map(Arg::count));
    crate::one_launch(args, shape)
}

/// Fuses `gelu_tanh(gate) * up` into 64x128 ROCm trellis prep.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_trellis_prep_geglu",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = geglu_prep_accepts,
    emits = f32_only,
    needs = rocm_needs(16 * 1024, THREADS, true),
    order = Order::PerConfig,
    source = tessera_lower::Source::rocm(
        cuda_prefixed(
            self.rocm.0.expect("rocm geglu prep requires rocm source"),
            io_defs([], self.x_bf16, false, self.o_bf16),
        ),
        "rocm_dtr_prep_geglu",
    ),
    launches = geglu_prep_launches,
    load = geglu_prep_load,
    load_key = tessera_lower::load_key((self.m, self.k, self.turned, self.x_bf16, self.o_bf16)),
    shared,
    unproven,
)]
pub(crate) struct RocmTrellisPrepGeglu {
    pub(crate) m: usize,
    pub(crate) k: usize,
    pub(crate) turned: bool,
    pub(crate) x_bf16: bool,
    pub(crate) o_bf16: bool,
    pub(crate) rocm: RocmSource,
}

fn geglu_prep_accepts(p: &RocmTrellisPrepGeglu, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(p.x_bf16, form),
        1 => x_accepts(p.o_bf16, form),
        _ => form.name() == "f32",
    }
}

fn geglu_prep_load(p: &RocmTrellisPrepGeglu, _: usize) -> Option<Load> {
    let groups = (p.k / BLOCK) * p.m.div_ceil(64);
    let mut reads = vec![
        (elem(p.x_bf16) * p.m * p.k) as f64,
        (elem(p.o_bf16) * p.m * p.k) as f64,
    ];
    if p.turned {
        reads.push((4 * p.k) as f64);
    }
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: 1.0,
        reads,
        written: (p.m * p.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn geglu_prep_launches(p: &RocmTrellisPrepGeglu, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((p.k / BLOCK, p.m.div_ceil(64)), THREADS);
    let suh = if p.turned { step.read(2) } else { step.read(0) };
    let mut args = vec![step.read(0), step.read(1), suh, step.out()];
    args.extend([p.m, p.k, usize::from(p.turned)].map(Arg::count));
    crate::one_launch(args, shape)
}
