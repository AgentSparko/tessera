//! Grouped Metal MoE prefill kernels.

use super::MoeTune;
use tessera_graph::Order;
use tessera_linear::trellis_form::max_tiles;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, load_key};
use tessera_metal_trellis::group_draft;

const TX_SOURCE: &str = concat!(
    include_str!("../../mxfp4.metal"),
    include_str!("moe_tensor.metal")
);
const BF16_BN: usize = 128;
const BF16_BK: usize = 64;
const BF16_STRIDE: usize = 72;
const MX4_BK: usize = 32;
const MX4_STRIDE: usize = 40;
const PF_STRIDE: usize = 36;
const GUESS: f64 = 1.0e-12;

/// Picked MoE matmul sizes, expert layout, and optional fused post-op.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct MoeTxShape {
    pub(crate) rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) stride: usize,
    pub(crate) offset: usize,
    pub(crate) repeat: usize,
    pub(crate) first: usize,
    pub(crate) post: u32,
    pub(crate) cap_bits: u32,
}

impl MoeTxShape {
    /// Inputs, output, sizes, layout, and optional post-op arguments.
    pub(crate) fn args(&self, step: &Step) -> Vec<Arg> {
        let cap = f32::from_bits(self.cap_bits);
        let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
        args.extend([self.rows, self.n, self.k, self.count].map(Arg::count));
        args.extend([self.stride, self.offset, self.repeat, self.first].map(Arg::count));
        args.extend([Arg::value(&self.post), Arg::value(&cap)]);
        args
    }
}

/// Expected active tiles under Poisson routing.
fn active_tiles(rows: usize, count: usize, bm: usize) -> usize {
    let c = count.max(1) as f64;
    let avg = rows as f64 / c;
    let unique = (c * (1.0 - (-avg).exp())).ceil().max(1.0) as usize;
    let passes = rows.div_ceil(count.max(1)).div_ceil(bm);
    max_tiles(rows, count, bm).min(unique.saturating_mul(passes).max(1))
}

/// Adaptive tile height for grouped MoE prefill.
fn pick_bm(
    rows: usize,
    count: usize,
    n: usize,
    min_bm: usize,
    max_bm: usize,
    t: MoeTune<'_>,
) -> usize {
    if let Some(forced) = t.force_bm() {
        let snapped = match forced {
            ..=8 => 8,
            9..=16 => 16,
            17..=32 => 32,
            _ => 64,
        };
        return snapped.clamp(min_bm, max_bm);
    }
    let avg = rows / count.max(1);
    let raw = if avg <= t.bm8_max_rpe() || rows < 16 {
        8
    } else if avg <= t.bm16_max_rpe() || rows < 32 {
        16
    } else if avg <= t.bm32_max_rpe() || rows < 64 || n < 128 {
        32
    } else {
        64
    };
    raw.clamp(min_bm, max_bm)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("moe_metal_tx"),
    sizes = [self.shape.rows, self.shape.n, self.shape.k, self.shape.count],
    work = self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = tx_accepts,
    emits = tessera_linear::f32_only,
    needs = tx_needs(self),
    order = Order::PerConfig,
    source = Source::metal(TX_SOURCE, self.entry),
    launches = tx_launches,
    load = tx_load,
    load_key = load_key((self.shape, self.bm, self.bn, self.form.name(), self.entry)),
)]
struct MetalMoeTx {
    shape: MoeTxShape,
    bm: usize,
    bn: usize,
    bk: usize,
    threads: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn tx_accepts(k: &MetalMoeTx, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 2 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn tx_smem(k: &MetalMoeTx) -> usize {
    let out_rows = k.bm.min(16);
    let out_b = out_rows * k.bn * 4;
    let ab = if k.form.name() == "mxfp4" {
        (k.bm + k.bn) * MX4_STRIDE * 2
    } else {
        k.bm * BF16_STRIDE * 2
    };
    ab.max(out_b) + k.bm * 4
}

fn tx_needs(k: &MetalMoeTx) -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(k.threads, tx_smem(k))
    }
}

fn tx_load(k: &MetalMoeTx, _: usize) -> Option<Load> {
    let s = k.shape;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let active = active_tiles(s.rows, s.count, k.bm);
    let groups = s.n.div_ceil(k.bn) * tiles;
    let mut load = Load {
        threads: groups * k.threads,
        group: k.threads,
        trips: s.k.div_ceil(k.bk) as f64,
        reads: vec![
            k.form.bytes(active * s.n * s.k) as f64,
            (4 * (s.rows / s.repeat) * s.k) as f64,
            (4 * (1 + 3 * tiles + s.rows)) as f64,
        ],
        written: (4 * s.rows * s.n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.tensor_flops = (2 * k.bm * k.bn * k.bk / k.threads) as f64;
    load.trip.shared = (k.bm * k.bk / 2 / k.threads) as f64;
    load.trip.fresh = 1.0;
    Some(load)
}

fn tx_launches(k: &MetalMoeTx, step: &Step) -> Vec<Launch> {
    let s = k.shape;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let shape = Shape::grid((s.n.div_ceil(k.bn), tiles), k.threads);
    vec![Launch {
        args: s.args(step),
        shape,
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "moe_metal_pf_mxfp4",
    sizes = [self.shape.rows, self.shape.n, self.shape.k, self.shape.count],
    work = self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = matches!((input, form.name()), (0 | 2, "f32") | (1, "mxfp4")),
    emits = tessera_linear::f32_only,
    needs = pf_needs(self.bm),
    order = Order::PerConfig,
    source = Source::metal(super::SOURCE, self.entry),
    launches = pf_launches,
    load = pf_load,
    load_key = load_key((self.shape, self.bm, self.entry)),
)]
struct MetalMoePf {
    shape: MoeTxShape,
    bm: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn pf_needs(bm: usize) -> Needs {
    let smem = (bm + 64) * PF_STRIDE * 4 + bm * 4;
    Needs {
        tile: true,
        ..Needs::metal(super::THREADS, smem)
    }
}

fn pf_load(k: &MetalMoePf, _: usize) -> Option<Load> {
    let s = k.shape;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let active = active_tiles(s.rows, s.count, k.bm);
    let groups = s.n.div_ceil(64) * tiles;
    let mut load = Load {
        threads: groups * super::THREADS,
        group: super::THREADS,
        trips: s.k.div_ceil(MX4_BK) as f64,
        reads: vec![
            k.form.bytes(active * s.n * s.k) as f64,
            (4 * (s.rows / s.repeat) * s.k) as f64,
            (4 * (1 + 3 * tiles + s.rows)) as f64,
        ],
        written: (4 * s.rows * s.n) as f64,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.tile_flops = (2 * k.bm * 64 * MX4_BK / super::THREADS) as f64;
    load.trip.shared = ((k.bm + 64) * MX4_BK / super::THREADS) as f64;
    load.trip.fresh = 1.0;
    Some(load)
}

fn pf_launches(k: &MetalMoePf, step: &Step) -> Vec<Launch> {
    let s = k.shape;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let shape = Shape::grid((s.n.div_ceil(64), tiles), super::THREADS);
    vec![Launch {
        args: s.args(step),
        shape,
    }]
}

/// Grouped `MetalPickGroup` + Metal 4 `matmul2d` drafts for BF16 MoE prefill.
pub(crate) fn tensor_way(
    s: MoeTxShape,
    form: &'static dyn Stored,
    reads: &[Read],
    tune: MoeTune<'_>,
    choice: usize,
) -> Vec<Draft> {
    let min_rows = if form.name() == "mxfp4" {
        tune.pf_min_rows()
    } else {
        64
    };
    if s.count == 0
        || s.rows < min_rows
        || s.rows.saturating_mul(10) < s.count.saturating_mul(tune.pf_min_rpe_x10())
    {
        return Vec::new();
    }
    let (bm, bn, bk, threads, entry) = if form.name() == "mxfp4" {
        let bm = pick_bm(s.rows, s.count, s.n, 8, 64, tune);
        match bm {
            8 => (8, 64, MX4_BK, 128, "pm_mxfp4_tx8"),
            16 => (16, 64, MX4_BK, 128, "pm_mxfp4_tx16"),
            32 => (32, 64, MX4_BK, 128, "pm_mxfp4_tx32"),
            _ => (64, 128, MX4_BK, 256, "pm_mxfp4_tx64"),
        }
    } else {
        if s.k < BF16_BK || s.n < 64 || i32::try_from(BF16_BN.saturating_mul(s.k)).is_err() {
            return Vec::new();
        }
        (64, BF16_BN, BF16_BK, 128, "pm_bf16_tx")
    };
    let tx = MetalMoeTx {
        shape: s,
        bm,
        bn,
        bk,
        threads,
        form,
        entry,
    };
    vec![
        group_draft(s.rows, s.count, s.first, bm, reads[2]).choice(choice),
        Draft::new(tx, [reads[0], reads[1], Read::Draft(0)], s.rows * s.n).choice(choice),
    ]
}

/// Grouped `MetalPickGroup` + Metal 3 `simdgroup_float8x8` drafts for MXFP4.
pub(crate) fn mxfp4_pf_way(
    s: MoeTxShape,
    form: &'static dyn Stored,
    reads: &[Read],
    tune: MoeTune<'_>,
    choice: usize,
) -> Vec<Draft> {
    if s.count == 0
        || s.rows < tune.pf_min_rows()
        || s.rows.saturating_mul(10) < s.count.saturating_mul(tune.pf_min_rpe_x10())
    {
        return Vec::new();
    }
    let bm = pick_bm(s.rows, s.count, s.n, 8, 32, tune);
    let entry = match bm {
        8 => "pm_mxfp4_pf8",
        16 => "pm_mxfp4_pf16",
        _ => "pm_mxfp4_pf32",
    };
    let pf = MetalMoePf {
        shape: s,
        bm,
        form,
        entry,
    };
    vec![
        group_draft(s.rows, s.count, s.first, bm, reads[2]).choice(choice),
        Draft::new(pf, [reads[0], reads[1], Read::Draft(0)], s.rows * s.n).choice(choice),
    ]
}
