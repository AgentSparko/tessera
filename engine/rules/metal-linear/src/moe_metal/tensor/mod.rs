//! Grouped Metal 4 `matmul2d` prefill for BF16 MoE experts.

use crate::trellis_metal::{MetalPickGroup, max_pick_tiles};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step};

const SOURCE: &str = include_str!("moe_tensor.metal");
const BM: usize = 64;
const BN: usize = 128;
const BK: usize = 64;
const STRIDE: usize = 72;
const THREADS: usize = 128;
const MAX_EXPERTS: usize = 1024;
const SMEM: usize = BM * STRIDE * 2 + BM * 4;
const GUESS: f64 = 1.0e-12;

/// Picked MoE matmul sizes and expert layout.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeTxShape {
    pub(crate) rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) stride: usize,
    pub(crate) offset: usize,
    pub(crate) repeat: usize,
    pub(crate) first: usize,
}

impl MoeTxShape {
    /// Inputs, output, then the sizes and layout.
    pub(crate) fn args(&self, step: &Step) -> Vec<Arg> {
        let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
        args.extend([self.rows, self.n, self.k, self.count].map(Arg::count));
        args.extend([self.stride, self.offset, self.repeat, self.first].map(Arg::count));
        args
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "moe_metal_tx_bf16",
    sizes = [self.shape.rows, self.shape.n, self.shape.k, self.shape.count],
    work = self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = tx_accepts,
    emits = crate::f32_only,
    needs = tx_needs(),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, "pm_bf16_tx"),
    launches = tx_launches,
    load = tx_load,
)]
struct MetalMoeTx {
    shape: MoeTxShape,
}

fn tx_accepts(_: &MetalMoeTx, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 2 => form.name() == "f32",
        1 => form.name() == BF16_FORM.name(),
        _ => false,
    }
}

fn tx_needs() -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(THREADS, SMEM)
    }
}

fn tx_load(k: &MetalMoeTx, _: usize) -> Option<Load> {
    let s = k.shape;
    let tiles = max_pick_tiles(s.rows, s.count, BM);
    let active = s.count * s.rows.div_ceil(s.count.max(1)).div_ceil(BM);
    let groups = s.n.div_ceil(BN) * tiles;
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: s.k.div_ceil(BK) as f64,
        reads: vec![
            (2 * active * s.n * s.k) as f64,
            (4 * (s.rows / s.repeat) * s.k) as f64,
            (4 * (1 + 3 * tiles + s.rows)) as f64,
        ],
        written: (4 * s.rows * s.n) as f64,
        flight: 1024.0,
        group_bytes: SMEM as f64,
        ..Load::default()
    };
    load.trip.tensor_flops = (2 * BM * BN * BK / THREADS) as f64;
    load.trip.shared = (BM * BK / 2 / THREADS) as f64;
    load.trip.fresh = 1.0;
    Some(load)
}

fn tx_launches(k: &MetalMoeTx, step: &Step) -> Vec<Launch> {
    let s = k.shape;
    let tiles = max_pick_tiles(s.rows, s.count, BM);
    let shape = Shape::grid((s.n.div_ceil(BN), tiles), THREADS);
    let args = s.args(step);
    vec![Launch { args, shape }]
}

/// Grouped `MetalPickGroup` + Metal 4 `matmul2d` drafts for BF16 MoE prefill.
pub(crate) fn tensor_way(s: MoeTxShape, reads: &[Read]) -> Vec<Draft> {
    if s.count == 0
        || s.count > MAX_EXPERTS
        || s.rows < BM
        || s.rows < s.count
        || s.k < BK
        || s.n < 64
        || i32::try_from(BN.saturating_mul(s.k)).is_err()
    {
        return Vec::new();
    }
    let tiles = max_pick_tiles(s.rows, s.count, BM);
    let meta = 1 + 3 * tiles + s.rows;
    let group = MetalPickGroup {
        rows: s.rows,
        count: s.count,
        first: s.first,
        bm: BM,
    };
    let tx = MetalMoeTx { shape: s };
    vec![
        Draft::new(group, [reads[2]], meta).choice(1),
        Draft::new(tx, [reads[0], reads[1], Read::Draft(0)], s.rows * s.n).choice(1),
    ]
}
