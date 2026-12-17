//! Metal tile-streaming trellis matmul for decode and prefill.

use crate::trellis_picked_sk::{
    MetalReduce, MetalTurnIn, PickedTrellisMetal, bf16_flag, find_geglu, find_unscaled, io,
    split_k_picked, split_way, turn_in_reads, why_picked,
};
use crate::trellis_tensor::{
    TX_THREADS, dense_source, dense_tx_bm, mma_flops, pick_turn_draft, tensor_way, tx_in_bytes,
    tx_rows, tx_smem,
};
use tessera_graph::{Act, Order, Stage};
use tessera_kernel_registry::names;
use tessera_linear::Dense;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_linear::trellis_form::{elem, max_tiles};
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Coded, group_launch, group_load};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};
use tessera_mem::trellis::{MUL1_F16_BOOK, parse_form_half, parse_mix_half};

pub(crate) const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("trellis_metal.metal"),
    "\n",
    include_str!("trellis_metal_picked.metal")
);
pub(crate) const DEC_SMEM: usize = 4 * 128 * 2;
pub(crate) const LUT_SMEM: usize = 1024 * 2;
pub(crate) fn lut_smem(book: u32) -> usize {
    if matches!(book, 1 | 4) { LUT_SMEM } else { 0 }
}
const MAX_GROUP_EXPERTS: usize = 1024;
const GROUP_SMEM: usize = (2 * (MAX_GROUP_EXPERTS + 1) + 18) * 4;
const GRP_BM: usize = 4;
const GRP_SMEM: usize = 8 * BLOCK * 2 + GRP_BM * 4;
pub(crate) const GUESS: f64 = 2.0e-11;
pub(crate) const EPI_BIAS: u32 = 1;
const EPI_GELU: u32 = 2;
const EPI_GELU_TANH: u32 = 4;
tessera_kernel_registry::knob_table! {
    kernel "trellis_metal" as TrellisTune;
    splits, knob 1..=16, unset;
    split_max_rows = 8, knob 1..=8;
    split_goal = 80, knob 1..=1024;
    split_cap = 8, knob 1..=16;
    mid_rows = 16, knob 8..=64;
    pf32_max_rows = 32, knob 16..=2048;
    pf_tile_goal = 32, knob 1..=512;
    pf_split_goal = 64, knob 1..=512;
    pf_split_min_k = 512, knob 256..=8192;
    tx_min_rows = 9, knob 9..=65536;
    tx_tile_goal = 64, knob 1..=512;
    a8 = 0, knob 0..=1;
    a8_scale = 0, knob 0..=1;
    geglu = 1, knob 0..=1;
}

tessera_kernel_registry::knob_table! {
    kernel "picked_trellis_metal" as PickedTune;
    group_min_rows = 16, knob 1..=512;
    pf_min_rows = 64, knob 1..=2048;
    pf_density = 2, knob 1..=32;
    pf_bm32_per_expert = 16, knob 1..=1024;
    pf_bm64_per_expert = 32, knob 1..=1024;
    dec_splits, knob 1..=16, unset;
    dec_split_goal = 128, knob 1..=1024;
    dec_split_min_k = 1024, knob 256..=8192;
    dec_split_cap = 8, knob 1..=16;
}

fn split_k(tune: TrellisTune<'_>, m: usize, n: usize, k: usize) -> usize {
    let ibs = k / BLOCK;
    if ibs <= 1 {
        return 1;
    }
    if m <= tune.split_max_rows() {
        if let Some(s) = tune.splits() {
            return s.min(ibs);
        }
        let goal = tune.split_goal();
        let cap = tune.split_cap();
        return goal.div_ceil(n / BLOCK).clamp(1, cap).min(ibs);
    }
    // Prefill split-K when the tile grid underfills GPU cores.
    if k >= tune.pf_split_min_k() {
        let bm = tile_rows(
            m,
            n,
            tune.mid_rows(),
            tune.pf32_max_rows(),
            tune.pf_tile_goal(),
        );
        let base = (n / BLOCK) * m.div_ceil(bm);
        let goal = tune.pf_split_goal();
        if base > 0 && base < goal {
            let mut s = (goal / base).clamp(1, tune.split_cap()).min(ibs);
            while s > 1 && ibs.div_ceil(s) == ibs.div_ceil(s - 1) {
                s -= 1;
            }
            return s;
        }
    }
    1
}

pub(crate) fn fixed(entry: &'static str) -> Source {
    tessera_lower::Source::metal(SOURCE, entry)
}

fn tile_rows(m: usize, n: usize, mid_rows: usize, pf32_max_rows: usize, tile_goal: usize) -> usize {
    if m <= 8 {
        m
    } else if m <= mid_rows {
        16
    } else if m <= pf32_max_rows || (m > 64 && (n / BLOCK) * m.div_ceil(64) < tile_goal) {
        32
    } else {
        64
    }
}

macro_rules! dense_set {
    ($b:literal, $k:literal) => {
        names!(["tm_" $b "_" $k "_"] "d1" "d2" "d3" "d4" "d5" "d6" "d7" "d8" "pf16" "pf32" "pf64")
    };
}
macro_rules! dense_sets {
    ($(($book:literal, $b:literal: $($k2:literal $k:literal),+)),+ $(,)?) => {
        &[$($(($book, $k2, dense_set!($b, $k))),+),+]
    };
}
/// Compile-time entries as `(book, k2, [d1..d8, pf16, pf32, pf64])`.
const DENSE: &[(u32, u32, [&str; 11])] = dense_sets![
    (0, "mcg": 4 "k2", 6 "k3", 8 "k4"),
    (1, "mul1": 4 "k2", 6 "k3", 8 "k4"),
    (2, "pmcgx": 4 "k2", 6 "k3", 8 "k4"),
    (3, "pmul1xf16": 4 "k2", 5 "k2p5", 6 "k3", 8 "k4"),
];
const DENSE_GEN: [&str; 11] = dense_set!("gen", "any");
const DENSE_M1F: [&str; 11] = dense_set!("m1f", "any");

fn entry(t: &TrellisMetal) -> &'static str {
    let [m, n, _] = t.shape;
    let tier = if m <= 8 {
        m - 1
    } else {
        match tile_rows(m, n, t.mid_rows, t.pf32_max_rows, t.pf_tile_goal) {
            16 => 8,
            32 => 9,
            _ => 10,
        }
    };
    if t.book == MUL1_F16_BOOK {
        return DENSE_M1F[tier];
    }
    if tier == 10 && (t.epi != 0 || t.rot_out) {
        return DENSE_GEN[tier];
    }
    let set = DENSE
        .iter()
        .find(|&&(book, k2, _)| book == t.book && k2 == t.bits);
    set.map_or(DENSE_GEN, |s| s.2)[tier]
}

fn smem_bytes(
    m: usize,
    n: usize,
    book: u32,
    mid_rows: usize,
    pf32_max_rows: usize,
    tile_goal: usize,
) -> usize {
    if m <= 8 {
        m.min(4) * 128 * 4 + usize::from(book == 1 && m == 8) * 2048
    } else {
        let bm = tile_rows(m, n, mid_rows, pf32_max_rows, tile_goal);
        let xs_stride = if bm == 64 { 72 } else { 132 };
        (bm * xs_stride + 8 * 16 * 18) * 2
    }
}

fn metal_needs(t: &TrellisMetal) -> Needs {
    if t.tx > 0 {
        return Needs {
            tensor_ops: true,
            ..Needs::metal(TX_THREADS, tx_smem(t.a8))
        };
    }
    let [m, n, _] = t.shape;
    Needs {
        tile: m > 8,
        ..Needs::metal(
            THREADS,
            smem_bytes(m, n, t.book, t.mid_rows, t.pf32_max_rows, t.pf_tile_goal),
        )
    }
}

fn dense_name(t: &TrellisMetal) -> &'static str {
    let base = match (t.tx > 0, t.turned_in || t.turned_out) {
        _ if t.tx > 0 && t.a8 != 0 => "trellis_turned_a8",
        (true, true) => "trellis_turned_tx",
        (true, false) => "trellis_metal_tx",
        (false, true) => "trellis_turned",
        (false, false) => "trellis_metal",
    };
    t.form.suffixed(base)
}

/// Dense Metal trellis matmul for decode, MMA, and tensor-op prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = dense_name(self),
    sizes = [self.shape[0], self.shape[1], self.shape[2]],
    work = self.shape[0] * self.shape[1] * self.shape[2],
    guess = GUESS,
    accepts = dense_accepts,
    emits = form.name() == io(self.y_bf16),
    needs = metal_needs(self),
    order = Order::PerConfig,
    source = if self.tx > 0 {
        dense_source(self.book, self.tx, self.a8)
    } else {
        fixed(entry(self))
    },
    launches = launches,
    load = load,
    load_key = dense_load_key(self),
)]
struct TrellisMetal {
    shape: [usize; 3],
    splits: usize,
    mid_rows: usize,
    pf32_max_rows: usize,
    pf_tile_goal: usize,
    pf_split_goal: usize,
    bits: u32,
    book: u32,
    turned_in: bool,
    turned_out: bool,
    scale_out: bool,
    half_in: bool,
    rot_out: bool,
    x_bf16: bool,
    y_bf16: bool,
    bias_bf16: bool,
    tx: usize,
    /// Int8 activation mode of the tensor-op way, 0 when off.
    a8: u32,
    epi: u32,
    form: &'static dyn Stored,
}

fn dense_accepts(t: &TrellisMetal, input: usize, form: &dyn Stored) -> bool {
    let one = t.splits == 1;
    let bias_at = 2 + usize::from(t.turned_in || t.rot_out) + usize::from(t.scale_out && one);
    let bias = one && (t.epi & EPI_BIAS) != 0 && input == bias_at;
    match input {
        1 => form.name() == t.form.name(),
        _ => form.name() == io((input == 0 && t.x_bf16) || (bias && t.bias_bf16)),
    }
}

fn dense_load_key(t: &TrellisMetal) -> u64 {
    tessera_lower::load_key((
        t.shape,
        [t.splits, t.mid_rows, t.pf32_max_rows, t.pf_tile_goal, t.tx],
        [t.bits, t.book, t.epi, t.a8],
        [t.turned_in, t.turned_out, t.scale_out, t.half_in, t.rot_out],
        [t.x_bf16, t.y_bf16, t.bias_bf16],
        t.form.name(),
    ))
}

fn dense_bm(t: &TrellisMetal) -> usize {
    if t.tx > 0 {
        t.tx
    } else {
        tile_rows(
            t.shape[0],
            t.shape[1],
            t.mid_rows,
            t.pf32_max_rows,
            t.pf_tile_goal,
        )
    }
}

fn load(t: &TrellisMetal, _: usize) -> Option<Load> {
    let [m, n, k] = t.shape;
    let bm = dense_bm(t);
    let th = if t.tx > 0 { TX_THREADS } else { THREADS };
    let down = m.div_ceil(bm);
    let groups = (n / BLOCK) * t.splits * down;
    let x_bytes = if t.tx > 0 {
        tx_in_bytes(m, k, t.tx, t.a8)
    } else if m <= 8 || t.half_in || t.x_bf16 {
        2 * m * k
    } else {
        4 * m * k
    };
    let mut reads = vec![t.form.bytes(n * k) as f64, x_bytes as f64];
    if t.turned_in {
        reads.push((4 * k) as f64);
    }
    if t.rot_out {
        reads.push((4 * n) as f64);
    }
    if t.scale_out && t.splits == 1 {
        reads.push((4 * n) as f64);
    }
    if t.splits == 1 && (t.epi & EPI_BIAS) != 0 {
        reads.push((elem(t.bias_bf16) * n) as f64);
    }
    let out_elem = if t.rot_out || t.y_bf16 { 2 } else { 4 };
    let mut load = Load {
        threads: groups * th,
        group: th,
        trips: (k / BLOCK).div_ceil(t.splits) as f64,
        reads,
        written: (out_elem * t.splits * m * n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    if m > 8 {
        let flops = 2.0 * (down * bm * n * k) as f64 / (load.threads as f64 * load.trips);
        if t.tx > 0 {
            load.trip.tensor_flops = flops;
        } else {
            load.trip.bf16_flops = flops;
        }
    }
    Some(load)
}

fn launches(t: &TrellisMetal, step: &Step) -> Vec<Launch> {
    let [m, n, k] = t.shape;
    let shape = Shape::grid(
        ((n / BLOCK) * t.splits, m.div_ceil(dense_bm(t))),
        if t.tx > 0 { TX_THREADS } else { THREADS },
    );
    let mut next = 2;
    let mut take = |on| {
        if on {
            let a = step.read(next);
            next += 1;
            a
        } else {
            step.read(0)
        }
    };
    let suh = take(t.turned_in || t.rot_out);
    let svh = take(t.scale_out && t.splits == 1);
    let bias = take(t.splits == 1 && (t.epi & EPI_BIAS) != 0);
    let turned_mask = usize::from(t.turned_in)
        | (usize::from(t.turned_out && t.splits == 1) << 1)
        | (usize::from(t.scale_out && t.splits == 1) << 2)
        | (usize::from(t.half_in) << 3)
        | ((usize::from(t.splits == 1) * (t.epi as usize)) << 4)
        | (usize::from(t.rot_out) << 7)
        | (usize::from(t.x_bf16) << 8)
        | (usize::from(t.y_bf16 && t.splits == 1) << 9)
        | (usize::from(t.bias_bf16 && t.splits == 1) << 10);
    let mut args = vec![step.read(0), step.read(1), suh, svh, step.out()];
    args.extend([m, n, k, t.splits].map(Arg::count));
    args.extend([Arg::value(&t.bits), Arg::value(&t.book)]);
    args.extend([Arg::count(turned_mask), bias]);
    vec![Launch { args, shape }]
}

impl TrellisMetal {
    fn new(s: &MetalSite, tune: TrellisTune<'_>, splits: usize) -> Self {
        TrellisMetal {
            shape: s.shape,
            splits,
            mid_rows: tune.mid_rows(),
            pf32_max_rows: tune.pf32_max_rows(),
            pf_tile_goal: tune.pf_tile_goal(),
            pf_split_goal: tune.pf_split_goal(),
            bits: s.bits,
            book: s.book,
            turned_in: s.turn[0].is_some(),
            turned_out: s.turn[0].is_some(),
            scale_out: s.turn[1].is_some(),
            half_in: false,
            rot_out: false,
            x_bf16: s.x_bf16,
            y_bf16: s.y_bf16,
            bias_bf16: s.bias_bf16,
            tx: 0,
            a8: 0,
            epi: s.epi,
            form: s.form,
        }
    }

    /// The matmul that reads the output of `turn_in`.
    fn after_turn(self, half_in: bool) -> Self {
        TrellisMetal {
            turned_in: false,
            half_in,
            x_bf16: false,
            ..self
        }
    }

    /// The split-K partial product that `reduce` completes.
    fn partial(self, half_in: bool) -> Self {
        self.after_turn(half_in).partial_inline()
    }

    /// Split-K partial product keeping inline input transform.
    fn partial_inline(self) -> Self {
        TrellisMetal {
            turned_out: false,
            scale_out: false,
            y_bf16: false,
            bias_bf16: false,
            epi: 0,
            ..self
        }
    }

    fn turn_in(&self, swiz: bool, pad: usize, geglu: Option<[bool; 2]>) -> MetalTurnIn {
        MetalTurnIn {
            shape: [self.shape[0], self.shape[2]],
            turned: self.turned_in,
            swiz,
            pad,
            x_bf16: geglu.map_or(self.x_bf16, |g| g[0]),
            up_bf16: geglu.map(|g| g[1]),
        }
    }

    fn reduce(&self) -> MetalReduce {
        MetalReduce {
            shape: [self.shape[0], self.shape[1]],
            splits: self.splits,
            goal: self.pf_split_goal,
            turned: self.turned_out,
            scaled: self.scale_out,
            epi: self.epi,
            y_bf16: self.y_bf16,
            bias_bf16: self.bias_bf16,
        }
    }
}

fn build_drafts(
    t: TrellisMetal,
    tx_bm: usize,
    [x, w]: [T; 2],
    [suh, svh]: [Option<T>; 2],
    bias: Option<T>,
    geglu: Option<([T; 2], [bool; 2])>,
) -> Vec<Draft> {
    let [m, n, k] = t.shape;
    let splits = t.splits;
    let (plain_reads, in_reads, g_flags) = turn_in_reads(x, suh, geglu.filter(|_| m > t.mid_rows));
    let tail: Vec<Read> = [svh, bias].into_iter().flatten().map(Read::Node).collect();
    let m_reads: Vec<Read> = [Read::Draft(0), Read::Node(w)]
        .into_iter()
        .chain(tail.iter().copied())
        .collect();
    let mut out = if m <= 8 || m > t.mid_rows {
        let swiz = m <= 8;
        let d0 = Draft::new(t.turn_in(swiz, 0, g_flags), in_reads.clone(), (m * k) / 2);
        if splits > 1 {
            let r_reads = std::iter::once(Read::Draft(1)).chain(tail);
            vec![
                d0,
                Draft::new(
                    t.partial(!swiz),
                    [Read::Draft(0), Read::Node(w)],
                    splits * m * n,
                ),
                Draft::new(t.reduce(), r_reads, m * n),
            ]
        } else {
            vec![d0, Draft::new(t.after_turn(!swiz), m_reads.clone(), m * n)]
        }
    } else if splits > 1 {
        let p_reads = [Some(x), Some(w), suh]
            .into_iter()
            .flatten()
            .map(Read::Node);
        let r_reads = std::iter::once(Read::Draft(0)).chain(tail);
        vec![
            Draft::new(t.partial_inline(), p_reads, splits * m * n),
            Draft::new(t.reduce(), r_reads, m * n),
        ]
    } else {
        let reads = [Some(x), Some(w), suh, svh, bias]
            .into_iter()
            .flatten()
            .map(Read::Node);
        vec![Draft::new(t, reads, m * n)]
    };
    if t.epi == 0 && !t.y_bf16 && tx_bm > 0 && i32::try_from(tx_bm * k).is_ok() {
        let tx_mm = TrellisMetal {
            tx: tx_bm,
            splits: 1,
            ..t.after_turn(true)
        };
        let (tx_in, tx_fl) = if t.a8 != 0 {
            (plain_reads, None)
        } else {
            (in_reads, g_flags)
        };
        out.push(tx_rows(t.turn_in(false, tx_bm, tx_fl), tx_in, t.a8));
        out.push(Draft::new(tx_mm, m_reads, m * n).choice(1));
    }
    out
}

fn dense_drafts(tree: &Tree, s: MetalSite) -> Vec<Draft> {
    if let Some(chained) = try_chain_metal(tree, s) {
        return chained;
    }
    let [m, n, k] = s.shape;
    let tune = TrellisTune::at(&tree.knobs, tessera_lower::plan_target(tree, m));
    // The int8 prep reads f32 rows.
    let turned = s.turn[0].is_some() && !s.x_bf16;
    let on = [tune.a8(), tune.a8_scale()];
    let a8 = tessera_metal_trellis_a8::mode(on, [s.bits, s.book], turned, k);
    let tx_bm = dense_tx_bm(m, n, tune, a8);
    let kernel = TrellisMetal {
        a8,
        ..TrellisMetal::new(&s, tune, split_k(tune, m, n, k))
    };
    let geglu = (tune.geglu() != 0)
        .then(|| find_geglu(tree, s.xw[0]))
        .flatten();
    build_drafts(kernel, tx_bm, s.xw, s.turn, s.bias, geglu)
}

#[derive(Clone, Copy)]
pub(crate) struct MetalSite {
    pub(crate) shape: [usize; 3],
    pub(crate) bits: u32,
    pub(crate) book: u32,
    pub(crate) form: &'static dyn Stored,
    pub(crate) xw: [T; 2],
    pub(crate) turn: [Option<T>; 2],
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    pub(crate) bias_bf16: bool,
    pub(crate) epi: u32,
    pub(crate) bias: Option<T>,
}

/// Chains two prefill trellis matmuls via rotated half4 handoff.
fn try_chain_metal(tree: &Tree, d: MetalSite) -> Option<Vec<Draft>> {
    let ([m, n, k], d_suh) = (d.shape, d.turn[0]?);
    let [x, w] = d.xw;
    let tune = TrellisTune::at(&tree.knobs, tessera_lower::plan_target(tree, m));
    if m <= tune.mid_rows() || tree.root(x) {
        return None;
    }
    let p = find_site(tree, x)?.ok()?;
    if p.shape[0] != m || p.shape[1] != k || p.shape[0] <= tune.mid_rows() {
        return None;
    }
    let splits = split_k(tune, m, n, k);
    let [p_suh, p_svh] = p.turn;
    let first = TrellisMetal::new(&p, tune, 1);
    let d0 = Draft::new(
        first.turn_in(false, 0, None),
        [Some(p.xw[0]), p_suh].into_iter().flatten().map(Read::Node),
        (p.shape[0] * p.shape[2]) / 2,
    );
    let k1 = TrellisMetal {
        rot_out: true,
        y_bf16: false,
        ..first.after_turn(true)
    };
    let r1: Vec<Read> = [Read::Draft(0), Read::Node(p.xw[1]), Read::Node(d_suh)]
        .into_iter()
        .chain([p_svh, p.bias].into_iter().flatten().map(Read::Node))
        .collect();
    let d1 = Draft::new(k1, r1, (m * k) / 2);
    let tail = [d.turn[1], d.bias].into_iter().flatten().map(Read::Node);
    let second = TrellisMetal::new(&d, tune, splits);
    if splits > 1 {
        let d2 = Draft::new(
            second.partial(true),
            [Read::Draft(1), Read::Node(w)],
            splits * m * n,
        );
        let r_reads: Vec<Read> = std::iter::once(Read::Draft(2)).chain(tail).collect();
        return Some(vec![
            d0,
            d1,
            d2,
            Draft::new(second.reduce(), r_reads, m * n),
        ]);
    }
    let r2: Vec<Read> = [Read::Draft(1), Read::Node(w)]
        .into_iter()
        .chain(tail)
        .collect();
    Some(vec![d0, d1, Draft::new(second.after_turn(true), r2, m * n)])
}

fn find_base(
    tree: &Tree,
    at: T,
    epi: u32,
    bias: Option<(T, bool)>,
    out_bf16: Option<bool>,
) -> Option<Result<MetalSite, String>> {
    if let Some(res) = Dense::find_half(tree, at, BLOCK, true) {
        return Some(res.map(|d| {
            let (bias_t, bias_bf16) = bias.map_or((None, false), |(t, b)| (Some(t), b));
            MetalSite {
                shape: [d.m, d.n, d.k],
                bits: d.k2,
                book: d.book,
                form: d.form,
                xw: [d.x, d.w],
                turn: d.turn.map_or([None, None], |[u, v]| [Some(u), Some(v)]),
                x_bf16: d.x_bf16,
                y_bf16: out_bf16.unwrap_or(d.y_bf16),
                bias_bf16,
                epi,
                bias: bias_t,
            }
        }));
    }
    find_unscaled(tree, at, epi, bias, out_bf16)
}

fn find_add(tree: &Tree, add: T, act: u32, out_bf16: bool) -> Option<MetalSite> {
    let node = tree.node(add);
    if node.term != Term::Stage(Stage::Add) || bf16_flag(node.form.name()).is_none() {
        return None;
    }
    let (&a, &b) = (node.args.first()?, node.args.get(1)?);
    let n = *node.shape.last()?;
    for (mm, bias) in [(a, b), (b, a)] {
        let bn = tree.node(bias);
        let Some(b_bf16) = bf16_flag(bn.form.name()) else {
            continue;
        };
        let ok = mm != bias
            && !tree.root(mm)
            && tree.node(mm).shape == node.shape
            && bn.shape != node.shape
            && tree.elements(bias) == n
            && bn.shape.last() == Some(&n);
        if ok
            && let Some(Ok(s)) = find_base(
                tree,
                mm,
                act | EPI_BIAS,
                Some((bias, b_bf16)),
                Some(out_bf16),
            )
        {
            return Some(s);
        }
    }
    None
}

fn find_epi(tree: &Tree, at: T) -> Option<MetalSite> {
    let node = tree.node(at);
    let out_bf16 = bf16_flag(node.form.name())?;
    let bits = match node.term {
        Term::Stage(Stage::Act(Act::Gelu)) => EPI_GELU,
        Term::Stage(Stage::Act(Act::GeluTanh)) => EPI_GELU_TANH,
        Term::Stage(Stage::Add) => return find_add(tree, at, 0, out_bf16),
        _ => return None,
    };
    let inner = *node.args.first()?;
    if tree.root(inner) {
        return None;
    }
    find_add(tree, inner, bits, out_bf16)
        .or_else(|| find_base(tree, inner, bits, None, Some(out_bf16))?.ok())
}

fn find_site(tree: &Tree, at: T) -> Option<Result<MetalSite, String>> {
    find_base(tree, at, 0, None, None).or_else(|| find_epi(tree, at).map(Ok))
}

fn eval_metal(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    find_site(tree, at).map(|r| r.map(|s| dense_drafts(tree, s)))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    eval_metal(tree, at)?.ok()
}

fn why(tree: &Tree, at: T) -> Option<String> {
    eval_metal(tree, at)?.err()
}

tessera_lower::rule!("trellis_metal", propose, why = why, lacks = LACKS);

/// Groups routed row indices by expert into work tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_group",
    sizes = [self.rows, self.count, self.bm],
    work = self.rows + self.count,
    guess = GUESS,
    accepts = form.name() == "u32",
    emits = crate::f32_only,
    needs = Needs::metal(THREADS, GROUP_SMEM),
    order = Order::PerConfig,
    source = fixed("tm_pick_group"),
    launches = pick_group_launches,
    load = pick_group_load,
)]
pub(crate) struct MetalPickGroup {
    pub(crate) rows: usize,
    pub(crate) count: usize,
    pub(crate) first: usize,
    pub(crate) bm: usize,
}

fn pick_group_load(g: &MetalPickGroup, _: usize) -> Option<Load> {
    let tiles = max_tiles(g.rows, g.count, g.bm);
    Some(group_load(g.rows, tiles, THREADS, GROUP_SMEM))
}

fn pick_group_launches(g: &MetalPickGroup, step: &Step) -> Vec<Launch> {
    group_launch(step, [g.rows, g.count, g.first, g.bm], THREADS)
}

/// Grouping draft over the routed ids at `ids`.
pub(crate) fn group_draft(rows: usize, count: usize, first: usize, bm: usize, ids: Read) -> Draft {
    let group = MetalPickGroup {
        rows,
        count,
        first,
        bm,
    };
    Draft::new(group, [ids], 1 + 3 * max_tiles(rows, count, bm) + rows)
}

/// Grouped decode (`bm = 4`) and MMA prefill on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(picked_grouped_name(self)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = picked_pf_accepts,
    emits = crate::f32_only,
    needs = picked_pf_needs(self),
    order = Order::PerConfig,
    source = fixed(picked_pf_entry(self)),
    launches = picked_pf_launches,
    load = picked_pf_load,
)]
struct PickedTrellisPfMetal {
    site: Coded,
    bits: u32,
    book: u32,
    bm: usize,
    turned_at: Option<usize>,
}

fn picked_grouped_name(p: &PickedTrellisPfMetal) -> &'static str {
    match (p.bm == GRP_BM, p.site.turned) {
        (true, true) => "picked_metal_grp_t",
        (true, false) => "picked_metal_grp",
        (false, true) => "picked_metal_pf_t",
        (false, false) => "picked_metal_pf",
    }
}

/// Grouped picked inputs: ids and `turned_at` rows are f32.
pub(crate) fn grouped_accepts(
    site: &Coded,
    turned_at: Option<usize>,
    input: usize,
    form: &dyn Stored,
) -> bool {
    match input {
        2 => form.name() == "f32",
        i if Some(i) == turned_at => form.name() == "f32",
        _ => site.accepts(input, form),
    }
}

fn picked_pf_accepts(p: &PickedTrellisPfMetal, input: usize, form: &dyn Stored) -> bool {
    grouped_accepts(&p.site, p.turned_at, input, form)
}

fn picked_pf_entry(p: &PickedTrellisPfMetal) -> &'static str {
    const ROWS: [[&str; 5]; 4] = [
        book_row!("pickgrp"),
        book_row!("pickmix_pf16"),
        book_row!("pickmix_pf32"),
        book_row!("pickmix_pf64"),
    ];
    let tier = match p.bm {
        GRP_BM => 0,
        16 => 1,
        64 => 3,
        _ => 2,
    };
    if p.site.turned {
        return ROWS[tier][p.book as usize];
    }
    match p.bm {
        GRP_BM => "tm_pickgrp_gen",
        16 => "tm_pick_pf16_gen",
        _ => "tm_pick_pf32_gen",
    }
}

fn picked_pf_smem(p: &PickedTrellisPfMetal) -> usize {
    let lut = usize::from(p.site.turned) * lut_smem(p.book);
    if p.bm == GRP_BM {
        GRP_SMEM + lut
    } else if p.site.turned {
        (p.bm * 136 + 8 * 16 * 20) * 2 + p.bm * 4 + lut
    } else {
        (p.bm * 132 + 8 * 16 * 20) * 4 + p.bm * 4
    }
}

fn picked_pf_needs(p: &PickedTrellisPfMetal) -> Needs {
    Needs {
        tile: p.bm != GRP_BM,
        ..Needs::metal(THREADS, picked_pf_smem(p))
    }
}

/// Grouped picked load over tiles of `bm` rows, without flops.
pub(crate) fn grouped_load(s: &Coded, bm: usize, turned_x: bool) -> Load {
    let tiles = max_tiles(s.rows, s.count, bm);
    let active = if bm == GRP_BM {
        let c = s.count.max(1) as f64;
        (c * (1.0 - (1.0 - 1.0 / c).powi(s.rows as i32)))
            .ceil()
            .max(1.0) as usize
    } else {
        s.count * s.rows.div_ceil(s.count.max(1)).div_ceil(bm)
    };
    let groups = (s.n / BLOCK) * tiles;
    let out = s.rows * s.n;
    let x_bytes = if turned_x {
        2 * tiles * bm * s.k
    } else {
        4 * (s.rows / s.repeat) * s.k
    };
    let mut reads = vec![
        s.form.bytes(active * s.n * s.k) as f64,
        x_bytes as f64,
        (4 * (1 + 3 * tiles + s.rows)) as f64,
    ];
    if s.turned {
        if !turned_x {
            reads.push((4 * active * s.k) as f64);
        }
        reads.push((4 * active * s.n) as f64);
    }
    match s.post {
        1 => reads.push((4 * s.n) as f64),
        2 | 4 | 7 => reads.push((4 * out) as f64),
        _ => {}
    }
    Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK) as f64,
        reads,
        written: (4 * out) as f64,
        flight: if bm == GRP_BM { 512.0 } else { 1024.0 },
        ..Load::default()
    }
}

fn picked_pf_load(p: &PickedTrellisPfMetal, _: usize) -> Option<Load> {
    let mut load = grouped_load(&p.site, p.bm, p.turned_at.is_some());
    // Last tile rounds rows to 8 (16 for pf64).
    let step = match (p.site.turned, p.bm) {
        (true, 64) => 16,
        (true, _) => 8,
        (false, bm) => bm,
    };
    let flops = mma_flops(&p.site, p.bm, step, &load);
    match (p.bm == GRP_BM, p.site.turned) {
        (true, _) => {}
        (false, true) => load.trip.bf16_flops = flops,
        (false, false) => load.trip.tile_flops = flops,
    }
    Some(load)
}

fn picked_pf_launches(p: &PickedTrellisPfMetal, step: &Step) -> Vec<Launch> {
    let tiles = max_tiles(p.site.rows, p.site.count, p.bm);
    let nblk = p.site.n / BLOCK;
    let (across, down) = if p.bm == GRP_BM || p.bm == 64 {
        (tiles, nblk)
    } else {
        (nblk, tiles)
    };
    let shape = Shape::grid((across, down), THREADS);
    let mut args = p.site.args(step, p.bits, p.book);
    if p.bm != GRP_BM {
        args.push(Arg::value(&p.site.cap));
    }
    if let Some(at) = p.turned_at {
        args.push(step.read(at));
    }
    vec![Launch { args, shape }]
}

/// Matches rotated or plain picked trellis matmuls of either kind.
fn propose_picked(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    if site.any_bf16() || site.post > 7 {
        return None;
    }
    let capped = matches!(site.post, 3 | 4 | 6 | 7);
    let name = site.form.name();
    let mixed = parse_mix_half(name).map(|book| (0, book));
    let (bits, book) = parse_form_half(name)
        .filter(|&(_, b)| b != MUL1_F16_BOOK)
        .or(mixed)?;
    let tune = PickedTune::at(&tree.knobs, tessera_lower::plan_target(tree, site.rows));
    if site.count <= MAX_GROUP_EXPERTS && site.rows >= tune.group_min_rows() {
        let per = |n: usize| site.count.saturating_mul(n);
        let prefill = site.rows >= tune.pf_min_rows() && site.rows >= per(tune.pf_density());
        if capped && !prefill {
            return None;
        }
        let fast_pf = prefill && site.turned;
        let bm = if !prefill {
            GRP_BM
        } else if fast_pf && site.rows > per(tune.pf_bm64_per_expert()) {
            64
        } else if site.rows > per(tune.pf_bm32_per_expert()) {
            32
        } else {
            16
        };
        let mut grouped_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
        let node_reads = grouped_reads.clone();
        grouped_reads[2] = Read::Draft(0);
        let group = group_draft(site.rows, site.count, site.first, bm, node_reads[2]);
        let mut drafts = vec![group];
        let turned_at = fast_pf.then(|| {
            drafts.push(pick_turn_draft(site, &node_reads, bm));
            grouped_reads.push(Read::Draft(1));
            grouped_reads.len() - 1
        });
        let grouped = PickedTrellisPfMetal {
            site,
            bits,
            book,
            bm,
            turned_at,
        };
        drafts.push(Draft::new(grouped, grouped_reads, site.rows * site.n));
        if fast_pf {
            drafts.extend(tensor_way(site, &node_reads, (bits, book)));
        }
        return Some(drafts);
    }
    if site.turned {
        let splits = split_k_picked(tune, site.rows, site.n, site.k);
        if splits > 1 {
            return Some(split_way(site, &reads, (bits, book), splits));
        }
    }
    if capped {
        return None;
    }
    let kernel = PickedTrellisMetal { site, bits, book };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

tessera_lower::rule!(
    "picked_trellis_metal",
    propose_picked,
    why = why_picked,
    lacks = LACKS
);
