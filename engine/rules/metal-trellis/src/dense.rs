//! Dense Metal trellis matmul rule and its helper kernels.

use crate::site::{MetalSite, find_geglu, find_site, io, turn_in_reads};
use crate::trellis_metal::{EPI_BIAS, EPI_GELU_TANH, EPI_MUL, GUESS, LACKS, fixed};
use crate::trellis_tensor::{TX_THREADS, dense_source, dense_tx_bm, tx_in_bytes, tx_rows, tx_smem};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_linear::trellis_form::elem;
use tessera_lower::form::Load as Stored;
use tessera_lower::names;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree};
use tessera_mem::trellis::MUL1_F16_BOOK;

tessera_lower::knob_table! {
    kernel "trellis_metal" as TrellisTune;
    splits, knob 1..=16, unset;
    split_max_rows = 8, knob 1..=8;
    split_goal = 320, knob 1..=1024;
    split_cap = 12, knob 1..=16;
    split_min_blocks = 3, knob 1..=16;
    inline_in = 1, knob 0..=1;
    mid_rows = 16, knob 8..=64;
    pf32_max_rows = 32, knob 16..=2048;
    pf_tile_goal = 32, knob 1..=512;
    pf_split_goal = 64, knob 1..=512;
    pf_split_min_k = 512, knob 256..=8192;
    tx_min_rows = 9, knob 9..=65536;
    tx_tile_goal = 64, knob 1..=512;
    tx_split_goal = 1, knob 1..=1024;
    tx_split_goal = 320, chip "applegpu_g17d";
    tx_split_max_rows = 32, knob 1..=256;
    tx_split_min_blocks = 2, knob 1..=16;
    a8_scale = 0, knob 0..=1;
    geglu = 1, knob 0..=1;
    geglu_chain_tgs = 1024, knob 1..=8192;
}

fn trim_splits(ibs: usize, mut s: usize) -> usize {
    while s > 1 && ibs.div_ceil(s) == ibs.div_ceil(s - 1) {
        s -= 1;
    }
    s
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
        let cap = tune.split_cap().min((ibs / tune.split_min_blocks()).max(1));
        let s = goal.div_ceil(n / BLOCK).clamp(1, cap).min(ibs);
        return trim_splits(ibs, s);
    }
    // Prefill split-K when the tile grid underfills GPU cores.
    if m > 8 && k >= tune.pf_split_min_k() {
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
            let s = (goal / base).clamp(1, tune.split_cap()).min(ibs);
            return trim_splits(ibs, s);
        }
    }
    1
}

fn tx_split_k(tune: TrellisTune<'_>, m: usize, n: usize, k: usize, bm: usize) -> usize {
    let ibs = k / BLOCK;
    if bm == 0 || ibs <= 1 || m > tune.tx_split_max_rows() || k < tune.pf_split_min_k() {
        return 1;
    }
    let base = (n / BLOCK) * m.div_ceil(bm);
    let goal = tune.tx_split_goal();
    if base == 0 || base >= goal {
        return 1;
    }
    let cap = tune
        .split_cap()
        .min((ibs / tune.tx_split_min_blocks()).max(1));
    let s = goal.div_ceil(base).clamp(1, cap).min(ibs);
    trim_splits(ibs, s)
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
    (5, "m1f": 12 "k6"),
];
const DENSE_GEN: [&str; 11] = dense_set!("gen", "any");
const DENSE_M1F: [&str; 11] = dense_set!("m1f", "any");

fn uses_inline(t: &TrellisMetal) -> bool {
    t.shape[0] <= 8
        && t.inline_in
        && DENSE
            .iter()
            .any(|&(book, k2, _)| book == t.book && k2 == t.bits)
}

fn entry(t: &TrellisMetal) -> &'static str {
    let [m, n, _] = t.shape;
    let any = if t.book == MUL1_F16_BOOK {
        DENSE_M1F
    } else {
        DENSE_GEN
    };
    let tier = if m <= 8 {
        m - 1
    } else {
        match tile_rows(m, n, t.mid_rows, t.pf32_max_rows, t.pf_tile_goal) {
            16 => 8,
            32 => 9,
            _ => 10,
        }
    };
    if m <= 8 && !t.inline_in {
        return any[tier];
    }
    if tier == 10 && (t.epi != 0 || t.rot_out) {
        if t.book == 3
            && t.bits == 8
            && t.rot_out
            && t.splits == 1
            && t.epi == (EPI_GELU_TANH | EPI_MUL)
        {
            return "tm_pmul1xf16_k4_pf64_geglu";
        }
        return any[tier];
    }
    DENSE
        .iter()
        .find(|&&(book, k2, _)| book == t.book && k2 == t.bits)
        .map_or(any, |s| s.2)[tier]
}

fn smem_bytes(
    m: usize,
    n: usize,
    book: u32,
    mid_rows: usize,
    pf32_max_rows: usize,
    tile_goal: usize,
    inline_in: bool,
) -> usize {
    if m <= 8 {
        let base = if inline_in { 4 } else { m.min(4) } * 128 * 4;
        base + usize::from(book == 1 && m == 8) * 2048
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
            smem_bytes(
                m,
                n,
                t.book,
                t.mid_rows,
                t.pf32_max_rows,
                t.pf_tile_goal,
                uses_inline(t),
            ),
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
        dense_source(self.book, self.bits, self.tx, self.a8)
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
    inline_in: bool,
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
    let bias = one && (t.epi & (EPI_BIAS | EPI_MUL)) != 0 && input == bias_at;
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
        [
            t.turned_in,
            t.turned_out,
            t.scale_out,
            t.half_in,
            t.inline_in,
            t.rot_out,
        ],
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
    } else if t.half_in || t.x_bf16 || (m <= 8 && !uses_inline(t)) {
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
    if t.splits == 1 && (t.epi & (EPI_BIAS | EPI_MUL)) != 0 {
        let count = if (t.epi & EPI_MUL) != 0 { m * n } else { n };
        reads.push((elem(t.bias_bf16) * count) as f64);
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
    let bias = take(t.splits == 1 && (t.epi & (EPI_BIAS | EPI_MUL)) != 0);
    let turned_mask = usize::from(t.turned_in)
        | (usize::from(t.turned_out && t.splits == 1) << 1)
        | (usize::from(t.scale_out && t.splits == 1) << 2)
        | (usize::from(t.half_in) << 3)
        | ((usize::from(t.splits == 1) * ((t.epi & 7) as usize)) << 4)
        | (usize::from(t.rot_out) << 7)
        | (usize::from(t.x_bf16) << 8)
        | (usize::from(t.y_bf16 && t.splits == 1) << 9)
        | (usize::from(t.bias_bf16 && t.splits == 1) << 10)
        | (usize::from(t.splits == 1 && (t.epi & EPI_MUL) != 0) << 11);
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
            inline_in: tune.inline_in() != 0,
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
    tx_plan: (usize, usize, usize),
    [x, w]: [T; 2],
    [suh, svh]: [Option<T>; 2],
    bias: Option<T>,
    geglu: Option<([T; 2], [bool; 2])>,
) -> Vec<Draft> {
    let [m, n, k] = t.shape;
    let (tx_bm, tx_splits, tx_goal) = tx_plan;
    let splits = t.splits;
    let (plain_reads, in_reads, g_flags) = turn_in_reads(x, suh, geglu.filter(|_| m > t.mid_rows));
    let tail: Vec<Read> = [svh, bias].into_iter().flatten().map(Read::Node).collect();
    let m_reads: Vec<Read> = [Read::Draft(0), Read::Node(w)]
        .into_iter()
        .chain(tail.iter().copied())
        .collect();
    let mut out = if (m <= 8 && !uses_inline(&t)) || m > t.mid_rows {
        let swiz = m <= 8;
        let d0 = Draft::new(t.turn_in(swiz, 0, g_flags), in_reads.clone(), (m * k) / 2);
        if splits > 1 {
            let r_reads = std::iter::once(Read::Draft(1)).chain(tail.iter().copied());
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
        let r_reads = std::iter::once(Read::Draft(0)).chain(tail.iter().copied());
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
        let (tx_in, tx_fl) = if t.a8 != 0 {
            (plain_reads, None)
        } else {
            (in_reads, g_flags)
        };
        out.push(tx_rows(t.turn_in(false, tx_bm, tx_fl), tx_in, t.a8));
        if tx_splits > 1 && t.a8 == 0 {
            let tx_mm = TrellisMetal {
                tx: tx_bm,
                splits: tx_splits,
                ..t.partial(true)
            };
            let tx_red = TrellisMetal {
                splits: tx_splits,
                pf_split_goal: tx_goal,
                ..t
            }
            .reduce();
            let r_reads = std::iter::once(Read::Draft(1)).chain(tail);
            out.push(
                Draft::new(tx_mm, [Read::Draft(0), Read::Node(w)], tx_splits * m * n).choice(1),
            );
            out.push(Draft::new(tx_red, r_reads, m * n).choice(1));
        } else {
            let tx_mm = TrellisMetal {
                tx: tx_bm,
                splits: 1,
                ..t.after_turn(true)
            };
            out.push(Draft::new(tx_mm, m_reads, m * n).choice(1));
        }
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
    let on = [
        usize::from(tree.act_dtypes.dense == tessera_lower::form::ActDtype::Int8),
        tune.a8_scale(),
    ];
    let a8 = tessera_metal_trellis_a8::mode(on, [s.bits, s.book], turned, k);
    let tx_bm = dense_tx_bm(m, n, tune, a8);
    let tx_splits = if a8 == 0 {
        tx_split_k(tune, m, n, k, tx_bm)
    } else {
        1
    };
    let kernel = TrellisMetal {
        a8,
        ..TrellisMetal::new(&s, tune, split_k(tune, m, n, k))
    };
    let geglu = (tune.geglu() != 0)
        .then(|| find_geglu(tree, s.xw[0]))
        .flatten();
    build_drafts(
        kernel,
        (tx_bm, tx_splits, tune.tx_split_goal()),
        s.xw,
        s.turn,
        s.bias,
        geglu,
    )
}

/// Chains two prefill trellis matmuls via rotated half4 handoff.
fn try_chain_metal(tree: &Tree, d: MetalSite) -> Option<Vec<Draft>> {
    let ([m, n, k], d_suh) = (d.shape, d.turn[0]?);
    let [x, w] = d.xw;
    let tune = TrellisTune::at(&tree.knobs, tessera_lower::plan_target(tree, m));
    if m <= tune.mid_rows() || tree.root(x) {
        return None;
    }
    let (p_node, mul) = if tune.geglu() != 0
        && let Some(([gate, up], [_, up_bf16])) = find_geglu(tree, x)
    {
        (gate, Some((up, up_bf16)))
    } else {
        (x, None)
    };
    if tree.root(p_node) || tree.compute_at(p_node) != tree.compute_at(x) {
        return None;
    }
    let p = find_site(tree, p_node)?.ok()?;
    if p.shape[0] != m || p.shape[1] != k || p.shape[0] <= tune.mid_rows() {
        return None;
    }
    if let Some((up, _)) = mul {
        let p_tgs = (p.shape[1] / BLOCK) * p.shape[0].div_ceil(64);
        let sibling = find_site(tree, up)
            .and_then(Result::ok)
            .is_some_and(|u| u.xw[0] == p.xw[0]);
        if p.epi != 0
            || p.bias.is_some()
            || split_k(tune, p.shape[0], p.shape[1], p.shape[2]) > 1
            || (sibling && p_tgs < tune.geglu_chain_tgs())
        {
            return None;
        }
    }
    let splits = split_k(tune, m, n, k);
    let [p_suh, p_svh] = p.turn;
    let first = TrellisMetal::new(&p, tune, 1);
    let d0 = Draft::new(
        first.turn_in(false, 0, None),
        [Some(p.xw[0]), p_suh].into_iter().flatten().map(Read::Node),
        (p.shape[0] * p.shape[2]) / 2,
    );
    let (extra, extra_epi, extra_bf16) = match mul {
        Some((up, up_bf16)) => (Some(up), EPI_GELU_TANH | EPI_MUL, up_bf16),
        None => (p.bias, p.epi, p.bias_bf16),
    };
    let k1 = TrellisMetal {
        rot_out: true,
        y_bf16: false,
        epi: extra_epi,
        bias_bf16: extra_bf16,
        ..first.after_turn(true)
    };
    let r1: Vec<Read> = [Read::Draft(0), Read::Node(p.xw[1]), Read::Node(d_suh)]
        .into_iter()
        .chain([p_svh, extra].into_iter().flatten().map(Read::Node))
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

/// Deterministic split-K reduction, output rotation, and epilogue on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_reduce",
    sizes = [self.shape[0], self.shape[1], self.splits],
    work = self.shape[0] * self.shape[1] * self.splits,
    guess = GUESS,
    accepts = reduce_accepts,
    emits = form.name() == io(self.y_bf16),
    needs = Needs::metal(reduce_tile(self.shape[0], self.shape[1], self.goal).1, 0),
    order = Order::PerConfig,
    source = fixed("tm_reduce"),
    launches = reduce_launches,
    load = reduce_load,
    load_key = tessera_lower::load_key((
        self.shape, self.splits, self.goal, self.turned, self.scaled, self.epi, self.y_bf16,
        self.bias_bf16,
    )),
)]
pub(crate) struct MetalReduce {
    pub(crate) shape: [usize; 2],
    pub(crate) splits: usize,
    pub(crate) goal: usize,
    pub(crate) turned: bool,
    pub(crate) scaled: bool,
    pub(crate) epi: u32,
    pub(crate) y_bf16: bool,
    pub(crate) bias_bf16: bool,
}

fn reduce_tile(m: usize, n: usize, goal: usize) -> (usize, usize) {
    let down_want = goal.div_ceil((n / BLOCK).max(1)).max(1);
    let rpt = (m / down_want).clamp(1, 64);
    (rpt, rpt.min(8) * 32)
}

fn reduce_accepts(r: &MetalReduce, input: usize, form: &dyn Stored) -> bool {
    let bias = (r.epi & EPI_BIAS) != 0 && input == 1 + usize::from(r.scaled);
    form.name() == io(bias && r.bias_bf16)
}

fn reduce_load(r: &MetalReduce, _: usize) -> Option<Load> {
    let [m, n] = r.shape;
    let (rpt, th) = reduce_tile(m, n, r.goal);
    let mut reads = vec![(4 * r.splits * m * n) as f64];
    if r.scaled {
        reads.push((4 * n) as f64);
    }
    if (r.epi & EPI_BIAS) != 0 {
        reads.push((elem(r.bias_bf16) * n) as f64);
    }
    Some(Load {
        threads: (n / BLOCK) * m.div_ceil(rpt) * th,
        group: th,
        trips: r.splits as f64,
        reads,
        written: (elem(r.y_bf16) * m * n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn reduce_launches(r: &MetalReduce, step: &Step) -> Vec<Launch> {
    let [m, n] = r.shape;
    let (rpt, threads) = reduce_tile(m, n, r.goal);
    let svh = if r.scaled { step.read(1) } else { step.read(0) };
    let bias = if (r.epi & EPI_BIAS) != 0 {
        step.read(1 + usize::from(r.scaled))
    } else {
        step.read(0)
    };
    let mask = usize::from(r.turned)
        | (usize::from(r.scaled) << 1)
        | ((r.epi as usize) << 2)
        | (usize::from(r.y_bf16) << 5)
        | (usize::from(r.bias_bf16) << 6)
        | (rpt << 8);
    let mut args = vec![step.read(0), svh, step.out()];
    args.extend([m, n, r.splits, mask].map(Arg::count));
    args.push(bias);
    let shape = Shape::grid((n / BLOCK, m.div_ceil(rpt)), threads);
    vec![Launch { args, shape }]
}

/// Hoisted half4 input transform for decode and prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = turn_in_label(self).0,
    sizes = [self.shape[0], self.shape[1]],
    work = self.shape[0] * self.shape[1],
    guess = GUESS,
    accepts = turn_in_accepts(self, input, form),
    emits = tessera_linear::f32_only,
    needs = Needs::metal(turn_in_threads(self.shape[0], self.swiz), 0),
    order = Order::PerConfig,
    source = fixed(turn_in_label(self).1),
    launches = turn_in_launches,
    load = turn_in_load,
    shared,
    load_key = tessera_lower::load_key((
        self.shape,
        self.turned,
        self.swiz,
        self.pad,
        self.x_bf16,
        self.up_bf16,
    )),
)]
pub(crate) struct MetalTurnIn {
    pub(crate) shape: [usize; 2],
    pub(crate) turned: bool,
    pub(crate) swiz: bool,
    pub(crate) pad: usize,
    pub(crate) x_bf16: bool,
    pub(crate) up_bf16: Option<bool>,
}

fn turn_in_label(t: &MetalTurnIn) -> (&'static str, &'static str) {
    if t.up_bf16.is_some() {
        ("trellis_turn_in_geglu", "tm_turn_in_geglu")
    } else if t.swiz {
        ("trellis_turn_in_swiz", "tm_turn_in_swiz")
    } else {
        ("trellis_turn_in", "tm_turn_in_pf")
    }
}

fn turn_in_accepts(t: &MetalTurnIn, input: usize, form: &dyn Stored) -> bool {
    let bf16 = match (input, t.up_bf16) {
        (0, _) => t.x_bf16,
        (1, Some(u)) => u,
        _ => false,
    };
    form.name() == io(bf16)
}

fn turn_in_threads(m: usize, swiz: bool) -> usize {
    if swiz {
        (m * 32).clamp(32, THREADS)
    } else {
        THREADS
    }
}

fn turn_in_rows(t: &MetalTurnIn) -> usize {
    t.shape[0].next_multiple_of(t.pad.max(1))
}

fn turn_in_load(t: &MetalTurnIn, _: usize) -> Option<Load> {
    let [m, k] = t.shape;
    let m_out = turn_in_rows(t);
    let th = turn_in_threads(m, t.swiz);
    let mut reads = vec![(elem(t.x_bf16) * m * k) as f64];
    if let Some(u_bf16) = t.up_bf16 {
        reads.push((elem(u_bf16) * m * k) as f64);
    }
    if t.turned {
        reads.push((4 * k) as f64);
    }
    Some(Load {
        threads: (k / BLOCK) * m_out.div_ceil(8) * th,
        group: th,
        trips: 1.0,
        reads,
        written: (2 * m_out * k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn turn_in_launches(t: &MetalTurnIn, step: &Step) -> Vec<Launch> {
    let [m, k] = t.shape;
    let th = turn_in_threads(m, t.swiz);
    let shape = Shape::grid((k / BLOCK, turn_in_rows(t).div_ceil(8)), th);
    if let Some(u_bf16) = t.up_bf16 {
        let suh = if t.turned { step.read(2) } else { step.read(0) };
        let flags = usize::from(t.turned)
            | (usize::from(t.pad > 0) << 1)
            | (usize::from(t.x_bf16) << 2)
            | (usize::from(u_bf16) << 3);
        let mut args = vec![step.read(0), step.read(1), suh, step.out()];
        args.extend([m, k, flags].map(Arg::count));
        return vec![Launch { args, shape }];
    }
    let suh = if t.turned { step.read(1) } else { step.read(0) };
    let flags =
        usize::from(t.turned) | (usize::from(t.pad > 0) << 1) | (usize::from(t.x_bf16) << 2);
    let mut args = vec![step.read(0), suh, step.out()];
    args.extend([m, k, flags].map(Arg::count));
    vec![Launch { args, shape }]
}
