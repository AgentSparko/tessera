//! Metal tile-streaming trellis matmul for decode and prefill.

use crate::trellis_picked_sk::{
    MetalReduce, MetalTurnIn, PickedTrellisMetal, SplitConfig, split_k_picked, split_way,
    why_picked,
};
use crate::trellis_tensor::{
    DENSE_SMEM, ROWS as TX_ROWS, TX_THREADS, dense_source, pick_turn_draft, tensor_way,
};
use tessera_graph::{Act, Order, Stage};
use tessera_linear::Dense;
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Coded, Unscaled, group_launch, group_load};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};
use tessera_mem::trellis::{MUL1_F16_BOOK, parse_form_half, parse_mix_half};

pub(crate) const BLOCK: usize = 128;
pub(crate) const THREADS: usize = 256;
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
const PF16_SMEM: usize = (16 * 132 + 8 * 16 * 18) * 2;
const PF32_SMEM: usize = (32 * 132 + 8 * 16 * 18) * 2;
const PF64_SMEM: usize = (64 * 132 + 8 * 16 * 18) * 2;
const MAX_GROUP_EXPERTS: usize = 1024;
const GROUP_SMEM: usize = (2 * (MAX_GROUP_EXPERTS + 1) + 18) * 4;
const GRP_BM: usize = 4;
const GRP_SMEM: usize = 8 * BLOCK * 2 + GRP_BM * 4;
pub(crate) const GUESS: f64 = 2.0e-11;
pub(crate) const EPI_BIAS: u32 = 1;
const EPI_GELU: u32 = 2;
const EPI_GELU_TANH: u32 = 4;
/// Whole- and half-width trellis forms as `(k2, book)`.
pub(crate) fn metal_form(name: &str) -> Option<(u32, u32)> {
    parse_form_half(name).filter(|&(k2, book)| match book {
        MUL1_F16_BOOK => matches!(k2, 4 | 6 | 8 | 10 | 12),
        _ => k2 <= 9,
    })
}

/// Books with dedicated rotated kernels.
fn fast_book(book: u32) -> bool {
    book <= 4
}

tessera_registry::knob_table! {
    kernel "trellis_metal" as TrellisTune;
    splits, knob 1..=16, unset;
    split_max_rows = 8, knob 1..=8;
    split_goal = 80, knob 1..=1024;
    split_cap = 8, knob 1..=16;
    mid_rows = 16, knob 8..=64;
    pf32_max_rows = 32, knob 16..=2048;
}

tessera_registry::knob_table! {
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
    // Prefill split-K when large-K narrow-N underfills GPU cores.
    if m > tune.mid_rows() && n <= 512 && ibs >= 8 {
        let bm = tile_rows(m, n, tune.mid_rows(), tune.pf32_max_rows());
        let base = (n / BLOCK) * m.div_ceil(bm);
        if base < 96 {
            return 2;
        }
    }
    1
}

pub(crate) fn fixed(entry: &'static str) -> Source {
    tessera_lower::Source::metal(SOURCE, entry)
}

fn tile_rows(m: usize, n: usize, mid_rows: usize, pf32_max_rows: usize) -> usize {
    if m <= 8 {
        m
    } else if m <= mid_rows {
        16
    } else if m <= pf32_max_rows || (m > 64 && n <= 512 && (n / BLOCK) * m.div_ceil(64) < 64) {
        32
    } else {
        64
    }
}

macro_rules! dense_set {
    ($b:literal, $k:literal) => {
        [
            concat!("tm_", $b, "_", $k, "_d1"),
            concat!("tm_", $b, "_", $k, "_d2"),
            concat!("tm_", $b, "_", $k, "_d3"),
            concat!("tm_", $b, "_", $k, "_d4"),
            concat!("tm_", $b, "_", $k, "_d5"),
            concat!("tm_", $b, "_", $k, "_d6"),
            concat!("tm_", $b, "_", $k, "_d7"),
            concat!("tm_", $b, "_", $k, "_d8"),
            concat!("tm_", $b, "_", $k, "_pf16"),
            concat!("tm_", $b, "_", $k, "_pf32"),
            concat!("tm_", $b, "_", $k, "_pf64"),
        ]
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
        match tile_rows(m, n, t.mid_rows, t.pf32_max_rows) {
            16 => 8,
            32 => 9,
            _ => 10,
        }
    };
    if t.book == MUL1_F16_BOOK {
        return DENSE_M1F[tier];
    }
    let set = DENSE
        .iter()
        .find(|&&(book, k2, _)| book == t.book && k2 == t.bits);
    set.map_or(DENSE_GEN, |s| s.2)[tier]
}

fn smem_bytes(m: usize, n: usize, book: u32, mid_rows: usize, pf32_max_rows: usize) -> usize {
    if m <= 8 {
        m.min(4) * 128 * 4 + usize::from(book == 1 && m == 8) * 2048
    } else {
        match tile_rows(m, n, mid_rows, pf32_max_rows) {
            16 => PF16_SMEM,
            32 => PF32_SMEM,
            _ => PF64_SMEM,
        }
    }
}

fn metal_needs(t: &TrellisMetal) -> Needs {
    if t.tx {
        return Needs {
            tensor_ops: true,
            ..Needs::metal(TX_THREADS, DENSE_SMEM)
        };
    }
    let [m, n, _] = t.shape;
    Needs {
        tile: m > 8,
        ..Needs::metal(
            THREADS,
            smem_bytes(m, n, t.book, t.mid_rows, t.pf32_max_rows),
        )
    }
}

fn dense_name(t: &TrellisMetal) -> &'static str {
    let base = match (t.tx, t.turned_in || t.turned_out) {
        (true, true) => "trellis_turned_tx",
        (true, false) => "trellis_metal_tx",
        (false, true) => "trellis_turned",
        (false, false) => "trellis_metal",
    };
    t.form.suffixed(base)
}

/// Dense Metal trellis matmul for decode, MMA, and tensor-op prefill.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = dense_name(self),
    sizes = [self.shape[0], self.shape[1], self.shape[2]],
    work = self.shape[0] * self.shape[1] * self.shape[2],
    guess = GUESS,
    accepts = accepts,
    emits = crate::f32_only,
    needs = metal_needs(self),
    order = Order::PerConfig,
    source = if self.tx { dense_source(self.book) } else { fixed(entry(self)) },
    launches = launches,
    load = load,
    load_key = dense_load_key(self),
)]
struct TrellisMetal {
    shape: [usize; 3],
    splits: usize,
    mid_rows: usize,
    pf32_max_rows: usize,
    bits: u32,
    book: u32,
    turned_in: bool,
    turned_out: bool,
    scale_out: bool,
    half_in: bool,
    rot_out: bool,
    tx: bool,
    epi: u32,
    form: &'static dyn Stored,
}

fn dense_load_key(t: &TrellisMetal) -> u64 {
    tessera_lower::load_key((
        t.shape,
        [t.splits, t.mid_rows, t.pf32_max_rows],
        [t.bits, t.book, t.epi],
        [
            t.turned_in,
            t.turned_out,
            t.scale_out,
            t.half_in,
            t.rot_out,
            t.tx,
        ],
        t.form.name(),
    ))
}

fn accepts(k: &TrellisMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == k.form.name(),
        _ => form.name() == "f32",
    }
}

fn load(t: &TrellisMetal, _: usize) -> Option<Load> {
    let [m, n, k] = t.shape;
    let bm = if t.tx {
        TX_ROWS
    } else {
        tile_rows(m, n, t.mid_rows, t.pf32_max_rows)
    };
    let th = if t.tx { TX_THREADS } else { THREADS };
    let down = m.div_ceil(bm);
    let groups = (n / BLOCK) * t.splits * down;
    let x_bytes = if t.tx {
        2 * down * TX_ROWS * k
    } else if m <= 8 || t.half_in {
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
        reads.push((4 * n) as f64);
    }
    let smem = if t.tx {
        DENSE_SMEM
    } else {
        smem_bytes(m, n, t.book, t.mid_rows, t.pf32_max_rows)
    };
    let out_elem = if t.rot_out { 2 } else { 4 };
    let mut load = Load {
        threads: groups * th,
        group: th,
        trips: (k / BLOCK).div_ceil(t.splits) as f64,
        reads,
        written: (out_elem * t.splits * m * n) as f64,
        flight: 1024.0,
        group_bytes: smem as f64,
        ..Load::default()
    };
    if m > 8 {
        let flops = 2.0 * (down * bm * n * k) as f64 / (load.threads as f64 * load.trips);
        if t.tx {
            load.trip.tensor_flops = flops;
        } else {
            load.trip.bf16_flops = flops;
        }
    }
    Some(load)
}

fn launches(t: &TrellisMetal, step: &Step) -> Vec<Launch> {
    let [m, n, k] = t.shape;
    let bm = if t.tx {
        TX_ROWS
    } else {
        tile_rows(m, n, t.mid_rows, t.pf32_max_rows)
    };
    let shape = Shape::Grid {
        across: (n / BLOCK) * t.splits,
        down: m.div_ceil(bm),
        threads: if t.tx { TX_THREADS } else { THREADS },
    };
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
        | (usize::from(t.rot_out) << 7);
    let args = vec![
        step.read(0),
        step.read(1),
        suh,
        svh,
        step.out(),
        Arg::count(m),
        Arg::count(n),
        Arg::count(k),
        Arg::count(t.splits),
        Arg::value(&t.bits),
        Arg::value(&t.book),
        Arg::count(turned_mask),
        bias,
    ];
    vec![Launch { args, shape }]
}

fn build_drafts(
    t: TrellisMetal,
    [x, w]: [T; 2],
    [suh, svh]: [Option<T>; 2],
    bias: Option<T>,
) -> Vec<Draft> {
    let [m, n, k] = t.shape;
    let splits = t.splits;
    let in_reads: Vec<Read> = [Some(x), suh]
        .into_iter()
        .flatten()
        .map(Read::Node)
        .collect();
    let tail: Vec<Read> = [svh, bias].into_iter().flatten().map(Read::Node).collect();
    let m_reads: Vec<Read> = [Read::Draft(0), Read::Node(w)]
        .into_iter()
        .chain(tail.iter().copied())
        .collect();
    if m <= 8 || m > t.mid_rows {
        let swiz = m <= 8;
        let turn_in = MetalTurnIn {
            shape: [m, k],
            turned: suh.is_some(),
            swiz,
            pad: false,
        };
        let d0 = Draft::new(turn_in, in_reads.clone(), (m * k) / 2);
        if splits > 1 {
            let matmul = TrellisMetal {
                turned_in: false,
                turned_out: false,
                scale_out: false,
                half_in: !swiz,
                epi: 0,
                ..t
            };
            let r_reads = std::iter::once(Read::Draft(1)).chain(tail);
            let red = MetalReduce {
                shape: [m, n],
                splits,
                turned: t.turned_out,
                scaled: svh.is_some(),
                epi: t.epi,
            };
            return vec![
                d0,
                Draft::new(matmul, [Read::Draft(0), Read::Node(w)], splits * m * n),
                Draft::new(red, r_reads, m * n),
            ];
        }
        let matmul = TrellisMetal {
            turned_in: false,
            turned_out: t.turned_out,
            scale_out: svh.is_some(),
            half_in: !swiz,
            ..t
        };
        let mut out = vec![d0, Draft::new(matmul.clone(), m_reads.clone(), m * n)];
        if !swiz
            && t.epi == 0
            && m > t.pf32_max_rows
            && m >= TX_ROWS
            && i32::try_from(TX_ROWS * k).is_ok()
        {
            let pad_turn = MetalTurnIn {
                pad: true,
                ..turn_in
            };
            let padded = m.next_multiple_of(TX_ROWS);
            out.push(Draft::new(pad_turn, in_reads, (padded * k) / 2).choice(1));
            out.push(Draft::new(TrellisMetal { tx: true, ..matmul }, m_reads, m * n).choice(1));
        }
        return out;
    }
    let reads = [Some(x), Some(w), suh, svh, bias]
        .into_iter()
        .flatten()
        .map(Read::Node);
    vec![Draft::new(t, reads, m * n)]
}

fn dense_drafts(tree: &Tree, s: MetalSite) -> Vec<Draft> {
    if let Some(chained) = try_chain_metal(tree, s) {
        return chained;
    }
    let [m, n, k] = s.shape;
    let tune = TrellisTune::at(&tree.knobs, tessera_lower::plan_target(tree, m));
    let kernel = TrellisMetal {
        shape: s.shape,
        splits: split_k(tune, m, n, k),
        mid_rows: tune.mid_rows(),
        pf32_max_rows: tune.pf32_max_rows(),
        bits: s.bits,
        book: s.book,
        turned_in: s.turn[0].is_some(),
        turned_out: s.turn[0].is_some(),
        scale_out: s.turn[1].is_some(),
        half_in: false,
        rot_out: false,
        tx: false,
        epi: s.epi,
        form: s.form,
    };
    build_drafts(kernel, s.xw, s.turn, s.bias)
}

#[derive(Clone, Copy)]
struct MetalSite {
    shape: [usize; 3],
    bits: u32,
    book: u32,
    form: &'static dyn Stored,
    xw: [T; 2],
    turn: [Option<T>; 2],
    epi: u32,
    bias: Option<T>,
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
    let svh = d.turn[1];
    let mk = |s: MetalSite, splits, rot_out, turned_out, scale_out, epi| TrellisMetal {
        shape: s.shape,
        splits,
        mid_rows: tune.mid_rows(),
        pf32_max_rows: tune.pf32_max_rows(),
        bits: s.bits,
        book: s.book,
        turned_in: false,
        turned_out,
        scale_out,
        half_in: true,
        rot_out,
        tx: false,
        epi,
        form: s.form,
    };
    let d0 = Draft::new(
        MetalTurnIn {
            shape: [p.shape[0], p.shape[2]],
            turned: p_suh.is_some(),
            swiz: false,
            pad: false,
        },
        [Some(p.xw[0]), p_suh].into_iter().flatten().map(Read::Node),
        (p.shape[0] * p.shape[2]) / 2,
    );
    let k1 = mk(p, 1, true, p_suh.is_some(), p_svh.is_some(), p.epi);
    let r1: Vec<Read> = [Read::Draft(0), Read::Node(p.xw[1]), Read::Node(d_suh)]
        .into_iter()
        .chain([p_svh, p.bias].into_iter().flatten().map(Read::Node))
        .collect();
    let d1 = Draft::new(k1, r1, (m * k) / 2);
    let tail = [svh, d.bias].into_iter().flatten().map(Read::Node);
    if splits > 1 {
        let k2 = mk(d, splits, false, false, false, 0);
        let d2 = Draft::new(k2, [Read::Draft(1), Read::Node(w)], splits * m * n);
        let red = MetalReduce {
            shape: [m, n],
            splits,
            turned: true,
            scaled: svh.is_some(),
            epi: d.epi,
        };
        let r_reads: Vec<Read> = std::iter::once(Read::Draft(2)).chain(tail).collect();
        return Some(vec![d0, d1, d2, Draft::new(red, r_reads, m * n)]);
    }
    let k2 = mk(d, 1, false, true, svh.is_some(), d.epi);
    let r2: Vec<Read> = [Read::Draft(1), Read::Node(w)]
        .into_iter()
        .chain(tail)
        .collect();
    Some(vec![d0, d1, Draft::new(k2, r2, m * n)])
}

/// Matches `Hadamard(Matmul(Hadamard(Mul(x, suh)), w))` without trailing `svh`.
fn find_unscaled(
    tree: &Tree,
    at: T,
    epi: u32,
    bias: Option<T>,
) -> Option<Result<MetalSite, String>> {
    let Unscaled { x, w, suh, block } = tree.site::<Unscaled>(at)?;
    let form = tree.node(w).form;
    if block != BLOCK as u32 || !form.name().starts_with("trellis") {
        return None;
    }
    if tree.node(at).form.name() != "f32" {
        return Some(Err(format!("output form {}", tree.node(at).form.name())));
    }
    let Some((bits, book)) = metal_form(form.name()) else {
        return Some(Err(format!("unsupported trellis form {}", form.name())));
    };
    let [n, k] = tree.node(w).shape[..] else {
        return Some(Err("trellis weight is not 2D".into()));
    };
    if !tree.leaf(w) {
        return Some(Err("trellis weight is not a direct leaf".into()));
    }
    if !n.is_multiple_of(BLOCK) || !k.is_multiple_of(BLOCK) {
        return Some(Err(format!("shape {n}x{k} must divide by {BLOCK}")));
    }
    if tree.node(x).form.name() != "f32" {
        return Some(Err(format!("input form {}", tree.node(x).form.name())));
    }
    let m = tree.elements(x) / k;
    if m == 0 {
        return Some(Err("m=0".into()));
    }
    if tree.elements(suh) != k || tree.node(suh).form.name() != "f32" {
        return Some(Err("rotation scale mismatch".into()));
    }
    Some(Ok(MetalSite {
        shape: [m, n, k],
        bits,
        book,
        form,
        xw: [x, w],
        turn: [Some(suh), None],
        epi,
        bias,
    }))
}

fn find_base(tree: &Tree, at: T, epi: u32, bias: Option<T>) -> Option<Result<MetalSite, String>> {
    if let Some(res) = Dense::find_half(tree, at, BLOCK, false) {
        return Some(res.and_then(|d| {
            let ok = match d.book {
                MUL1_F16_BOOK => matches!(d.k2, 4 | 6 | 8 | 10 | 12),
                _ => d.k2 <= 9,
            };
            if !ok {
                return Err(format!("unsupported trellis form {}", d.form.name()));
            }
            Ok(MetalSite {
                shape: [d.m, d.n, d.k],
                bits: d.k2,
                book: d.book,
                form: d.form,
                xw: [d.x, d.w],
                turn: d.turn.map_or([None, None], |[u, v]| [Some(u), Some(v)]),
                epi,
                bias,
            })
        }));
    }
    find_unscaled(tree, at, epi, bias)
}

fn find_add(tree: &Tree, add: T, act: u32) -> Option<MetalSite> {
    let node = tree.node(add);
    if node.term != Term::Stage(Stage::Add) || node.form.name() != "f32" {
        return None;
    }
    let (&a, &b) = (node.args.first()?, node.args.get(1)?);
    let n = *node.shape.last()?;
    for (mm, bias) in [(a, b), (b, a)] {
        let bn = tree.node(bias);
        let ok = mm != bias
            && !tree.root(mm)
            && tree.node(mm).shape == node.shape
            && bn.form.name() == "f32"
            && bn.shape != node.shape
            && tree.elements(bias) == n
            && bn.shape.last() == Some(&n);
        if ok && let Some(Ok(s)) = find_base(tree, mm, act | EPI_BIAS, Some(bias)) {
            return Some(s);
        }
    }
    None
}

fn find_epi(tree: &Tree, at: T) -> Option<MetalSite> {
    let node = tree.node(at);
    if node.form.name() != "f32" {
        return None;
    }
    match node.term {
        Term::Stage(Stage::Act(act @ (Act::Gelu | Act::GeluTanh))) => {
            let inner = *node.args.first()?;
            if tree.root(inner) {
                return None;
            }
            let bits = if act == Act::Gelu {
                EPI_GELU
            } else {
                EPI_GELU_TANH
            };
            find_add(tree, inner, bits).or_else(|| find_base(tree, inner, bits, None)?.ok())
        }
        Term::Stage(Stage::Add) => find_add(tree, at, 0),
        _ => None,
    }
}

fn find_site(tree: &Tree, at: T) -> Option<Result<MetalSite, String>> {
    find_base(tree, at, 0, None).or_else(|| find_epi(tree, at).map(Ok))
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
    accepts = pick_group_accepts,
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

fn pick_group_accepts(_: &MetalPickGroup, _: usize, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

pub(crate) fn max_pick_tiles(rows: usize, count: usize, bm: usize) -> usize {
    rows.min(rows / bm + count + 1)
}

fn pick_group_load(g: &MetalPickGroup, _: usize) -> Option<Load> {
    let tiles = max_pick_tiles(g.rows, g.count, g.bm);
    Some(group_load(g.rows, tiles, THREADS, GROUP_SMEM))
}

fn pick_group_launches(g: &MetalPickGroup, step: &Step) -> Vec<Launch> {
    group_launch(step, [g.rows, g.count, g.first, g.bm], THREADS)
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

fn picked_pf_accepts(p: &PickedTrellisPfMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        2 => form.name() == "f32",
        i if Some(i) == p.turned_at => form.name() == "f32",
        _ => p.site.accepts(input, form),
    }
}

fn picked_pf_fast(p: &PickedTrellisPfMetal) -> bool {
    fast_book(p.book) && p.site.turned
}

fn picked_pf_entry(p: &PickedTrellisPfMetal) -> &'static str {
    macro_rules! book_row {
        ($k:literal) => {
            [
                concat!("tm_", $k, "_mcg_t"),
                concat!("tm_", $k, "_mul1_t"),
                concat!("tm_", $k, "_pmcgx_t"),
                concat!("tm_", $k, "_pmul1xf16_t"),
                concat!("tm_", $k, "_pmul1x_t"),
            ]
        };
    }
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
    if p.site.turned && fast_book(p.book) {
        return ROWS[tier][p.book as usize];
    }
    match p.bm {
        GRP_BM => "tm_pickgrp_gen",
        16 => "tm_pick_pf16_gen",
        _ => "tm_pick_pf32_gen",
    }
}

fn picked_pf_smem(p: &PickedTrellisPfMetal) -> usize {
    let lut = if picked_pf_fast(p) {
        lut_smem(p.book)
    } else {
        0
    };
    if p.bm == GRP_BM {
        GRP_SMEM + lut
    } else if picked_pf_fast(p) {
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

fn picked_pf_load(p: &PickedTrellisPfMetal, _: usize) -> Option<Load> {
    let s = p.site;
    let tiles = max_pick_tiles(s.rows, s.count, p.bm);
    let active = if p.bm == GRP_BM {
        let c = s.count.max(1) as f64;
        (c * (1.0 - (1.0 - 1.0 / c).powi(s.rows as i32)))
            .ceil()
            .max(1.0) as usize
    } else {
        s.count * s.rows.div_ceil(s.count.max(1)).div_ceil(p.bm)
    };
    let groups = (s.n / BLOCK) * tiles;
    let out = s.rows * s.n;
    let x_bytes = if p.turned_at.is_some() {
        2 * tiles * p.bm * s.k
    } else {
        4 * (s.rows / s.repeat) * s.k
    };
    let mut reads = vec![
        s.form.bytes(active * s.n * s.k) as f64,
        x_bytes as f64,
        (4 * (1 + 3 * tiles + s.rows)) as f64,
    ];
    if s.turned {
        if p.turned_at.is_none() {
            reads.push((4 * active * s.k) as f64);
        }
        reads.push((4 * active * s.n) as f64);
    }
    match s.post {
        1 => reads.push((4 * s.n) as f64),
        2 => reads.push((4 * out) as f64),
        _ => {}
    }
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK) as f64,
        reads,
        written: (4 * out) as f64,
        flight: if p.bm == GRP_BM { 512.0 } else { 1024.0 },
        group_bytes: picked_pf_smem(p) as f64,
        ..Load::default()
    };
    // Last tile rounds rows to 8 (16 for pf64).
    let step = match (picked_pf_fast(p), p.bm) {
        (true, 64) => 16,
        (true, _) => 8,
        (false, bm) => bm,
    };
    let flops = crate::trellis_tensor::mma_flops(&s, p.bm, step, &load);
    match (p.bm == GRP_BM, picked_pf_fast(p)) {
        (true, _) => {}
        (false, true) => load.trip.bf16_flops = flops,
        (false, false) => load.trip.tile_flops = flops,
    }
    Some(load)
}

fn picked_pf_launches(p: &PickedTrellisPfMetal, step: &Step) -> Vec<Launch> {
    let tiles = max_pick_tiles(p.site.rows, p.site.count, p.bm);
    let nblk = p.site.n / BLOCK;
    let (across, down) = if p.bm == GRP_BM || p.bm == 64 {
        (tiles, nblk)
    } else {
        (nblk, tiles)
    };
    let shape = Shape::Grid {
        across,
        down,
        threads: THREADS,
    };
    let mut args = p.site.args(step, p.bits, p.book);
    if let Some(at) = p.turned_at {
        args.push(step.read(at));
    }
    vec![Launch { args, shape }]
}

/// Matches rotated or plain picked trellis matmuls of either kind.
fn propose_picked(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    if site.any_bf16() || !matches!(site.post, 0 | 1 | 2 | 5) {
        return None;
    }
    let name = site.form.name();
    let mixed = parse_mix_half(name).map(|book| (0, book));
    let (bits, book) = metal_form(name)
        .filter(|&(_, b)| b != MUL1_F16_BOOK)
        .or(mixed)?;
    let tune = PickedTune::at(&tree.knobs, tessera_lower::plan_target(tree, site.rows));
    if site.count <= MAX_GROUP_EXPERTS && site.rows >= tune.group_min_rows() {
        let pf_min = tune.pf_min_rows();
        let pf_density = tune.pf_density();
        let bm32_per = tune.pf_bm32_per_expert();
        let bm64_per = tune.pf_bm64_per_expert();
        let prefill = site.rows >= pf_min && site.rows >= site.count.saturating_mul(pf_density);
        let fast_pf = prefill && fast_book(book) && site.turned;
        let bm = if !prefill {
            GRP_BM
        } else if fast_pf && site.rows > site.count.saturating_mul(bm64_per) {
            64
        } else if site.rows > site.count.saturating_mul(bm32_per) {
            32
        } else {
            16
        };
        let tiles = max_pick_tiles(site.rows, site.count, bm);
        let meta_len = 1 + 3 * tiles + site.rows;
        let group = MetalPickGroup {
            rows: site.rows,
            count: site.count,
            first: site.first,
            bm,
        };
        let mut grouped_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
        let node_reads = grouped_reads.clone();
        grouped_reads[2] = Read::Draft(0);
        let mut drafts = vec![Draft::new(group, [Read::Node(reads[2])], meta_len)];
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
    if site.turned && fast_book(book) {
        let cfg = SplitConfig {
            splits: tune.dec_splits(),
            goal: tune.dec_split_goal(),
            min_k: tune.dec_split_min_k(),
            cap: tune.dec_split_cap(),
        };
        let splits = split_k_picked(cfg, site.rows, site.n, site.k);
        if splits > 1 {
            return Some(split_way(site, &reads, (bits, book), splits));
        }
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
