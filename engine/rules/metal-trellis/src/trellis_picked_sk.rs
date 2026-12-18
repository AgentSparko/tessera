//! Picked trellis decode and split-K, then dense trellis items.

use crate::trellis_metal::{
    DEC_SMEM, EPI_BIAS, EPI_GELU, EPI_GELU_TANH, GUESS, MetalSite, PickedTune, fixed, lut_smem,
};
use tessera_graph::{Act, Order, Stage};
use tessera_linear::Dense;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_linear::trellis_form::elem;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Coded, Unscaled};
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Term, Tree};
use tessera_mem::trellis::{parse_form_half, parse_mix_half};

const REDUCE_THREADS: usize = 32;
/// Split-K decode entries for books 0 to 4.
const SK_ENTRIES: [&str; 5] = book_row!("pick_sk");

/// Explains why `picked_trellis_metal` declined a trellis site.
pub(crate) fn why_picked(tree: &Tree, at: T) -> Option<String> {
    let (s, _) = Coded::find_capped(tree, at, BLOCK)?;
    let name = s.form.name();
    name.starts_with("trellis").then_some(())?;
    if s.any_bf16() {
        Some("bf16 picked input or output".into())
    } else if s.post > 7 {
        Some(format!("unsupported picked post {}", s.post))
    } else if parse_form_half(name).is_none() && parse_mix_half(name).is_none() {
        Some(format!("unsupported trellis form {name}"))
    } else if matches!(s.post, 3 | 4 | 6 | 7) {
        Some(format!(
            "capped picked post {} needs prefill or split-K",
            s.post
        ))
    } else {
        None
    }
}

/// Chooses the K-split factor for picked expert decode.
pub(crate) fn split_k_picked(tune: PickedTune<'_>, rows: usize, n: usize, k: usize) -> usize {
    let ibs = k / BLOCK;
    if ibs <= 1 {
        return 1;
    }
    if let Some(s) = tune.dec_splits() {
        return s.min(ibs);
    }
    if k < tune.dec_split_min_k() {
        return 1;
    }
    let (base, goal, cap) = (
        (n / BLOCK) * rows,
        tune.dec_split_goal(),
        tune.dec_split_cap(),
    );
    if base >= goal {
        return 1;
    }
    let want = goal.div_ceil(base.max(1)).clamp(1, cap).min(ibs);
    (2..=ibs.min(cap))
        .filter(|d| ibs.is_multiple_of(*d))
        .min_by_key(|d| (d.abs_diff(want), *d < want))
        .unwrap_or(want)
}

/// Picked expert matmuls on Metal. Zero `bits` means mixed.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.site.turned { "picked_metal_t" } else { "picked_metal" }),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = self.site.accepts(input, form),
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, DEC_SMEM + if self.site.turned { lut_smem(self.book) } else { 0 }),
    order = Order::PerConfig,
    source = fixed(picked_entry(self)),
    launches = picked_launches,
    load = Some(self.site.load(BLOCK, THREADS)),
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.site.turned,
        self.site.post,
        self.site.form.name(),
        (self.site.x_bf16, self.site.y_bf16, self.site.o_bf16),
    )),
)]
pub(crate) struct PickedTrellisMetal {
    pub(crate) site: Coded,
    pub(crate) bits: u32,
    pub(crate) book: u32,
}

fn picked_entry(p: &PickedTrellisMetal) -> &'static str {
    if p.site.turned {
        book_row!("pickmix")[p.book as usize]
    } else {
        "tm_picked_gen"
    }
}

fn picked_launches(p: &PickedTrellisMetal, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((p.site.n / BLOCK, p.site.rows), THREADS);
    let args = p.site.args(step, p.bits, p.book);
    vec![Launch { args, shape }]
}

/// Split-K partial product for rotated picked experts on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed("picked_metal_sk_t"),
    sizes = [self.site.rows, self.site.n, self.site.k, self.splits],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = sk_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, DEC_SMEM + lut_smem(self.book)),
    order = Order::PerConfig,
    source = fixed(SK_ENTRIES[self.book as usize]),
    launches = sk_launches,
    load = sk_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.splits,
        self.book,
        self.site.form.name(),
    )),
)]
struct PickedTrellisSkMetal {
    site: Coded,
    bits: u32,
    book: u32,
    splits: usize,
}

fn sk_accepts(k: &PickedTrellisSkMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 3 => form.name() == "f32",
        1 => form.name() == k.site.form.name(),
        2 => form.name() == "u32",
        _ => false,
    }
}

fn sk_load(k: &PickedTrellisSkMetal, _: usize) -> Option<Load> {
    let s = k.site;
    let out = s.rows * s.n;
    let mut load = Load {
        threads: (s.n / BLOCK) * k.splits * s.rows * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK).div_ceil(k.splits) as f64,
        reads: vec![
            s.form.bytes(out * s.k) as f64,
            (4 * (s.rows / s.repeat) * s.k) as f64,
            (4 * s.rows) as f64,
            (4 * s.rows * s.k) as f64,
        ],
        written: (4 * k.splits * out) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn sk_launches(k: &PickedTrellisSkMetal, step: &Step) -> Vec<Launch> {
    let s = k.site;
    let shape = Shape::grid(((s.n / BLOCK) * k.splits, s.rows), THREADS);
    let mut args = vec![step.read(0), step.read(1), step.read(2), s.su_arg(step, 3)];
    args.push(step.out());
    args.extend([s.rows, s.n, s.k, s.count, s.repeat, s.first].map(Arg::count));
    args.extend([Arg::value(&k.bits), Arg::count(k.splits)]);
    vec![Launch { args, shape }]
}

/// Deterministic split-K reduction, Hadamard rotation and post-op for picked experts.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_reduce",
    sizes = [self.site.rows, self.site.n, self.splits, self.site.post as usize + 1],
    work = self.site.rows * self.site.n * self.splits,
    guess = GUESS,
    accepts = form.name() == if input == 1 { "u32" } else { "f32" },
    emits = tessera_linear::f32_only,
    needs = Needs::metal(REDUCE_THREADS, 0),
    order = Order::PerConfig,
    source = fixed("tm_pick_reduce"),
    launches = red_launches,
    load = red_load,
    load_key = tessera_lower::load_key((self.site.rows, self.site.n, self.splits, self.site.post)),
)]
struct MetalPickReduce {
    site: Coded,
    splits: usize,
}

fn red_load(r: &MetalPickReduce, _: usize) -> Option<Load> {
    let s = r.site;
    let out = s.rows * s.n;
    let mut reads = vec![
        (4 * r.splits * out) as f64,
        (4 * s.rows) as f64,
        (4 * out) as f64,
    ];
    match s.post {
        1 => reads.push((4 * s.n) as f64),
        2 | 4 | 7 => reads.push((4 * out) as f64),
        _ => {}
    }
    Some(Load {
        threads: (s.n / BLOCK) * s.rows * REDUCE_THREADS,
        group: REDUCE_THREADS,
        trips: r.splits as f64,
        reads,
        written: (4 * out) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn red_launches(r: &MetalPickReduce, step: &Step) -> Vec<Launch> {
    let s = r.site;
    let extra = step.read(if s.has_extra() { 3 } else { 0 });
    let mut args = vec![step.read(0), step.read(1), s.sv_arg(step, 2), extra];
    args.push(step.out());
    args.extend([s.rows, s.n, s.count, s.first, r.splits].map(Arg::count));
    args.push(Arg::value(&s.post));
    args.push(Arg::value(&s.cap));
    let shape = Shape::grid((s.n / BLOCK, s.rows), REDUCE_THREADS);
    vec![Launch { args, shape }]
}

/// Split-K picked decode drafts: partial matmul followed by rotated reduction.
pub(crate) fn split_way(
    site: Coded,
    reads: &[T],
    (bits, book): (u32, u32),
    splits: usize,
) -> Vec<Draft> {
    let sk = PickedTrellisSkMetal {
        site,
        bits,
        book,
        splits,
    };
    let sk_reads = [0, 1, 2, 3].map(|i| Read::Node(reads[i]));
    let mut red_reads = vec![Read::Draft(0), Read::Node(reads[2]), Read::Node(reads[4])];
    if site.has_extra() {
        red_reads.push(Read::Node(reads[5]));
    }
    let red = MetalPickReduce { site, splits };
    vec![
        Draft::new(sk, sk_reads, splits * site.rows * site.n),
        Draft::new(red, red_reads, site.rows * site.n),
    ]
}

// Dense trellis items.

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

/// Matches an unshared `Mul(Act::GeluTanh(gate), up)` feeding `x`.
pub(crate) fn find_geglu(tree: &Tree, x: T) -> Option<([T; 2], [bool; 2])> {
    let &[a, b] = tree.inner(x, &Term::Stage(Stage::Mul))? else {
        return None;
    };
    let shape = &tree.node(x).shape;
    let act = Term::Stage(Stage::Act(Act::GeluTanh));
    for (g_node, up) in [(a, b), (b, a)] {
        let Some(&[gate]) = tree.inner(g_node, &act) else {
            continue;
        };
        if &tree.node(gate).shape != shape || &tree.node(up).shape != shape {
            continue;
        }
        let g_bf16 = bf16_flag(tree.node(gate).form.name())?;
        let u_bf16 = bf16_flag(tree.node(up).form.name())?;
        return Some(([gate, up], [g_bf16, u_bf16]));
    }
    None
}

/// Input read lists for plain or GeGLU turn-in.
pub(crate) fn turn_in_reads(
    x: T,
    suh: Option<T>,
    geglu: Option<([T; 2], [bool; 2])>,
) -> (Vec<Read>, Vec<Read>, Option<[bool; 2]>) {
    let plain: Vec<Read> = [Some(x), suh]
        .into_iter()
        .flatten()
        .map(Read::Node)
        .collect();
    match geglu {
        Some(([g, u], fl)) => {
            let fused = [Some(g), Some(u), suh]
                .into_iter()
                .flatten()
                .map(Read::Node)
                .collect();
            (plain, fused, Some(fl))
        }
        None => (plain.clone(), plain, None),
    }
}

/// The f32 or bf16 form name.
pub(crate) fn io(bf16: bool) -> &'static str {
    if bf16 { "bf16" } else { "f32" }
}

pub(crate) fn bf16_flag(name: &str) -> Option<bool> {
    [false, true].into_iter().find(|&b| io(b) == name)
}

/// Matches `Hadamard(Matmul(Hadamard(Mul(x, suh)), w))` without trailing `svh`.
pub(crate) fn find_unscaled(
    tree: &Tree,
    at: T,
    epi: u32,
    bias: Option<(T, bool)>,
    out_bf16: Option<bool>,
) -> Option<Result<MetalSite, String>> {
    let Unscaled { x, w, suh, block } = tree.site::<Unscaled>(at)?;
    let form = tree.node(w).form;
    if block != BLOCK as u32 || !form.name().starts_with("trellis") {
        return None;
    }
    let Some(mid_bf16) = bf16_flag(tree.node(at).form.name()) else {
        return Some(Err(format!("output form {}", tree.node(at).form.name())));
    };
    let Some((bits, book)) = parse_form_half(form.name()) else {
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
    let Some(x_bf16) = bf16_flag(tree.node(x).form.name()) else {
        return Some(Err(format!("input form {}", tree.node(x).form.name())));
    };
    let m = tree.elements(x) / k;
    if m == 0 {
        return Some(Err("m=0".into()));
    }
    if tree.elements(suh) != k || tree.node(suh).form.name() != "f32" {
        return Some(Err("rotation scale mismatch".into()));
    }
    let (bias_t, bias_bf16) = bias.map_or((None, false), |(t, b)| (Some(t), b));
    Some(Ok(MetalSite {
        shape: [m, n, k],
        bits,
        book,
        form,
        xw: [x, w],
        turn: [Some(suh), None],
        x_bf16,
        y_bf16: out_bf16.unwrap_or(mid_bf16),
        bias_bf16,
        epi,
        bias: bias_t,
    }))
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

pub(crate) fn find_site(tree: &Tree, at: T) -> Option<Result<MetalSite, String>> {
    find_base(tree, at, 0, None, None).or_else(|| find_epi(tree, at).map(Ok))
}
