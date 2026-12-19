//! Fused CUDA/ROCm GDN decay and rate projections.

use tessera_device::{Backend, cuda_prefixed, cuda_rule, needs, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_linear::io::{mx8_code, mx8_weight};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Term, Tree, load_key,
};

const SRC: &str = include_str!("gdn_ab.cu");
const MAX_N: usize = 256;
const MAX_ROWS: usize = 16;

tessera_device::device_module!(
    gdn_ab_text,
    gdn_ab_source_with = Cuda("gdn_ab.kernel", SRC, &[])
);
tessera_device::device_module!(rocm_text = Rocm("gdn_ab.kernel", SRC, &[]));

tessera_lower::knob_table! {
    kernel "cuda_gdn_ab" as GdnAbTune;
    warps = 4, knob 1..=16;
    warps = 16, chip "sm_120";
    warps = 8, chip "sm_121";
    min_blocks = 4, knob 1..=16;
    min_blocks = 2, chip "sm_120";
}

tessera_lower::knob_table! {
    kernel "rocm_gdn_ab" as RocmGdnAbTune;
    warps = 4, knob 1..=16;
    mm_warps = 8, knob 1..=16;
    waves_per_eu, knob 1..=16, unset;
}

const FLAG_RATE_BF16: u32 = 1;
const FLAG_DECAY_BF16: u32 = 2;
const FLAG_BIAS_BF16: u32 = 4;
const FLAG_ALOG_BF16: u32 = 8;

/// Fused GDN decay and rate projections.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm { "rocm_gdn_ab" } else { "cuda_gdn_ab" },
    sizes = [self.rows, (self.n + self.rate), self.k],
    work = self.rows * (self.n + self.rate) * self.k,
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    needs = Needs { tile: self.tiled(), ..needs(if self.rocm { Backend::Rocm } else { Backend::Cuda }, self.shared(), self.warps * 32) },
    accepts = gab_accepts,
    emits = gab_emits,
    emits_at = gab_emits_at,
    source = gab_source(self),
    launches = gab_launches,
    shape = gab_shape(self),
    load = gab_load,
    load_key = load_key((self.rows, (self.n, self.rate), self.k, self.x_bf16, self.w_form.name(), self.flags, self.warps, self.min_blocks, self.rocm, self.rocm_waves)),
)]
struct GdnAb {
    rows: usize,
    n: usize,
    rate: usize,
    k: usize,
    x_bf16: bool,
    w_form: &'static dyn Stored,
    flags: u32,
    decay_scale: f32,
    warps: usize,
    min_blocks: usize,
    rocm: bool,
    rocm_waves: Option<usize>,
}

fn use_wmma(rows: usize, n: usize, rate: usize) -> bool {
    rate != n && rows >= 16
}

impl GdnAb {
    fn tiled(&self) -> bool {
        use_wmma(self.rows, self.n, self.rate)
    }

    fn shared(&self) -> usize {
        self.warps * if self.tiled() { 16 * 16 } else { self.rows } * 4
    }

    fn grid(&self) -> (usize, usize) {
        let cols = self.n + self.rate;
        if self.tiled() {
            (cols.div_ceil(16), self.rows.div_ceil(16))
        } else {
            (cols, 1)
        }
    }
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn gab_accepts(k: &GdnAb, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some(k.x_bf16),
        1 | 2 => form.name() == k.w_form.name(),
        3 => plain_bf16(form) == Some((k.flags & FLAG_BIAS_BF16) != 0),
        4 => plain_bf16(form) == Some((k.flags & FLAG_ALOG_BF16) != 0),
        _ => false,
    }
}

fn gab_emits(k: &GdnAb, form: &dyn Stored) -> bool {
    gab_emits_at(k, 0, form)
}

fn gab_emits_at(k: &GdnAb, output: usize, form: &dyn Stored) -> bool {
    // The later projection owns the primary output.
    match output ^ usize::from(k.rate != k.n) {
        0 => plain_bf16(form) == Some((k.flags & FLAG_RATE_BF16) != 0),
        1 => plain_bf16(form) == Some((k.flags & FLAG_DECAY_BF16) != 0),
        _ => true,
    }
}

fn is_mx8_or_planar(form: &dyn Stored) -> bool {
    mx8_weight(form) || form.name() == "mxfp8p"
}

fn gab_source(k: &GdnAb) -> Source {
    let planar = k.w_form.name() == "mxfp8p";
    let entry = match (is_mx8_or_planar(k.w_form), planar, k.x_bf16) {
        (true, true, true) => "gdn_ab_mxfp8p_bf16",
        (true, true, false) => "gdn_ab_mxfp8p_f32",
        (true, false, true) => "gdn_ab_mxfp8_bf16",
        (true, false, false) => "gdn_ab_mxfp8_f32",
        (false, _, true) => "cuda_gdn_ab_bf16",
        (false, _, false) => "cuda_gdn_ab_f32",
    };
    let blk = (!k.rocm).then_some(("GAB_BLK", k.min_blocks));
    let rows = (k.rows > 1 && !k.tiled()).then_some(("GAB_ROWS", k.rows));
    let rate = (k.rate != k.n).then_some(("GAB_RATE", k.rate));
    let waves = k
        .rocm
        .then_some(k.rocm_waves)
        .flatten()
        .map(|w| ("GAB_WAVES", w));
    let defs = [("GAB_WARPS", k.warps)]
        .into_iter()
        .chain(blk)
        .chain(rows)
        .chain(rate)
        .chain(k.tiled().then_some(("GAB_TILED", 1)))
        .chain(waves)
        .chain(planar.then_some(("GAB_PLANAR", 1)))
        .chain(mx8_code(k.w_form));
    if k.rocm {
        let entry = if k.tiled() {
            if k.x_bf16 {
                "rocm_gdn_ab_mm_bf16"
            } else {
                "rocm_gdn_ab_mm_f32"
            }
        } else {
            entry
        };
        Source::rocm(cuda_prefixed(rocm_text(), defs), entry)
    } else {
        gdn_ab_source_with(entry, defs)
    }
}

fn gab_shape(k: &GdnAb) -> Shape {
    Shape::grid(k.grid(), k.warps * 32)
}

fn gab_launches(k: &GdnAb, step: &Step) -> Vec<Launch> {
    let rate = usize::from(k.rate != k.n);
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out_at(rate),
        step.out_at(1 - rate),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.decay_scale),
        Arg::count(k.flags as usize),
    ];
    if k.tiled() {
        args.push(Arg::count(k.rows));
    }
    vec![Launch {
        args,
        shape: gab_shape(k),
    }]
}

fn gab_load(k: &GdnAb, _: usize) -> Option<Load> {
    let threads = k.warps * 32;
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let b_w = if (k.flags & FLAG_BIAS_BF16) != 0 {
        2
    } else {
        4
    };
    let a_w = if (k.flags & FLAG_ALOG_BF16) != 0 {
        2
    } else {
        4
    };
    let r_w = if (k.flags & FLAG_RATE_BF16) != 0 {
        2
    } else {
        4
    };
    let d_w = if (k.flags & FLAG_DECAY_BF16) != 0 {
        2
    } else {
        4
    };
    let (gx, gy) = k.grid();
    let r = k.rows as f64;
    Some(Load {
        threads: gx * gy * threads,
        group: threads,
        trips: k.k.div_ceil(k.warps * if k.tiled() { 16 } else { 256 }) as f64,
        trip: if k.tiled() {
            Ops {
                fresh: 1.0,
                ..Ops::default()
            }
        } else {
            Ops {
                float: 4.0 * r,
                int: 4.0 + r,
                loads: 2.0 + 0.25 * r,
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            }
        },
        reads: vec![
            (k.rows * k.k * x_w) as f64,
            k.w_form.bytes(k.n * k.k) as f64,
            k.w_form.bytes(k.rate * k.k) as f64,
            (k.n * b_w) as f64,
            (k.n * a_w) as f64,
        ],
        written: (k.rows * (k.rate * r_w + k.n * d_w)) as f64,
        flight: if k.tiled() { 1024.0 } else { 32.0 },
        group_bytes: k.shared() as f64,
    })
}

fn peel_bcast(tree: &Tree, mut t: T) -> T {
    while !tree.leaf(t)
        && matches!(
            tree.node(t).term,
            Term::Op(Op::View(View::Expand { .. } | View::Reshape(_)))
        )
    {
        t = tree.node(t).args[0];
    }
    t
}

struct DecayMatch {
    out: T,
    mat: T,
    x: T,
    wa: T,
    dt_bias: T,
    a_log: T,
    scale: f32,
    decay_bf16: bool,
    bias_bf16: bool,
    alog_bf16: bool,
}

fn match_decay(tree: &Tree, at: T) -> Option<DecayMatch> {
    let decay_bf16 = plain_bf16(tree.node(at).form)?;
    let (mul_t, outer) = match tree.node(at).term {
        Term::Stage(Stage::Scale(scale)) => (tree.node(at).args[0], Some(scale)),
        Term::Stage(Stage::Mul) => (at, None),
        _ => return None,
    };
    if (outer.is_some() && tree.root(mul_t)) || tree.node(mul_t).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [a, b] = tree.node(mul_t).args[..] else {
        return None;
    };
    let soft = |t| tree.node(t).term == Term::Stage(Stage::Act(Act::Softplus));
    let (sp_t, factor) = if soft(a) {
        (a, b)
    } else if soft(b) {
        (b, a)
    } else {
        return None;
    };
    if outer.is_none() && tree.node(factor).shape.len() != 1 {
        return None;
    }
    let factor = peel_bcast(tree, factor);
    let (scale, exp_t) = match (outer, &tree.node(factor).term) {
        (Some(s), _) => (s, factor),
        (None, Term::Stage(Stage::Scale(s))) => (*s, tree.node(factor).args[0]),
        _ => return None,
    };
    if !scale.is_finite() || tree.node(exp_t).term != Term::Stage(Stage::Act(Act::Exp)) {
        return None;
    }
    if tree.root(sp_t) {
        return None;
    }
    let a_log = peel_bcast(tree, tree.node(exp_t).args[0]);
    let alog_bf16 = plain_bf16(tree.node(a_log).form)?;
    let add_t = tree.node(sp_t).args[0];
    if tree.root(add_t) || tree.node(add_t).term != Term::Stage(Stage::Add) {
        return None;
    }
    let [a0, a1] = tree.node(add_t).args[..] else {
        return None;
    };
    let (mat, bias_raw) = match (&tree.node(a0).term, &tree.node(a1).term) {
        (Term::Op(Op::Matmul), _) => (a0, a1),
        (_, Term::Op(Op::Matmul)) => (a1, a0),
        _ => return None,
    };
    if tree.root(mat) {
        return None;
    }
    let [x, wa] = tree.node(mat).args[..] else {
        return None;
    };
    if !tree.leaf(wa) {
        return None;
    }
    let [n, _] = tree.node(wa).shape[..] else {
        return None;
    };
    if outer.is_none() && tree.node(bias_raw).shape != [n] {
        return None;
    }
    let dt_bias = peel_bcast(tree, bias_raw);
    if tree.elements(a_log) != n || tree.elements(dt_bias) != n {
        return None;
    }
    let bias_bf16 = plain_bf16(tree.node(dt_bias).form)?;
    Some(DecayMatch {
        out: at,
        mat,
        x,
        wa,
        dt_bias,
        a_log,
        scale,
        decay_bf16,
        bias_bf16,
        alog_bf16,
    })
}

fn propose_with(tree: &Tree, at: T, rocm: bool) -> Option<Vec<Draft>> {
    if tree.node(at).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let mat_b = tree.node(at).args[0];
    if tree.root(mat_b) || tree.node(mat_b).term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x, wb] = tree.node(mat_b).args[..] else {
        return None;
    };
    if !tree.leaf(wb) {
        return None;
    }
    let w_form = tree.node(wb).form;
    (mx8_weight(w_form)
        || (!rocm && w_form.name() == "mxfp8p")
        || w_form.name() == BF16_FORM.name())
    .then_some(())?;
    let [n, k] = tree.node(wb).shape[..] else {
        return None;
    };
    let k_align = if is_mx8_or_planar(w_form) { 32 } else { 8 };
    let rows = tree.elements(x).checked_div(k)?;
    if n == 0
        || n > MAX_N
        || k == 0
        || !k.is_multiple_of(k_align)
        || rows == 0
        || rows > MAX_ROWS
        || tree.elements(x) != rows * k
        || tree.elements(at) != rows * n
    {
        return None;
    }
    let want_c = tree.compute_at(mat_b);
    let floor = (x.0 + 1).max(at.0.saturating_sub(256));
    let decay = (floor..at.0).rev().map(T).find_map(|t| {
        if !matches!(tree.node(t).term, Term::Stage(Stage::Scale(_))) {
            return None;
        }
        let d = match_decay(tree, t)?;
        if d.x != x
            || tree.node(d.wa).shape != [n, k]
            || tree.elements(t) != rows * n
            || tree.node(d.wa).form.name() != w_form.name()
            || tree.compute_at(d.mat) != want_c
            || tree.outputs.iter().any(|(o, _)| *o == t)
            || ((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t))
        {
            return None;
        }
        Some(d)
    })?;
    make_draft(tree, at, wb, decay, rocm)
}

fn make_draft(tree: &Tree, rate: T, wb: T, decay: DecayMatch, rocm: bool) -> Option<Vec<Draft>> {
    let x = decay.x;
    let [n, k] = tree.node(decay.wa).shape[..] else {
        return None;
    };
    let rows = tree.elements(x) / k;
    let w_form = tree.node(wb).form;
    let x_bf16 = plain_bf16(tree.node(x).form)?;
    let rate_bf16 = plain_bf16(tree.node(rate).form)?;
    let mut flags = 0u32;
    if rate_bf16 {
        flags |= FLAG_RATE_BF16;
    }
    if decay.decay_bf16 {
        flags |= FLAG_DECAY_BF16;
    }
    if decay.bias_bf16 {
        flags |= FLAG_BIAS_BF16;
    }
    if decay.alog_bf16 {
        flags |= FLAG_ALOG_BF16;
    }
    let rate_width = tree.node(wb).shape[0];
    let target = crate::plan_target(tree, rows);
    let (warps, min_blocks, rocm_waves) = if rocm {
        let rt = RocmGdnAbTune::at(&tree.knobs, target);
        let warps = if use_wmma(rows, n, rate_width) {
            if !x_bf16 && tree.compute_at(decay.mat) != Compute::Bf16 {
                return None;
            }
            rt.mm_warps()
        } else {
            rt.warps()
        };
        (warps, 0, rt.waves_per_eu())
    } else {
        let tune = GdnAbTune::at(&tree.knobs, target);
        (tune.warps(), tune.min_blocks(), None)
    };
    let kernel = GdnAb {
        rows,
        n,
        rate: rate_width,
        k,
        x_bf16,
        w_form,
        flags,
        decay_scale: decay.scale,
        warps,
        min_blocks,
        rocm,
        rocm_waves,
    };
    if kernel.rate != n {
        let cols = kernel.rate.checked_add(n)?;
        let limit = u32::MAX as usize;
        if rows > limit || cols > limit || k > limit || (!kernel.tiled() && k > limit - warps * 256)
        {
            return None;
        }
        rows.checked_mul(cols)?.checked_mul(k)?;
    }
    let reads = vec![
        Read::Node(x),
        Read::Node(decay.wa),
        Read::Node(wb),
        Read::Node(decay.dt_bias),
        Read::Node(decay.a_log),
    ];
    let (out, extra) = if kernel.rate == n {
        (rate, decay.out)
    } else {
        (decay.out, rate)
    };
    Some(vec![
        Draft::new(kernel, reads, tree.elements(out)).also(extra, tree.elements(extra)),
    ])
}

fn propose_gdn_ab(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_with(tree, at, false)
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.node(at).term != Term::Stage(Stage::Mul) {
        return propose_with(tree, at, true);
    }
    if tree.lanes != 32 || !(tree.chip.starts_with("gfx11") || tree.chip.starts_with("gfx12")) {
        return None;
    }
    let decay = match_decay(tree, at)?;
    let [n, k] = tree.node(decay.wa).shape[..] else {
        return None;
    };
    let x = decay.x;
    let [rows, xk] = tree.node(x).shape[..] else {
        return None;
    };
    if rows == 0
        || n == 0
        || k == 0
        || !k.is_multiple_of(16)
        || tree.node(decay.wa).form.name() != BF16_FORM.name()
        || xk != k
        || tree.node(at).shape != [rows, n]
    {
        return None;
    }
    let (rate, wb) = tree.users(x).iter().find_map(|&t| {
        if tree.node(t).term != Term::Op(Op::Matmul)
            || tree.compute_at(t) != tree.compute_at(decay.mat)
        {
            return None;
        }
        let [mx, wb] = tree.node(t).args[..] else {
            return None;
        };
        let [width, wk] = tree.node(wb).shape[..] else {
            return None;
        };
        if mx != x
            || !tree.leaf(wb)
            || tree.node(wb).form.name() != BF16_FORM.name()
            || wk != k
            || width <= n
            || !width.is_multiple_of(n)
        {
            return None;
        }
        let [sig] = *tree.users(t) else { return None };
        let [view] = *tree.users(sig) else {
            return None;
        };
        (tree.node(sig).term == Term::Stage(Stage::Act(Act::Sigmoid))
            && matches!(tree.node(view).term, Term::Op(Op::View(View::Reshape(_))))
            && tree.node(view).shape == [rows, n, width / n]
            && view.0 < at.0)
            .then_some((view, wb))
    })?;
    make_draft(tree, rate, wb, decay, true)
}

cuda_rule!("cuda_gdn_ab", propose_gdn_ab);
rocm_rule!("rocm_gdn_ab", propose_rocm);
