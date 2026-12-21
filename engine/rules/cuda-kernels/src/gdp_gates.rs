//! Fused CUDA GDP decay and beta projection rule.

use crate::kit::{form_bf16, kernel_file, plan_target};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{BF16_FORM, Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Step, T, Term, Tree,
    load_key,
};

const WARPS: usize = 4;
const THREADS: usize = WARPS * 32;
const MAX_SMALL_N: usize = 256;

fn strip_broadcast(tree: &Tree, mut t: T, n: usize) -> Option<T> {
    while !tree.root(t) {
        let node = tree.node(t);
        match node.term {
            Term::Op(Op::View(View::Expand { axis, .. })) => {
                let tail = node.shape.get(axis as usize + 1..)?;
                if !tail.iter().product::<usize>().is_multiple_of(n) {
                    return None;
                }
            }
            Term::Op(Op::View(View::Reshape(_))) => {}
            _ => break,
        }
        t = node.args[0];
        if node.form.name() != tree.node(t).form.name() {
            return None;
        }
    }
    (tree.node(t).shape == [n]).then_some(t)
}

fn flag(flags: u32, bit: u32) -> bool {
    ((flags >> bit) & 1) != 0
}

fn elem_bytes(bf16: bool) -> f64 {
    if bf16 { 2.0 } else { 4.0 }
}

/// Fused GDP `w_decay` + `w_beta` projection and gate activation kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_gdp_decay_beta",
    sizes = [self.rows, self.n_decay + self.n_beta, self.k],
    work = self.rows * (self.n_decay + self.n_beta) * self.k,
    guess = GUESS * 0.03,
    order = Order::PerConfig,
    accepts = gdp_accepts,
    emits = form_bf16(form) == Some(flag(self.flags, 3)),
    emits_at = gdp_emits_at,
    needs = PORT.module.needs(WARPS * self.tile_m() * 4, THREADS),
    source = PORT.source(self.tune, self.entry()),
    launches = gdp_launches,
    shape = Shape::grid((self.n_decay + self.n_beta, self.rows.div_ceil(self.tile_m())), THREADS),
    load = gdp_load,
    load_key = load_key((self.rows, self.n_decay, self.n_beta, self.k, self.flags, self.tune)),
    pdl,
)]
struct GdpDecayBeta {
    rows: usize,
    n_decay: usize,
    n_beta: usize,
    k: usize,
    decay_lower: f32,
    flags: u32,
    tune: base::Tune,
}

impl GdpDecayBeta {
    fn tile_m(self) -> usize {
        if self.rows == 1 { 1 } else { 4 }
    }

    fn entry(self) -> &'static str {
        match (self.rows == 1, flag(self.flags, 0)) {
            (true, true) => "tessera_gdp_decay_beta_m1_bf16",
            (true, false) => "tessera_gdp_decay_beta_m1_f32",
            (false, true) => "tessera_gdp_decay_beta_m4_bf16",
            (false, false) => "tessera_gdp_decay_beta_m4_f32",
        }
    }
}

fn gdp_accepts(k: &GdpDecayBeta, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(flag(k.flags, 0)),
        1 | 4 => form.name() == BF16_FORM.name(),
        2 => form_bf16(form) == Some(flag(k.flags, 1)),
        3 => form_bf16(form) == Some(flag(k.flags, 2)),
        _ => false,
    }
}

fn gdp_emits_at(k: &GdpDecayBeta, output: usize, form: &dyn Stored) -> bool {
    match output {
        0 => form_bf16(form) == Some(flag(k.flags, 3)),
        1 => form_bf16(form) == Some(flag(k.flags, 4)),
        _ => false,
    }
}

fn gdp_launches(k: &GdpDecayBeta, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out_at(0),
        step.out_at(1),
        Arg::count(k.rows),
        Arg::count(k.n_decay),
        Arg::count(k.n_beta),
        Arg::count(k.k),
        Arg::value(&k.decay_lower),
        Arg::value(&k.flags),
    ];
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn gdp_load(k: &GdpDecayBeta, _: usize) -> Option<Load> {
    let total_n = k.n_decay + k.n_beta;
    let tm = k.tile_m();
    let groups = total_n * k.rows.div_ceil(tm);
    let x_b = elem_bytes(flag(k.flags, 0));
    let reads = vec![
        (k.rows * k.k) as f64 * x_b,
        (2 * k.n_decay * k.k) as f64,
        k.n_decay as f64 * elem_bytes(flag(k.flags, 1)),
        k.n_decay as f64 * elem_bytes(flag(k.flags, 2)),
        (2 * k.n_beta * k.k) as f64,
    ];
    let active = k.rows as f64 / k.rows.div_ceil(tm) as f64;
    let loads = 1.0 + 2.0 * active;
    let written = (k.rows * k.n_decay) as f64 * elem_bytes(flag(k.flags, 3))
        + (k.rows * k.n_beta) as f64 * elem_bytes(flag(k.flags, 4));
    let trips = k.k.div_ceil(THREADS * 8) as f64;
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        trip: Ops {
            float: 8.0 * active,
            int: 4.0 + tm as f64,
            loads,
            width: (16.0 + active * 8.0 * x_b) / loads,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written,
        flight: 512.0,
        group_bytes: (WARPS * tm * 4) as f64,
    })
}

fn is_private(tree: &Tree, t: T) -> bool {
    !tree.root(t) && !tree.outputs.iter().any(|(o, _)| *o == t) && !tree.appends(t)
}

/// Peels optional `Shift(lb) <- Relu <- Shift(-lb)` lower clamp.
fn peel_lower_clamp(tree: &Tree, at: T) -> (T, Option<f32>) {
    let n0 = tree.node(at);
    let Term::Stage(Stage::Shift(lb)) = n0.term else {
        return (at, None);
    };
    let r = n0.args[0];
    if !is_private(tree, r) || tree.node(r).term != Term::Stage(Stage::Act(Act::Relu)) {
        return (at, None);
    }
    let s = tree.node(r).args[0];
    if !is_private(tree, s) {
        return (at, None);
    }
    if let Term::Stage(Stage::Shift(neg_lb)) = tree.node(s).term
        && lb.is_finite()
        && neg_lb == -lb
    {
        return (tree.node(s).args[0], Some(lb));
    }
    (at, None)
}

/// Matches `Scale(-1.0)(Exp(a_log))` behind broadcast views, returning `(a_log, a_neg_bf16)`.
fn match_a_neg(tree: &Tree, t: T, n_decay: usize) -> Option<(T, bool)> {
    let s = strip_broadcast(tree, t, n_decay)?;
    let sn = tree.node(s);
    let Term::Stage(Stage::Scale(sc)) = sn.term else {
        return None;
    };
    if sc != -1.0 || sn.shape != [n_decay] {
        return None;
    }
    let scale_bf16 = form_bf16(sn.form)?;
    let e = sn.args[0];
    if tree.root(e) || tree.node(e).term != Term::Stage(Stage::Act(Act::Exp)) {
        return None;
    }
    let a_neg_bf16 = form_bf16(tree.node(e).form)? || scale_bf16;
    let a_log = tree.node(e).args[0];
    (tree.node(a_log).shape == [n_decay]).then_some((a_log, a_neg_bf16))
}

struct DecayMatch {
    x: T,
    w_decay: T,
    dt_bias: T,
    a_log: T,
    rows: usize,
    n_decay: usize,
    k: usize,
    x_bf16: bool,
    dt_bias_bf16: bool,
    a_log_bf16: bool,
    mat_dec_bf16: bool,
    add_bf16: bool,
    sp_bf16: bool,
    a_neg_bf16: bool,
    decay_lower: Option<f32>,
    clamp_flags: u32,
}

fn match_decay(tree: &Tree, at: T) -> Option<DecayMatch> {
    let (mul_t, decay_lower) = peel_lower_clamp(tree, at);
    let mut clamp_flags = 0;
    if decay_lower.is_some() {
        let relu = tree.node(at).args[0];
        let shift = tree.node(relu).args[0];
        for (bit, t) in [mul_t, shift, relu].into_iter().enumerate() {
            clamp_flags |= u32::from(form_bf16(tree.node(t).form)?) << (11 + bit);
        }
    }
    let mn = tree.node(mul_t);
    if mn.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [a, b] = mn.args[..] else {
        return None;
    };
    for (sp_t, aneg_t) in [(a, b), (b, a)] {
        if !is_private(tree, sp_t) {
            continue;
        }
        let spn = tree.node(sp_t);
        if spn.term != Term::Stage(Stage::Act(Act::Softplus)) {
            continue;
        }
        let Some(sp_bf16) = form_bf16(spn.form) else {
            continue;
        };
        let add_t = spn.args[0];
        if !is_private(tree, add_t) || tree.node(add_t).term != Term::Stage(Stage::Add) {
            continue;
        }
        let Some(add_bf16) = form_bf16(tree.node(add_t).form) else {
            continue;
        };
        let [u, v] = tree.node(add_t).args[..] else {
            continue;
        };
        for (mat_t, bias_t) in [(u, v), (v, u)] {
            if !is_private(tree, mat_t) || tree.node(mat_t).term != Term::Op(Op::Matmul) {
                continue;
            }
            let Some(mat_dec_bf16) = form_bf16(tree.node(mat_t).form) else {
                continue;
            };
            let [x, w_decay] = tree.node(mat_t).args[..] else {
                continue;
            };
            if !tree.leaf(w_decay) || tree.node(w_decay).form.name() != BF16_FORM.name() {
                continue;
            }
            let [n_decay, k] = tree.node(w_decay).shape[..] else {
                continue;
            };
            if n_decay == 0
                || n_decay > MAX_SMALL_N
                || k == 0
                || !k.is_multiple_of(8)
                || tree.node(x).shape.last() != Some(&k)
                || tree.node(at).shape.last() != Some(&n_decay)
            {
                continue;
            }
            let elems_x = tree.elements(x);
            if elems_x == 0 || !elems_x.is_multiple_of(k) {
                continue;
            }
            let rows = elems_x / k;
            if rows > 32
                || tree.elements(at) != rows * n_decay
                || tree.compute_at(mat_t) == Compute::Exact
            {
                continue;
            }
            let Some(dt_bias) = strip_broadcast(tree, bias_t, n_decay) else {
                continue;
            };
            let Some((a_log, a_neg_bf16)) = match_a_neg(tree, aneg_t, n_decay) else {
                continue;
            };
            let Some(x_bf16) = form_bf16(tree.node(x).form) else {
                continue;
            };
            let Some(dt_bias_bf16) = form_bf16(tree.node(dt_bias).form) else {
                continue;
            };
            let Some(a_log_bf16) = form_bf16(tree.node(a_log).form) else {
                continue;
            };
            return Some(DecayMatch {
                x,
                w_decay,
                dt_bias,
                a_log,
                rows,
                n_decay,
                k,
                x_bf16,
                dt_bias_bf16,
                a_log_bf16,
                mat_dec_bf16,
                add_bf16,
                sp_bf16,
                a_neg_bf16,
                decay_lower,
                clamp_flags,
            });
        }
    }
    None
}

struct BetaMatch {
    out: T,
    w_beta: T,
    n_beta: usize,
    mat_beta_bf16: bool,
    y_beta_bf16: bool,
}

fn find_sibling_beta(tree: &Tree, at: T, dm: &DecayMatch) -> Option<BetaMatch> {
    let mut prev = None;
    for &u in tree.users(dm.x) {
        if Some(u) == prev || u.0 >= at.0 {
            continue;
        }
        prev = Some(u);
        let un = tree.node(u);
        if un.term != Term::Op(Op::Matmul)
            || un.args.first() != Some(&dm.x)
            || !is_private(tree, u)
            || tree.compute_at(u) == Compute::Exact
        {
            continue;
        }
        let w_beta = un.args[1];
        if w_beta == dm.w_decay
            || !tree.leaf(w_beta)
            || tree.node(w_beta).form.name() != BF16_FORM.name()
        {
            continue;
        }
        let [n_beta, k] = tree.node(w_beta).shape[..] else {
            continue;
        };
        if n_beta == 0 || n_beta > MAX_SMALL_N || k != dm.k || tree.elements(u) != dm.rows * n_beta
        {
            continue;
        }
        let Some(mat_beta_bf16) = form_bf16(un.form) else {
            continue;
        };
        let &[sig_t] = tree.users(u) else {
            continue;
        };
        if tree.node(sig_t).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
            continue;
        }
        // Allow single-user shape-preserving reshape on `sig_t`.
        let out = match tree.users(sig_t) {
            &[r] if !tree.outputs.iter().any(|(o, _)| *o == sig_t)
                && !tree.appends(sig_t)
                && matches!(tree.node(r).term, Term::Op(Op::View(View::Reshape(_))))
                && tree.elements(r) == dm.rows * n_beta
                && tree.node(r).form.name() == tree.node(sig_t).form.name() =>
            {
                r
            }
            _ => sig_t,
        };
        if out.0 >= at.0
            || tree.outputs.iter().any(|(o, _)| *o == out)
            || tree.appends(out)
            || tree.users(out).iter().any(|&usr| usr.0 <= at.0)
        {
            continue;
        }
        let Some(y_beta_bf16) = form_bf16(writable(tree.node(out).form)) else {
            continue;
        };
        return Some(BetaMatch {
            out,
            w_beta,
            n_beta,
            mat_beta_bf16,
            y_beta_bf16,
        });
    }
    None
}

fn check(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    if tree.compute_at(at) == Compute::Exact {
        return None;
    }
    let y_dec_bf16 = form_bf16(writable(tree.node(at).form))?;
    let dm = match_decay(tree, at)?;
    let bm = find_sibling_beta(tree, at, &dm)?;
    let _ = (
        u32::try_from(dm.rows).ok()?,
        u32::try_from(dm.n_decay + bm.n_beta).ok()?,
        u32::try_from(dm.k.checked_add(THREADS * 8 - 1)?).ok()?,
    );
    let mut flags = dm.clamp_flags;
    for (bit, on) in [
        (0, dm.x_bf16),
        (1, dm.dt_bias_bf16),
        (2, dm.a_log_bf16),
        (3, y_dec_bf16),
        (4, bm.y_beta_bf16),
        (5, dm.mat_dec_bf16),
        (6, dm.add_bf16),
        (7, dm.sp_bf16),
        (8, dm.a_neg_bf16),
        (9, bm.mat_beta_bf16),
        (10, dm.decay_lower.is_some()),
    ] {
        if on {
            flags |= 1u32 << bit;
        }
    }
    let tune = port.tune(&tree.knobs, &plan_target(tree, dm.rows));
    let kernel = GdpDecayBeta {
        rows: dm.rows,
        n_decay: dm.n_decay,
        n_beta: bm.n_beta,
        k: dm.k,
        decay_lower: dm.decay_lower.unwrap_or(0.0),
        flags,
        tune,
    };
    let reads = [dm.x, dm.w_decay, dm.dt_bias, dm.a_log, bm.w_beta].map(Read::Node);
    let draft = Draft::new(kernel, reads, dm.rows * dm.n_decay).also(bm.out, dm.rows * bm.n_beta);
    Some(Ok(vec![draft]))
}

kernel_file! {
    kernel = "gdp_gates",
    file = "gdp_gates.cu",
    rule = "cuda_gdp_decay_beta",
    check = check,
    concrete {
        warps: GDP_WARPS = 4;
        min_blocks: GDP_MIN_BLOCKS = 4, knob 1..=8;
    }
}
