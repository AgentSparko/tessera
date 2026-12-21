//! The fused low-rank gate, blend and norm site and kernel.

use tessera_graph::{Act, Op, Order, Stage};
use tessera_kernels::gate::{
    GateMatch, f32_only, match_normed, peel_mul_pair, peel_slice, row_dims,
};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::{LANES, Ported};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Step, T, Term, Tree, load_key,
};

/// The text has one entry for each rank.
const RANKS: [usize; 3] = [32, 64, 128];
/// Fewer rows run faster unfused.
const MIN_ROWS: usize = 2048;

tessera_lower::knob_table! {
    kernel "gate_mm" as PlanTune;
    min_rows = MIN_ROWS, knob 32..=8192;
    profile = 0, knob 0..=2;
}

tessera_lower::kernel_base! {
    kernel "gate_mm";
    abstract {
        name: &'static str,
        // One entry for each of `RANKS`.
        entries: [&'static str; 3],
    }
    concrete {
        // One lane group for each tile row.
        warps: GATE_MM_WARPS = 8;
        // Each lane holds four columns of a trip.
        cols: GATE_MM_COLS = 128;
        // One shared row of a trip, with padding.
        pitch: GATE_MM_PITCH = 132;
    }
}

/// The launch shape and the load read each value.
const fn required(_: &Port) -> &'static [&'static str] {
    &["warps", "cols", "pitch"]
}

const WARPS: usize = tessera_lower::module::at(&DEFINES, "warps");
const COLS: usize = tessera_lower::module::at(&DEFINES, "cols");
const PITCH: usize = tessera_lower::module::at(&DEFINES, "pitch");

fn threads(tune: Tune) -> usize {
    tune.warps() * LANES
}

/// Two gates, each with two stages of float rows.
fn group_bytes(tune: Tune) -> usize {
    2 * 2 * tune.warps() * tune.pitch() * 4
}

#[derive(Clone, Copy, Debug)]
struct GateMmNormSpec {
    rows: usize,
    width: usize,
    rank: usize,
    stride_h: usize,
    off_h: usize,
    stride_m: usize,
    off_m: usize,
    scale_a: f32,
    eps: f32,
    w_bf16: bool,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.port.name,
    sizes = [self.0.spec.rows, self.0.spec.width, self.0.spec.rank],
    work = self.0.spec.rows * self.0.spec.width * (self.0.spec.rank * 2 + 4),
    guess = GUESS * 0.5,
    accepts = gate_mm_norm_accepts,
    emits = f32_only,
    needs = self.0.port.module.needs(group_bytes(self.0.tune), threads(self.0.tune)),
    order = Order::PerConfig,
    source = self.0.port.source(self.0.tune, self.entry()),
    launches = gate_mm_norm_launches,
    load = gate_mm_norm_load,
    load_key = load_key((self.0.spec.rows, self.0.spec.width, self.0.spec.rank, self.0.spec.w_bf16, self.0.port.name, self.0.tune)),
)]
struct GateMmNorm(Ported<GateMmNormSpec, Port, Tune>);

impl GateMmNorm {
    fn entry(&self) -> &'static str {
        let i = RANKS.iter().position(|&r| r == self.0.spec.rank).unwrap();
        if self.0.tune.warps() != 4 {
            return self.0.port.entries[i];
        }
        macro_rules! r4 {
            ($p:literal) => {
                [
                    concat!($p, "32_k"),
                    concat!($p, "64_k"),
                    concat!($p, "128_k"),
                ][i]
            };
        }
        match (self.0.tune.cols(), self.0.spec.w_bf16) {
            (64, false) => r4!("cuda_gate_mm_r4_c64_f32_"),
            (64, true) => r4!("cuda_gate_mm_r4_c64_bf16_"),
            (_, false) => r4!("cuda_gate_mm_r4_c128_f32_"),
            (_, true) => r4!("cuda_gate_mm_r4_c128_bf16_"),
        }
    }
}

fn gate_mm_norm_accepts(k: &GateMmNorm, input: usize, form: &dyn Stored) -> bool {
    let expected = match input {
        0..=2 => F32_FORM,
        3 | 4 => BF16_FORM,
        5 if k.0.spec.w_bf16 => BF16_FORM,
        5 => F32_FORM,
        _ => return false,
    };
    form.name() == expected.name()
}

fn gate_mm_norm_load(k: &GateMmNorm, _: usize) -> Option<Load> {
    let s = &k.0.spec;
    let threads = threads(k.0.tune);
    let buf = (4 * s.rows * s.width) as f64;
    let (g_b, w_b) = ((4 * s.rows * s.rank) as f64, (2 * s.width * s.rank) as f64);
    let nw_b = ((if s.w_bf16 { 2 } else { 4 }) * s.width) as f64;
    let ks = s.rank / 16;
    Some(Load {
        threads: s.rows.div_ceil(k.0.tune.warps()) * threads,
        group: threads,
        trips: s.width.div_ceil(k.0.tune.cols()) as f64,
        trip: Ops {
            float: 24.0,
            int: (8 * ks + 12) as f64,
            special: 4.0,
            loads: (8 * ks + 4) as f64,
            stores: 2.0,
            shared: 10.0,
            fresh: 1.0,
            width: 16.0,
            bf16_flops: (16 * s.rank) as f64,
            ..Ops::default()
        },
        reads: vec![buf, buf, buf, g_b, w_b, w_b, nw_b],
        written: 2.0 * buf,
        flight: 256.0,
        group_bytes: group_bytes(k.0.tune) as f64,
    })
}

fn gate_mm_norm_launches(k: &GateMmNorm, step: &Step) -> Vec<Launch> {
    let s = &k.0.spec;
    let mut args: Vec<_> = (0..6).map(|i| step.read(i)).collect();
    args.extend([step.out(), Arg::value(&s.scale_a), Arg::value(&s.eps)]);
    let counts = [
        s.rows,
        s.width,
        s.stride_h,
        s.off_h,
        s.stride_m,
        s.off_m,
        usize::from(s.w_bf16),
    ];
    args.extend(counts.into_iter().map(Arg::count));
    let shape = Shape::grid((s.rows.div_ceil(k.0.tune.warps()), 1), threads(k.0.tune));
    vec![Launch { args, shape }]
}

fn peel_bf16_matmul_tanh(tree: &Tree, t: T, rows: usize, width: usize) -> Option<(T, T, usize)> {
    if tree.root(t) || tree.node(t).term != Term::Stage(Stage::Act(Act::Tanh)) {
        return None;
    }
    let mm = tree.node(t).args[0];
    let ok = !tree.root(mm) && tree.node(mm).term == Term::Op(Op::Matmul);
    if !ok || tree.compute_at(mm) != Compute::Bf16 {
        return None;
    }
    let &[g, w] = tree.node(mm).args.as_slice() else {
        return None;
    };
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let forms_ok =
        tree.node(g).form.name() == F32_FORM.name() && tree.node(w).form.name() == BF16_FORM.name();
    if !forms_ok || n != width || !RANKS.contains(&k) || tree.elements(g) != rows * k {
        return None;
    }
    Some((g, w, k))
}

/// Drafts the fused gate with `port`'s file.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let (rows, width) = row_dims(tree, at)?;
    if !width.is_multiple_of(64) {
        return None;
    }
    let len = rows * width;
    let normed = match_normed(tree, at, rows, width)?;
    let (w_norm, eps, w_bf16) = (normed.w, normed.eps, normed.w_bf16);
    let GateMatch { h, a, b, scale_a } = normed.gate;
    let ((ax, ay), (bx, by)) = (peel_mul_pair(tree, a, len)?, peel_mul_pair(tree, b, len)?);
    let fg_raw = if ax == h {
        ay
    } else if ay == h {
        ax
    } else {
        return None;
    };
    let (msg_raw, mg_raw) = if is_matmul_tanh(tree, bx) {
        (by, bx)
    } else {
        (bx, by)
    };
    let (h_src, stride_h, off_h) = peel_slice(tree, h, rows, width);
    let (m_src, stride_m, off_m) = peel_slice(tree, msg_raw, rows, width);
    if [stride_h, off_h, stride_m, off_m]
        .iter()
        .any(|v| !v.is_multiple_of(2))
    {
        return None;
    }
    let (g_f, w_fg, rank) = peel_bf16_matmul_tanh(tree, fg_raw, rows, width)?;
    let (g_m, w_mg, rank_m) = peel_bf16_matmul_tanh(tree, mg_raw, rows, width)?;
    if g_f != g_m || rank != rank_m {
        return None;
    }
    let target = crate::plan_target(tree, rows);
    let plan = PlanTune::at(&tree.knobs, target);
    if rows < plan.min_rows() {
        return None;
    }
    let mut tune = port.tune(&tree.knobs, &target);
    let profile = plan.profile();
    if matches!(profile, 1 | 2) {
        let cols = if profile == 1 { 128 } else { 64 };
        (tune.0.0[WARPS], tune.0.0[COLS], tune.0.0[PITCH]) = (Some(4), Some(cols), Some(cols + 4));
    }
    let spec = GateMmNormSpec {
        rows,
        width,
        rank,
        stride_h,
        off_h,
        stride_m,
        off_m,
        scale_a,
        eps,
        w_bf16,
    };
    let inputs = vec![h_src, m_src, g_f, w_fg, w_mg, w_norm];
    Some(Ok(vec![Draft::new(
        GateMmNorm(Ported::new(spec, port, tune)),
        inputs,
        len,
    )]))
}

fn is_matmul_tanh(tree: &Tree, t: T) -> bool {
    !tree.root(t)
        && tree.node(t).term == Term::Stage(Stage::Act(Act::Tanh))
        && !tree.root(tree.node(t).args[0])
        && tree.node(tree.node(t).args[0]).term == Term::Op(Op::Matmul)
}
