//! Native ROCm wave32 Gated DeltaNet ragged recurrence and WY rules.

use tessera_attention::hand::{DeltaKernels, propose_delta_with};
use tessera_device::{ROCM_LACKS, cuda_prefixed, f32_only, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source, Step, T,
    Term, Tree, plan_target, sites,
};

const KERNEL: &str = include_str!("delta.cu");
const DELTA_LOCAL: &[(&str, &str)] = &[("delta_wy.cuh", include_str!("delta_wy.cuh"))];
const THREADS: usize = 128;
const NG_THREADS: usize = 256;
const NG_SMEM: usize = 25_348;
const CONV_V_WARPS: usize = NG_THREADS / 32 - 2;
const CONV_SMEM: usize = (2 + CONV_V_WARPS) * 128 * 4 + 164;
const WY_THREADS: usize = 256;
const WY_MIN_ROWS: usize = 32;
const WY128_SMEM: usize = 60_096;
const WY64_SMEM: usize = 43_712;
const WY_NG_SMEM: usize = 60_608;

tessera_device::device_module!(
    pub(crate) rocm_delta_source = Rocm("rocm_delta.kernel", KERNEL, DELTA_LOCAL)
);

tessera_kernel_registry::knob_table! {
    kernel "rocm_delta_rows";
    dec_max_rows = 16, knob 0..=16;
    wy_min_rows = WY_MIN_ROWS, knob 17..=65536;
    wy_ng_fuse = 1, knob 0..=1;
    conv_fuse = 1, knob 0..=1;
    conv_max_rows = 16, knob 0..=16;
    waves_per_eu, knob 1..=7, unset;
}

fn rocm_delta_waves_cap(chip: &str) -> usize {
    if chip.starts_with("gfx11") { 7 } else { 5 }
}

fn rocm_delta(entry: &'static str) -> Source {
    Source::rocm(rocm_delta_source(), entry)
}

fn rocm_delta_with(entry: &'static str, waves: Option<usize>) -> Source {
    let waves = waves.map(|v| ("ROCM_DELTA_WAVES", v));
    Source::rocm(cuda_prefixed(rocm_delta_source(), waves), entry)
}

static ROCM_DELTA: DeltaKernels = DeltaKernels {
    name: "rocm_delta_rows",
    source: rocm_delta,
    lacks: ROCM_LACKS,
    guess: GUESS * 0.25,
    entries: ["rocm_delta_dec_128", "rocm_delta_128", "rocm_delta_64"],
    groups: [[THREADS, 64], [THREADS, 32]],
};

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_delta_rows",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.125,
    accepts = wy_accepts,
    emits = f32_only,
    needs = wy_needs(self.v_tile),
    order = Order::PerConfig,
    source = rocm_delta(if self.v_tile == 64 { "rocm_delta_wy64" } else { "rocm_delta_wy128" }),
    launches = wy_launches,
    commit = wy_commit,
    no_spare,
)]
struct RocmDeltaWy {
    site: sites::Delta,
    keeping: Keeping,
    v_tile: usize,
}

fn wy_accepts(_: &RocmDeltaWy, input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn wy_needs(v_tile: usize) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: if v_tile == 64 { WY64_SMEM } else { WY128_SMEM },
        group_threads: WY_THREADS,
        tile: true,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn wy_launches(k: &RocmDeltaWy, step: &Step) -> Vec<Launch> {
    let site = &k.site;
    let mut args = Vec::with_capacity(17);
    for idx in 0..8 {
        args.push(step.read(idx));
    }
    args.push(step.out());
    args.push(k.keeping.keep(step));
    args.push(Arg::value(&site.scale));
    for dim in [site.seqs, site.heads, site.kv_heads, site.width] {
        args.push(Arg::count(dim));
    }
    args.push(Arg::size(k.keeping.rows(site.rows)));
    args.push(Arg::count(usize::from(k.keeping != Keeping::Peeks)));
    let shape = Shape::Grid {
        across: site.seqs * site.heads * (site.width / k.v_tile),
        down: 1,
        threads: WY_THREADS,
    };
    vec![Launch { args, shape }]
}

fn wy_commit(k: &RocmDeltaWy) -> Option<KernelRef> {
    k.keeping.twin(|keeping| RocmDeltaWy { keeping, ..*k })
}

fn propose_rocm_delta(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_delta_with(
        &ROCM_DELTA,
        tree,
        at,
        |rows| {
            let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
            let waves = tune
                .waves_per_eu()
                .map(|w| w.min(rocm_delta_waves_cap(&tree.chip)));
            (tune.dec_max_rows(), waves)
        },
        Some(rocm_delta_with),
    )
}

fn propose_rocm_delta_wy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    if site.vector_decay
        || site.householder != 1
        || site.key_width != 128
        || site.width == 0
        || site.kv_heads == 0
    {
        return None;
    }
    if !site.width.is_multiple_of(128) {
        return None;
    }
    let plan = plan_target(tree, site.rows.most());
    let wy_min = Tune::at(&tree.knobs, plan).wy_min_rows();
    if site.rows.most() < wy_min {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    for r in site.reads {
        if tree.node(r).form.name() != "f32" {
            return None;
        }
    }
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let base_ctas = site.seqs * site.heads * (site.width / 128);
    let v_tile = if tree.chip.starts_with("gfx12") && base_ctas < 64 {
        64
    } else {
        128
    };
    let kernel = RocmDeltaWy {
        site,
        keeping: tree.keeping(),
        v_tile,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

#[derive(Clone, Copy, Debug)]
struct AbFuse {
    bias_bf16: bool,
    alog_bf16: bool,
    decay_scale: f32,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_delta_ng",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = if self.ab.is_some() { GUESS * 0.10 } else { GUESS * 0.125 },
    accepts = ng_accepts,
    emits = f32_only,
    needs = ng_needs(if self.wy { WY_NG_SMEM } else { NG_SMEM }, self.wy),
    order = Order::PerConfig,
    source = if self.wy {
        rocm_delta("rocm_delta_wyng128")
    } else {
        rocm_delta_with("rocm_delta_ng128", self.waves)
    },
    launches = ng_launches,
    commit = ng_commit,
    no_spare,
)]
struct RocmDeltaNg {
    site: sites::Delta,
    keeping: Keeping,
    eps: f32,
    silu: bool,
    w_bf16: bool,
    waves: Option<usize>,
    ab: Option<AbFuse>,
    wy: bool,
}

fn form_is_bf16(bf16: bool) -> &'static str {
    if bf16 { "bf16" } else { "f32" }
}

fn ab_bits(ab: Option<AbFuse>) -> (f32, usize) {
    match ab {
        Some(ab) => (
            ab.decay_scale,
            4usize | (usize::from(ab.bias_bf16) << 3) | (usize::from(ab.alog_bf16) << 4),
        ),
        None => (0.0f32, 0usize),
    }
}

fn ng_accepts_core(w_bf16: bool, ab: Option<AbFuse>, input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        7 => form.name() == form_is_bf16(w_bf16),
        9 if ab.is_some() => form.name() == form_is_bf16(ab.unwrap().bias_bf16),
        10 if ab.is_some() => form.name() == form_is_bf16(ab.unwrap().alog_bf16),
        _ => form.name() == "f32",
    }
}

fn ng_accepts(k: &RocmDeltaNg, input: usize, form: &dyn Stored) -> bool {
    ng_accepts_core(k.w_bf16, k.ab, input, form)
}

fn ng_needs(group_bytes: usize, tile: bool) -> Needs {
    Needs {
        lanes: 32,
        group_bytes,
        group_threads: NG_THREADS,
        tile,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn ng_launches(k: &RocmDeltaNg, step: &Step) -> Vec<Launch> {
    let site = &k.site;
    let mut args = Vec::with_capacity(24);
    for idx in 0..7 {
        args.push(step.read(idx));
    }
    let state_idx = if k.ab.is_some() { 11 } else { 9 };
    args.push(step.read(state_idx));
    args.push(step.read(7));
    args.push(step.read(8));
    if k.ab.is_some() {
        args.push(step.read(9));
        args.push(step.read(10));
    } else {
        args.push(step.read(7));
        args.push(step.read(7));
    }
    args.push(step.out());
    args.push(k.keeping.keep(step));
    args.push(Arg::value(&site.scale));
    for dim in [site.seqs, site.heads, site.kv_heads, site.width] {
        args.push(Arg::count(dim));
    }
    args.push(Arg::size(k.keeping.rows(site.rows)));
    args.push(Arg::count(usize::from(k.keeping != Keeping::Peeks)));
    args.push(Arg::value(&k.eps));
    let (decay_scale, ab_flags) = ab_bits(k.ab);
    args.push(Arg::value(&decay_scale));
    let flags = usize::from(k.silu) | (usize::from(k.w_bf16) << 1) | ab_flags;
    args.push(Arg::count(flags));
    let shape = Shape::Grid {
        across: site.seqs * site.heads,
        down: 1,
        threads: NG_THREADS,
    };
    vec![Launch { args, shape }]
}

fn ng_commit(k: &RocmDeltaNg) -> Option<KernelRef> {
    k.keeping.twin(|keeping| RocmDeltaNg { keeping, ..*k })
}

fn peel_reshapes(tree: &Tree, mut t: T, len: usize) -> T {
    while !tree.root(t)
        && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_))))
        && tree.elements(tree.node(t).args[0]) == len
    {
        t = tree.node(t).args[0];
    }
    t
}

fn peel_bcast(tree: &Tree, mut t: T) -> T {
    while !tree.root(t)
        && matches!(
            tree.node(t).term,
            Term::Op(Op::View(View::Expand { .. } | View::Reshape(_)))
        )
    {
        t = tree.node(t).args[0];
    }
    t
}

fn plain_bf16(form: &'static dyn Stored) -> Option<bool> {
    match plain(form).name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn only_use(tree: &Tree, t: T) -> bool {
    let uses = ((t.0 + 1)..tree.len() as u32)
        .filter(|&u| tree.node(T(u)).args.contains(&t))
        .count();
    uses == 1 && !tree.outputs.iter().any(|(o, _)| *o == t)
}

fn match_ab(tree: &Tree, decay_t: T, rate_t: T, heads: usize) -> Option<(T, T, T, T, AbFuse)> {
    if tree.root(decay_t)
        || tree.root(rate_t)
        || !only_use(tree, decay_t)
        || !only_use(tree, rate_t)
    {
        return None;
    }
    if tree.node(rate_t).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let &[b_raw] = tree.node(rate_t).args.as_slice() else {
        return None;
    };
    if tree.node(b_raw).form.name() != "f32" || tree.elements(b_raw) != tree.elements(rate_t) {
        return None;
    }
    let Term::Stage(Stage::Scale(decay_scale)) = tree.node(decay_t).term else {
        return None;
    };
    if !decay_scale.is_finite() {
        return None;
    }
    let mul_t = tree.node(decay_t).args[0];
    if tree.root(mul_t) || tree.node(mul_t).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let &[m0, m1] = tree.node(mul_t).args.as_slice() else {
        return None;
    };
    let (e0, e1) = (peel_bcast(tree, m0), peel_bcast(tree, m1));
    let (sp_t, exp_t) = match (&tree.node(m0).term, &tree.node(e1).term) {
        (Term::Stage(Stage::Act(Act::Softplus)), Term::Stage(Stage::Act(Act::Exp))) => (m0, e1),
        _ => match (&tree.node(m1).term, &tree.node(e0).term) {
            (Term::Stage(Stage::Act(Act::Softplus)), Term::Stage(Stage::Act(Act::Exp))) => (m1, e0),
            _ => return None,
        },
    };
    if tree.root(sp_t) {
        return None;
    }
    let a_log = peel_bcast(tree, tree.node(exp_t).args[0]);
    let alog_bf16 = plain_bf16(tree.node(a_log).form)?;
    if tree.elements(a_log) != heads {
        return None;
    }
    let add_t = tree.node(sp_t).args[0];
    if tree.root(add_t) || tree.node(add_t).term != Term::Stage(Stage::Add) {
        return None;
    }
    let &[u0, u1] = tree.node(add_t).args.as_slice() else {
        return None;
    };
    let d_len = tree.elements(decay_t);
    for (cand_a, cand_b) in [(u0, u1), (u1, u0)] {
        let dt_bias = peel_bcast(tree, cand_b);
        let Some(bias_bf16) = plain_bf16(tree.node(dt_bias).form) else {
            continue;
        };
        if tree.elements(dt_bias) == heads
            && tree.elements(cand_a) == d_len
            && tree.node(cand_a).form.name() == "f32"
        {
            return Some((
                cand_a,
                b_raw,
                dt_bias,
                a_log,
                AbFuse {
                    bias_bf16,
                    alog_bf16,
                    decay_scale,
                },
            ));
        }
    }
    None
}

struct NgHead {
    site: sites::Delta,
    state: u32,
    slots: T,
    positions: T,
    w: T,
    z: T,
    eps: f32,
    silu: bool,
    w_bf16: bool,
    waves: Option<usize>,
    conv_max_rows: usize,
    wy: bool,
}

fn match_ng_head(tree: &Tree, at: T) -> Option<NgHead> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) || node.form.name() != "f32" {
        return None;
    }
    let &[a, b] = node.args.as_slice() else {
        return None;
    };
    let len = tree.elements(at);
    if a == b || len == 0 {
        return None;
    }
    for (norm_t, gate_t) in [(a, b), (b, a)] {
        if tree.root(norm_t) || tree.root(gate_t) {
            continue;
        }
        let (n_node, g_node) = (tree.node(norm_t), tree.node(gate_t));
        let Term::Stage(Stage::RmsNorm { eps }) = n_node.term else {
            continue;
        };
        let Term::Stage(Stage::Act(act)) = g_node.term else {
            continue;
        };
        if !eps.is_finite()
            || eps < 0.0
            || n_node.form.name() != "f32"
            || !matches!(act, Act::Sigmoid | Act::Silu)
            || g_node.form.name() != "f32"
        {
            continue;
        }
        let (&[x_raw, w], &[z_raw]) = (n_node.args.as_slice(), g_node.args.as_slice()) else {
            continue;
        };
        let delta_t = peel_reshapes(tree, x_raw, len);
        if !only_use(tree, delta_t) || tree.node(delta_t).form.name() != "f32" {
            continue;
        }
        let Some(site) = tree.site::<sites::Delta>(delta_t) else {
            continue;
        };
        if site.vector_decay
            || site.householder != 1
            || site.key_width != 128
            || site.width != 128
            || site.kv_heads == 0
            || site.out() != len
        {
            continue;
        }
        let tune = Tune::at(&tree.knobs, plan_target(tree, site.rows.most()));
        let wy = if site.rows.most() <= tune.dec_max_rows() {
            false
        } else if site.rows.most() >= tune.wy_min_rows() && tune.wy_ng_fuse() != 0 {
            true
        } else {
            continue;
        };
        let Some((state, [slots, positions])) = site.state else {
            continue;
        };
        let Some(w_bf16) = plain_bf16(tree.node(w).form) else {
            continue;
        };
        let z = peel_reshapes(tree, z_raw, len);
        if tree.elements(w) != 128 || tree.elements(z) != len || tree.node(z).form.name() != "f32" {
            continue;
        }
        let (waves, conv_max_rows) = if wy {
            (None, 0)
        } else {
            let waves = tune
                .waves_per_eu()
                .map(|v| v.min(rocm_delta_waves_cap(&tree.chip)));
            let conv = if tune.conv_fuse() != 0 {
                tune.conv_max_rows()
            } else {
                0
            };
            (waves, conv)
        };
        return Some(NgHead {
            site,
            state,
            slots,
            positions,
            w,
            z,
            eps,
            silu: act == Act::Silu,
            w_bf16,
            waves,
            conv_max_rows,
            wy,
        });
    }
    None
}

fn propose_delta_ng(tree: &Tree, at: T, fuse_ab: bool) -> Option<Vec<Draft>> {
    let h = match_ng_head(tree, at)?;
    if h.site
        .reads
        .iter()
        .any(|&r| tree.node(r).form.name() != "f32")
    {
        return None;
    }
    let mut reads: Vec<Read> = h.site.reads.into_iter().map(Read::Node).collect();
    reads.extend([
        Read::Node(h.slots),
        Read::Node(h.positions),
        Read::Node(h.w),
        Read::Node(h.z),
        Read::Kept(h.state),
    ]);
    let plain_k = RocmDeltaNg {
        site: h.site,
        keeping: tree.keeping(),
        eps: h.eps,
        silu: h.silu,
        w_bf16: h.w_bf16,
        waves: h.waves,
        ab: None,
        wy: h.wy,
    };
    if fuse_ab {
        let (a_raw, b_raw, dt_bias, a_log, ab) =
            match_ab(tree, h.site.reads[3], h.site.reads[4], h.site.heads)?;
        reads[3] = Read::Node(a_raw);
        reads[4] = Read::Node(b_raw);
        let kept = reads.pop().unwrap();
        reads.extend([Read::Node(dt_bias), Read::Node(a_log), kept]);
        return Some(vec![Draft::new(
            RocmDeltaNg {
                ab: Some(ab),
                ..plain_k
            },
            reads,
            h.site.out(),
        )]);
    }
    Some(vec![Draft::new(plain_k, reads, h.site.out())])
}

fn propose_rocm_delta_ng(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_delta_ng(tree, at, false)
}

fn propose_rocm_delta_ab(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_delta_ng(tree, at, true)
}

#[derive(Clone, Copy, Debug)]
struct ConvArm {
    x: T,
    w: T,
    state: u32,
    w_bf16: bool,
    eps: f32,
    scale: f32,
}

fn match_conv_arm(tree: &Tree, at: T, slots: T, pos: T, rms: bool) -> Option<ConvArm> {
    let mut cur = at;
    let mut scale = 1.0f32;
    let mut eps = 0.0f32;
    if rms {
        if !tree.root(cur)
            && only_use(tree, cur)
            && let Term::Stage(Stage::Scale(s)) = tree.node(cur).term
        {
            if !s.is_finite() || tree.node(cur).form.name() != "f32" {
                return None;
            }
            scale = s;
            cur = tree.node(cur).args[0];
        }
        if tree.root(cur) || !only_use(tree, cur) || tree.node(cur).form.name() != "f32" {
            return None;
        }
        let Term::Stage(Stage::Rms { eps: e }) = tree.node(cur).term else {
            return None;
        };
        if !e.is_finite() || e < 0.0 || tree.node(cur).shape.last() != Some(&128) {
            return None;
        }
        eps = e;
        cur = tree.node(cur).args[0];
    }
    while !tree.root(cur)
        && only_use(tree, cur)
        && matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_))))
    {
        if tree.node(cur).form.name() != "f32" {
            return None;
        }
        cur = tree.node(cur).args[0];
    }
    if tree.root(cur)
        || !only_use(tree, cur)
        || tree.node(cur).term != Term::Stage(Stage::Act(Act::Silu))
        || tree.node(cur).form.name() != "f32"
    {
        return None;
    }
    let conv_t = tree.node(cur).args[0];
    if !only_use(tree, conv_t) {
        return None;
    }
    let cn = tree.node(conv_t);
    let Term::Op(Op::Conv(c)) = cn.term else {
        return None;
    };
    let state = c.state?;
    if c.dilation != 1 || cn.form.name() != "f32" || cn.shape.len() != 2 {
        return None;
    }
    let [x, w, sl, po] = cn.args[..] else {
        return None;
    };
    if sl != slots || po != pos || tree.node(x).form.name() != "f32" {
        return None;
    }
    if tree.node(w).shape != [cn.shape[1], 4] {
        return None;
    }
    let w_bf16 = plain_bf16(tree.node(w).form)?;
    Some(ConvArm {
        x,
        w,
        state,
        w_bf16,
        eps,
        scale,
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_delta_conv",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.08,
    accepts = conv_accepts,
    emits = f32_only,
    needs = ng_needs(CONV_SMEM, false),
    order = Order::PerConfig,
    source = rocm_delta_with("rocm_delta_conv128", self.waves),
    launches = conv_launches,
    no_spare,
)]
struct RocmDeltaConv {
    site: sites::Delta,
    eps: f32,
    silu: bool,
    w_bf16: bool,
    conv_bf16: bool,
    waves: Option<usize>,
    ab: Option<AbFuse>,
    q_eps: f32,
    q_scale: f32,
    k_eps: f32,
    k_scale: f32,
}

fn conv_accepts(k: &RocmDeltaConv, input: usize, form: &dyn Stored) -> bool {
    let off = if k.ab.is_some() { 2 } else { 0 };
    if input >= 9 + off && input <= 11 + off {
        return form.name() == form_is_bf16(k.conv_bf16);
    }
    ng_accepts_core(k.w_bf16, k.ab, input, form)
}

fn conv_launches(k: &RocmDeltaConv, step: &Step) -> Vec<Launch> {
    let s = &k.site;
    let mut args = Vec::with_capacity(31);
    for idx in 0..9 {
        args.push(step.read(idx));
    }
    let off = if k.ab.is_some() { 2 } else { 0 };
    let (b_idx, a_idx) = if k.ab.is_some() { (9, 10) } else { (7, 7) };
    args.extend([step.read(b_idx), step.read(a_idx)]);
    for idx in 0..7 {
        args.push(step.read(9 + off + idx));
    }
    args.push(step.out());
    let (decay_scale, ab_flags) = ab_bits(k.ab);
    for v in [
        s.scale,
        k.eps,
        decay_scale,
        k.q_eps,
        k.q_scale,
        k.k_eps,
        k.k_scale,
    ] {
        args.push(Arg::value(&v));
    }
    for dim in [s.seqs, s.heads, s.kv_heads] {
        args.push(Arg::count(dim));
    }
    args.push(Arg::size(s.rows));
    let flags = usize::from(k.silu)
        | (usize::from(k.w_bf16) << 1)
        | ab_flags
        | (usize::from(k.conv_bf16) << 5);
    args.push(Arg::count(flags));
    let shape = Shape::Grid {
        across: s.seqs * s.kv_heads,
        down: 1,
        threads: NG_THREADS,
    };
    vec![Launch { args, shape }]
}

fn propose_rocm_delta_conv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.keeping() != Keeping::Stores {
        return None;
    }
    let h = match_ng_head(tree, at)?;
    let s = h.site;
    if h.wy
        || s.rows.most() > h.conv_max_rows
        || !s.heads.is_multiple_of(s.kv_heads)
        || s.heads / s.kv_heads > CONV_V_WARPS
    {
        return None;
    }
    let cq = match_conv_arm(tree, s.reads[0], h.slots, h.positions, true)?;
    let ck = match_conv_arm(tree, s.reads[1], h.slots, h.positions, true)?;
    let cv = match_conv_arm(tree, s.reads[2], h.slots, h.positions, false)?;
    if cq.w_bf16 != ck.w_bf16 || cq.w_bf16 != cv.w_bf16 {
        return None;
    }
    let sts = [cq.state, ck.state, cv.state, h.state];
    if (0..4).any(|i| ((i + 1)..4).any(|j| sts[i] == sts[j])) {
        return None;
    }
    let (d_in, r_in, ab) = match match_ab(tree, s.reads[3], s.reads[4], s.heads) {
        Some((a_raw, b_raw, dt_bias, a_log, ab)) => (a_raw, b_raw, Some((dt_bias, a_log, ab))),
        None => (s.reads[3], s.reads[4], None),
    };
    let mut reads = vec![
        Read::Node(cq.x),
        Read::Node(ck.x),
        Read::Node(cv.x),
        Read::Node(d_in),
        Read::Node(r_in),
        Read::Node(h.slots),
        Read::Node(h.positions),
        Read::Node(h.w),
        Read::Node(h.z),
    ];
    let ab_spec = ab.map(|(dt_bias, a_log, ab)| {
        reads.extend([Read::Node(dt_bias), Read::Node(a_log)]);
        ab
    });
    reads.extend([
        Read::Node(cq.w),
        Read::Node(ck.w),
        Read::Node(cv.w),
        Read::Kept(cq.state),
        Read::Kept(ck.state),
        Read::Kept(cv.state),
        Read::Kept(h.state),
    ]);
    let kernel = RocmDeltaConv {
        site: s,
        eps: h.eps,
        silu: h.silu,
        w_bf16: h.w_bf16,
        conv_bf16: cq.w_bf16,
        waves: h.waves,
        ab: ab_spec,
        q_eps: cq.eps,
        q_scale: cq.scale,
        k_eps: ck.eps,
        k_scale: ck.scale,
    };
    Some(vec![Draft::new(kernel, reads, s.out())])
}

rocm_rule!("rocm_delta", propose_rocm_delta);
rocm_rule!("rocm_delta_ng", propose_rocm_delta_ng);
rocm_rule!("rocm_delta_ab", propose_rocm_delta_ab);
rocm_rule!("rocm_delta_conv", propose_rocm_delta_conv);
rocm_rule!("rocm_delta_wy", propose_rocm_delta_wy);
