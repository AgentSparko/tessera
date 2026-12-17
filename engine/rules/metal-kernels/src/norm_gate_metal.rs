//! Fused Metal RMSNorm with trailing SiLU or Sigmoid gate.

use crate::form_bf16;
use tessera_graph::{Order, Stage};
use tessera_lower::form::{F32_FORM, Load as Stored, metal_code, plain, writable};
use tessera_lower::{
    Arg, Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree,
    define_prefix, load_key, plan_target, prefixed,
};

const LANES: usize = 32;
const SMALL_ROWS: usize = 256;

tessera_kernel_registry::knob_table! {
    kernel "norm_post_metal" as PostTune;
    enable = 1, knob 0..=1;
    small_rows = 256, knob 0..=1024;
}

crate::metal_module! {
    kernel = "norm_gate_metal",
    file = "norm_gate_metal.metal",
    rule = "metal_norm_gate",
    check = propose,
    define = lanes: MNG_LANES = 32,
}

tessera_composites::want! {
    const SIGMOID = "metal_norm_gate" reads "norm_sigmoid_gate" {
        inputs: ["x", "w", "z"],
        outputs: ["y"],
        values: ["eps"],
        taps: ["norm", "gate"],
        bodies: [0x26a9_0ef3_d21b_c312],
    }
}

tessera_composites::want! {
    const SILU = "metal_norm_gate" reads "norm_silu_gate" {
        inputs: ["x", "w", "z"],
        outputs: ["y"],
        values: ["eps"],
        taps: ["norm", "gate"],
        bodies: [0x46de_48b4_1d86_83e7],
    }
}

type Gated = tessera_composites::Named<3, 1, 1, 0, 2>;

/// Zero-SMEM fused Metal grouped norm-after-gate with optional skip.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_gate_norm",
    sizes = [self.spec.rows, self.spec.groups, self.spec.width, usize::from(self.spec.has_d)],
    work = self.spec.elem_count(),
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    accepts = self.spec.accepts(input, form),
    emits = form.name() == F32_FORM.name(),
    needs = Needs::metal(self.simds * LANES, 0),
    source = PORT.source(self.tune, if self.simds == 1 { "mng_post_w1" } else { "mng_post_w4" }),
    launches = vec![self.spec.launch(step, self.simds)],
    load = Some(self.spec.load(self.simds)),
    load_key = load_key((self.spec.load_key_bits(self.simds), self.tune)),
)]
struct MetalGateNorm {
    spec: tessera_composites::gate_norm::PostGateNorm,
    simds: usize,
    tune: base::Tune,
}

/// Zero-SMEM fused Metal `rms_norm(x, w, eps) * gate(z)`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_norm_gate",
    sizes = [self.rows, self.width, usize::from(self.silu)],
    work = self.rows * self.width,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    accepts = ng_accepts,
    emits = form.name() == F32_FORM.name(),
    needs = Needs::metal(self.simds * LANES, 0),
    source = PORT.source(self.tune, if self.simds == 1 { "mng_w1" } else { "mng_w4" }),
    launches = ng_launches,
    load = ng_load,
    load_key = load_key((self.rows, self.width, self.simds, self.silu, self.w_bf16, self.tune)),
)]
struct MetalNormGate {
    rows: usize,
    width: usize,
    simds: usize,
    eps: f32,
    silu: bool,
    w_bf16: bool,
    tune: base::Tune,
}

fn ng_accepts(k: &MetalNormGate, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 | 2 => f.name() == F32_FORM.name(),
        1 => form_bf16(f) == Some(k.w_bf16),
        _ => false,
    }
}

fn ng_launches(k: &MetalNormGate, step: &Step) -> Vec<Launch> {
    let flags = u32::from(k.silu) | (u32::from(k.w_bf16) << 1);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::value(&k.eps),
        Arg::count(k.rows),
        Arg::count(k.width),
        Arg::value(&flags),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.rows.div_ceil(k.simds),
            down: 1,
            threads: k.simds * LANES,
        },
    }]
}

fn ng_load(k: &MetalNormGate, _: usize) -> Option<Load> {
    let elems = k.rows * k.width;
    let wb = if k.w_bf16 { 2 } else { 4 };
    Some(Load {
        threads: k.rows.div_ceil(k.simds) * k.simds * LANES,
        group: k.simds * LANES,
        trips: k.width.div_ceil(128) as f64,
        reads: vec![
            (4 * elems) as f64,
            (wb * k.width) as f64,
            (4 * elems) as f64,
        ],
        written: (4 * elems) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    propose_pre(tree, at, port).or_else(|| propose_post(tree, at, port))
}

fn propose_post(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let spec: tessera_composites::gate_norm::PostGateNorm = tree.site(at)?;
    let simds = if spec.groups_total() <= SMALL_ROWS {
        1
    } else {
        4
    };
    let kernel = MetalGateNorm {
        spec,
        simds,
        tune: port.tune(&tree.knobs, &plan_target(tree, spec.rows)),
    };
    Some(vec![Draft::new(
        kernel,
        spec.read_slice().iter().copied(),
        spec.elem_count(),
    )])
}

fn propose_pre(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let plain_gate = Gated::find(tree, at, &SIGMOID).map(|site| (site, false));
    let (site, silu) = plain_gate.or_else(|| Some((Gated::find(tree, at, &SILU)?, true)))?;
    let tessera_composites::Named {
        inputs: reads,
        outputs: [_],
        values: [eps],
        counts: [],
        taps: [norm, gate],
        compute: _,
        body: _,
    } = site;
    let [x, w, z] = reads;
    let f32_form = |form: &dyn Stored| form.name() == F32_FORM.name();
    let ends = [at, x, z].iter().all(|&t| f32_form(tree.node(t).form));
    (ends && f32_form(norm.form) && f32_form(gate.form)).then_some(())?;
    let w_bf16 = form_bf16(tree.node(w).form)?;
    let len = tree.elements(at);
    let width = *tree.node(x).shape.last()?;
    let sized = eps.is_finite()
        && eps >= 0.0
        && len > 0
        && width > 0
        && width.is_multiple_of(4)
        && tree.elements(x) == len
        && tree.elements(z) == len
        && len.is_multiple_of(width)
        && tree.elements(w) == width;
    sized.then_some(())?;
    let rows = len / width;
    let simds = if rows <= SMALL_ROWS { 1 } else { 4 };
    let fits = [rows, width, rows.div_ceil(simds)];
    fits.iter()
        .all(|&v| u32::try_from(v).is_ok())
        .then_some(())?;
    let k = MetalNormGate {
        rows,
        width,
        simds,
        eps,
        silu,
        w_bf16,
        tune: port.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(k, reads, len)])
}

/// Fused Metal pre-scale, RMSNorm, residual add, and scalar multiply.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = resid_name(self),
    sizes = [
        self.rows,
        self.width,
        usize::from(self.has_pre_scale),
        usize::from(self.has_res),
        usize::from(self.has_scalar),
    ],
    work = self.rows * self.width,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    accepts = resid_accepts,
    emits = form.name() == self.o_form.name(),
    needs = Needs::metal(self.simds * LANES, 0),
    source = resid_source(self),
    launches = resid_launches,
    load = resid_load,
    load_key = load_key((
        self.rows,
        self.width,
        self.simds,
        self.has_pre_scale,
        self.has_res,
        self.has_scalar,
        self.x_form.name(),
        self.w_form.name(),
        self.r_form.name(),
        self.s_form.name(),
        self.o_form.name(),
        self.tune,
    )),
)]
struct MetalNormPost {
    rows: usize,
    width: usize,
    simds: usize,
    eps: f32,
    pre_scale: f32,
    has_pre_scale: bool,
    has_res: bool,
    has_scalar: bool,
    x_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    r_form: &'static dyn Stored,
    s_form: &'static dyn Stored,
    o_form: &'static dyn Stored,
    tune: base::Tune,
}

fn resid_name(k: &MetalNormPost) -> &'static str {
    if k.has_scalar {
        "norm_add_scale_metal"
    } else if k.has_res {
        "norm_add_metal"
    } else {
        "scale_norm_metal"
    }
}

fn resid_accepts(k: &MetalNormPost, i: usize, f: &dyn Stored) -> bool {
    let want = match i {
        0 => k.x_form,
        1 => k.w_form,
        2 if k.has_res => k.r_form,
        3 if k.has_scalar => k.s_form,
        _ => return false,
    };
    f.name() == want.name()
}

fn resid_flags(k: &MetalNormPost) -> u32 {
    let c = |f: &'static dyn Stored| metal_code(f, false).expect("verified form") as u32;
    c(k.x_form)
        | (c(k.w_form) << 2)
        | (c(k.r_form) << 4)
        | (c(k.s_form) << 6)
        | (c(k.o_form) << 8)
        | (u32::from(k.has_pre_scale) << 10)
        | (u32::from(k.has_res) << 11)
        | (u32::from(k.has_scalar) << 12)
}

fn resid_slots(width: usize) -> u32 {
    if width.is_multiple_of(LANES * 4) && width <= LANES * 16 {
        (width / (LANES * 4)) as u32
    } else {
        0
    }
}

fn resid_source(k: &MetalNormPost) -> Source {
    let entry = if k.simds == 1 {
        "mng_resid_w1"
    } else {
        "mng_resid_w4"
    };
    let Source::Fixed { text, .. } = PORT.source(k.tune, entry) else {
        unreachable!("metal module source is fixed");
    };
    let flags = format!("{}u", resid_flags(k));
    let slots = format!("{}u", resid_slots(k.width));
    let prefix = define_prefix([
        ("MNG_RESID_FLAGS", flags.as_str()),
        ("MNG_POST_SLOTS", slots.as_str()),
    ])
    .expect("valid define");
    Source::only(
        Backend::Metal,
        prefixed(&prefix, text[Backend::Metal]),
        entry,
    )
}

fn resid_launches(k: &MetalNormPost, step: &Step) -> Vec<Launch> {
    let res = if k.has_res {
        step.read(2)
    } else {
        step.read(0)
    };
    let scalar = if k.has_scalar {
        step.read(3)
    } else {
        step.read(1)
    };
    let args = vec![
        step.read(0),
        step.read(1),
        res,
        scalar,
        step.out(),
        Arg::value(&k.eps),
        Arg::value(&k.pre_scale),
        Arg::count(k.rows),
        Arg::count(k.width),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.rows.div_ceil(k.simds),
            down: 1,
            threads: k.simds * LANES,
        },
    }]
}

fn resid_load(k: &MetalNormPost, _: usize) -> Option<Load> {
    let elems = k.rows * k.width;
    let mut reads = vec![k.x_form.bytes(elems) as f64, k.w_form.bytes(k.width) as f64];
    if k.has_res {
        reads.push(k.r_form.bytes(elems) as f64);
    }
    if k.has_scalar {
        reads.push(k.s_form.bytes(1) as f64);
    }
    Some(Load {
        threads: k.rows.div_ceil(k.simds) * k.simds * LANES,
        group: k.simds * LANES,
        trips: k.width.div_ceil(128) as f64,
        reads,
        written: k.o_form.bytes(elems) as f64,
        flight: k.x_form.bytes(16) as f64,
        ..Load::default()
    })
}

fn unshared(tree: &Tree, t: T) -> bool {
    !tree.root(t)
}

fn match_norm_add(tree: &Tree, add_t: T, len: usize) -> Option<(T, T)> {
    let node = tree.node(add_t);
    if node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let &[a, b] = node.args.as_slice() else {
        return None;
    };
    if tree.elements(a) != len || tree.elements(b) != len {
        return None;
    }
    let is_norm =
        |t: T| unshared(tree, t) && matches!(tree.node(t).term, Term::Stage(Stage::RmsNorm { .. }));
    if is_norm(b) {
        Some((b, a))
    } else if is_norm(a) {
        Some((a, b))
    } else {
        None
    }
}

fn propose_resid(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let len = tree.elements(at);
    if len == 0 {
        return None;
    }
    let (norm_t, res, scalar) = match &tree.node(at).term {
        Term::Stage(Stage::Mul) => {
            let &[a, b] = tree.node(at).args.as_slice() else {
                return None;
            };
            let (add_t, sc) = if tree.elements(b) == 1 && tree.elements(a) == len {
                (a, b)
            } else if tree.elements(a) == 1 && tree.elements(b) == len {
                (b, a)
            } else {
                return None;
            };
            if !unshared(tree, add_t) {
                return None;
            }
            let (norm_t, r) = match_norm_add(tree, add_t, len)?;
            (norm_t, Some(r), Some(sc))
        }
        Term::Stage(Stage::Add) => {
            let (norm_t, r) = match_norm_add(tree, at, len)?;
            (norm_t, Some(r), None)
        }
        Term::Stage(Stage::RmsNorm { .. }) => (at, None, None),
        _ => return None,
    };
    let Term::Stage(Stage::RmsNorm { eps }) = tree.node(norm_t).term else {
        return None;
    };
    let &[norm_in, w] = tree.node(norm_t).args.as_slice() else {
        return None;
    };
    let (x, pre_scale, has_pre_scale) = match tree.node(norm_in).term {
        Term::Stage(Stage::Scale(c)) if unshared(tree, norm_in) && c.is_finite() => {
            let &[src] = tree.node(norm_in).args.as_slice() else {
                return None;
            };
            (src, c, true)
        }
        _ => (norm_in, 1.0, false),
    };
    if res.is_none() && !has_pre_scale {
        return None;
    }
    let width = *tree.node(x).shape.last()?;
    if !eps.is_finite()
        || eps < 0.0
        || width == 0
        || !width.is_multiple_of(4)
        || !len.is_multiple_of(width)
        || tree.elements(x) != len
        || tree.elements(w) != width
    {
        return None;
    }
    let rows = len / width;
    let target = plan_target(tree, rows);
    let knobs = PostTune::at(&tree.knobs, target);
    if knobs.enable() == 0 {
        return None;
    }
    let simds = if rows <= knobs.small_rows() { 1 } else { 4 };
    if ![rows, width, rows.div_ceil(simds)]
        .iter()
        .all(|&v| u32::try_from(v).is_ok())
    {
        return None;
    }
    let x_form = plain(tree.node(x).form);
    let w_form = plain(tree.node(w).form);
    let r_form = res.map_or(F32_FORM, |r| plain(tree.node(r).form));
    let s_form = scalar.map_or(F32_FORM, |s| plain(tree.node(s).form));
    let o_form = writable(tree.node(at).form);
    if [x_form, w_form, r_form, s_form, o_form]
        .iter()
        .any(|&f| metal_code(f, false).is_none())
    {
        return None;
    }
    let mut reads = vec![x, w];
    if let Some(r) = res {
        reads.push(r);
    }
    if let Some(s) = scalar {
        reads.push(s);
    }
    let k = MetalNormPost {
        rows,
        width,
        simds,
        eps,
        pre_scale,
        has_pre_scale,
        has_res: res.is_some(),
        has_scalar: scalar.is_some(),
        x_form,
        w_form,
        r_form,
        s_form,
        o_form,
        tune: PORT.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(k, reads, len)])
}

tessera_lower::rule!(
    "norm_post_metal",
    propose_resid,
    lacks = Backend::Metal.others()
);
