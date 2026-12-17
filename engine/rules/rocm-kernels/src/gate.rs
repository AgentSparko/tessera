//! Fused dual-RMS concat, cross-pass gate, and post-norm rules on ROCm.

use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::{Order, Stage};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key, sites,
};

tessera_lower::kernel_module! {
    file = "gate.cu",
    base = tessera_kernels::gate,
    rule = "rocm_gate",
    names = ["rocm_rms_concat", "rocm_gate_norm", "rocm_gate_blend"],
    entries = ["rocm_rms_concat_k", "rocm_gate_norm_k", "rocm_gate_blend_k"],
}

tessera_device::device_module!(
    norm_post_text = Rocm(
        "rocm_norm_post.kernel",
        include_str!("gate.cu"),
        &[("peaks.cuh", include_str!("peaks.cuh"))]
    )
);

tessera_kernel_registry::knob_table! {
    kernel "rocm_norm_post" as PostTune;
    enable = 1, knob 0..=1;
    small_rows = 256, knob 0..=4096;
    waves_per_eu, knob 1..=16, unset;
}

const MODE_SCALE_NORM: u8 = 1;
const MODE_NORM_ADD: u8 = 2;
const MODE_NORM_ADD_SCALE: u8 = 3;

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn flag_bf16(flags: u8, bit: u8) -> bool {
    (flags >> bit) & 1 != 0
}

fn flag_bytes(flags: u8, bit: u8) -> f64 {
    if flag_bf16(flags, bit) { 2.0 } else { 4.0 }
}

fn post_name(mode: u8) -> &'static str {
    match mode {
        MODE_SCALE_NORM => "rocm_scale_norm",
        MODE_NORM_ADD => "rocm_norm_add",
        _ => "rocm_norm_add_scale",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = post_name(self.mode),
    sizes = [self.rows, self.width, usize::from(self.mode)],
    work = self.rows * self.width,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = needs(Backend::Rocm, 0, self.warps * 32),
    accepts = np_accepts(self, input, form),
    emits = form_bf16(form) == Some(flag_bf16(self.flags, 4)),
    source = np_source(self),
    launches = np_launches,
    shape = Shape::grid((self.rows.div_ceil(self.warps), 1), self.warps * 32),
    load = np_load,
    load_key = load_key((
        self.rows,
        self.width,
        self.warps,
        self.mode,
        self.flags,
        self.eps.to_bits(),
        self.pre_scale.to_bits(),
        self.waves,
    )),
)]
struct RocmNormPost {
    rows: usize,
    width: usize,
    warps: usize,
    mode: u8,
    /// Bitmask: bit0=x, bit1=w, bit2=res, bit3=scalar, bit4=out BF16 flags.
    flags: u8,
    eps: f32,
    pre_scale: f32,
    waves: Option<usize>,
}

fn np_accepts(k: &RocmNormPost, input: usize, form: &dyn Stored) -> bool {
    let n_in = match k.mode {
        MODE_SCALE_NORM => 2,
        MODE_NORM_ADD => 3,
        _ => 4,
    };
    input < n_in && form_bf16(form) == Some(flag_bf16(k.flags, input as u8))
}

fn np_source(k: &RocmNormPost) -> Source {
    let defs = [
        Some(("NP_MODE", usize::from(k.mode))),
        Some(("NP_WARPS", k.warps)),
        Some(("NP_X_BF16", usize::from(flag_bf16(k.flags, 0)))),
        Some(("NP_W_BF16", usize::from(flag_bf16(k.flags, 1)))),
        Some(("NP_R_BF16", usize::from(flag_bf16(k.flags, 2)))),
        Some(("NP_S_BF16", usize::from(flag_bf16(k.flags, 3)))),
        Some(("NP_Y_BF16", usize::from(flag_bf16(k.flags, 4)))),
        k.waves.map(|w| ("NP_WAVES", w)),
    ];
    Source::rocm(
        cuda_prefixed(norm_post_text(), defs.into_iter().flatten()),
        "rocm_norm_post_k",
    )
}

fn np_launches(k: &RocmNormPost, step: &Step) -> Vec<Launch> {
    let x = step.read(0);
    let w = step.read(1);
    let res = if k.mode >= MODE_NORM_ADD {
        step.read(2)
    } else {
        x.clone()
    };
    let sc = if k.mode == MODE_NORM_ADD_SCALE {
        step.read(3)
    } else {
        x.clone()
    };
    vec![Launch {
        args: vec![
            x,
            w,
            res,
            sc,
            step.out(),
            Arg::value(&(k.rows as u32)),
            Arg::value(&(k.width as u32)),
            Arg::value(&k.eps),
            Arg::value(&k.pre_scale),
        ],
        shape: Shape::grid((k.rows.div_ceil(k.warps), 1), k.warps * 32),
    }]
}

fn np_load(k: &RocmNormPost, _: usize) -> Option<Load> {
    let elems = (k.rows * k.width) as f64;
    let mut reads = vec![
        elems * flag_bytes(k.flags, 0),
        k.width as f64 * flag_bytes(k.flags, 1),
    ];
    if k.mode >= MODE_NORM_ADD {
        reads.push(elems * flag_bytes(k.flags, 2));
    }
    if k.mode == MODE_NORM_ADD_SCALE {
        reads.push(flag_bytes(k.flags, 3));
    }
    let fast_vec = flag_bf16(k.flags, 0)
        && flag_bf16(k.flags, 1)
        && flag_bf16(k.flags, 4)
        && (k.mode == MODE_SCALE_NORM || flag_bf16(k.flags, 2))
        && k.width.is_multiple_of(8);
    let step = if fast_vec {
        256.0
    } else if k.width.is_multiple_of(4) {
        128.0
    } else {
        32.0
    };
    Some(Load {
        threads: k.rows.div_ceil(k.warps) * k.warps * 32,
        group: k.warps * 32,
        group_bytes: 0.0,
        trips: (k.width as f64 / step).ceil().max(1.0),
        trip: Ops {
            float: 6.0,
            loads: if k.mode >= MODE_NORM_ADD { 3.0 } else { 2.0 },
            ..Ops::default()
        },
        reads,
        written: elems * flag_bytes(k.flags, 4),
        flight: 8.0,
    })
}

fn single_use(tree: &Tree, inner: T, outer: T) -> bool {
    !tree.root(inner)
        && tree.readers_of(inner).len() == 1
        && tree.compute_at(inner) == tree.compute_at(outer)
}

fn match_rms_norm(tree: &Tree, at: T) -> Option<(T, T, f32, usize, usize)> {
    let site: sites::Stage = tree.site(at)?;
    let (eps, true) = site.rms()? else {
        return None;
    };
    let (w, _) = site.operand?;
    if site.width == 0 || !site.len.is_multiple_of(site.width) {
        return None;
    }
    Some((site.x, w, eps, site.len / site.width, site.width))
}

fn match_add_norm(tree: &Tree, add_t: T) -> Option<(T, T, T, f32, usize, usize)> {
    let node = tree.node(add_t);
    let Term::Stage(Stage::Add) = &node.term else {
        return None;
    };
    let [a, b] = node.args.as_slice() else {
        return None;
    };
    let len = tree.elements(add_t);
    if tree.elements(*a) != len || tree.elements(*b) != len {
        return None;
    }
    for (norm_t, res_t) in [(*a, *b), (*b, *a)] {
        if single_use(tree, norm_t, add_t)
            && let Some((x, w, eps, rows, width)) = match_rms_norm(tree, norm_t)
            && rows * width == len
        {
            return Some((x, w, res_t, eps, rows, width));
        }
    }
    None
}

struct MatchedPost {
    mode: u8,
    reads: Vec<T>,
    eps: f32,
    pre_scale: f32,
    rows: usize,
    width: usize,
}

fn match_norm_post(tree: &Tree, at: T) -> Option<MatchedPost> {
    let node = tree.node(at);
    if let Term::Stage(Stage::Mul) = &node.term
        && let [a, b] = node.args.as_slice()
    {
        let len = tree.elements(at);
        for (add_t, sc_t) in [(*a, *b), (*b, *a)] {
            if tree.elements(add_t) == len
                && tree.elements(sc_t) == 1
                && single_use(tree, add_t, at)
                && let Some((x, w, res, eps, rows, width)) = match_add_norm(tree, add_t)
            {
                return Some(MatchedPost {
                    mode: MODE_NORM_ADD_SCALE,
                    reads: vec![x, w, res, sc_t],
                    eps,
                    pre_scale: 1.0,
                    rows,
                    width,
                });
            }
        }
    }
    if let Some((x, w, res, eps, rows, width)) = match_add_norm(tree, at) {
        return Some(MatchedPost {
            mode: MODE_NORM_ADD,
            reads: vec![x, w, res],
            eps,
            pre_scale: 1.0,
            rows,
            width,
        });
    }
    if let Some((sc_node, w, eps, rows, width)) = match_rms_norm(tree, at)
        && single_use(tree, sc_node, at)
        && let Term::Stage(Stage::Scale(pre_scale)) = tree.node(sc_node).term
        && let [x] = tree.node(sc_node).args.as_slice()
        && tree.elements(*x) == rows * width
    {
        return Some(MatchedPost {
            mode: MODE_SCALE_NORM,
            reads: vec![*x, w],
            eps,
            pre_scale,
            rows,
            width,
        });
    }
    None
}

fn eval_rocm_norm_post(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let m = match_norm_post(tree, at)?;
    if m.rows == 0 || m.rows > (u32::MAX as usize) - 4 || m.width > (u32::MAX as usize) - 128 {
        return None;
    }
    let target = Target {
        rows: m.rows as u64,
        chip: &tree.chip,
    };
    let tune = PostTune::at(&tree.knobs, target);
    if tune.enable() == 0 {
        return None;
    }
    let out_form = writable(tree.node(at).form);
    let mut flags = u8::from(form_bf16(out_form)?) << 4;
    for (i, &r) in m.reads.iter().enumerate() {
        let bf = form_bf16(plain(tree.node(r).form))?;
        flags |= u8::from(bf) << i;
    }
    let warps = if m.rows <= tune.small_rows() { 1 } else { 4 };
    let kernel = RocmNormPost {
        rows: m.rows,
        width: m.width,
        warps,
        mode: m.mode,
        flags,
        eps: m.eps,
        pre_scale: m.pre_scale,
        waves: tune.waves_per_eu(),
    };
    let reads: Vec<Read> = m.reads.into_iter().map(Read::Node).collect();
    Some(Ok(vec![Draft::new(kernel, reads, m.rows * m.width)]))
}

rocm_rule!("rocm_norm_post", check = eval_rocm_norm_post);
