//! Fused ROCm decode router GEMV and routing.

use tessera_device::{Backend, needs};
use tessera_graph::{Act, Op, Order, Select, Stage};
use tessera_kernels::route::{RouteHead, route_head};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Term, Tree, load_key,
};

const SIGMOID_SCORE: u8 = 4;
const SIGMOID_LOGIT: u8 = 5;
const MAX_ROWS: usize = 8;
const MAX_WIDTH: usize = 512;
const MAX_K: usize = 32;
const MIN_K_DIM: usize = 256;

tessera_kernel_registry::knob_table! {
    kernel "rocm_route_gemv" as RouteTune;
    swiglu_groups = 64, knob 1..=65535;
}

mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_kernel_registry::kernel_base! {
        kernel "route_gemv";
        abstract {}
        concrete {
            warps: RG_WARPS = 4, knob 1..=16;
            waves_per_eu: RG_WAVES = 0, knob 1..=16, unset;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["warps"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        super::propose_route_gemv(tree, at, port).map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "route_gemv.cu",
    base = base,
    rule = "rocm_route_gemv",
}

/// Fused decode router GEMV + routing (+ optional sigmoid shared gate).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_route_gemv",
    sizes = [self.rows, self.width + usize::from(self.has_scale) + self.swi_n, self.k_dim],
    work = self.rows * (self.width + usize::from(self.has_scale) + 2 * self.swi_n) * self.k_dim,
    guess = GUESS * 0.10,
    order = Order::PerConfig,
    needs = rg_needs(self),
    accepts = rg_accepts,
    emits = rg_emits,
    emits_at = rg_emits_at,
    source = rg_source(self),
    launches = rg_launches,
    shape = rg_shape(self),
    load = rg_load,
    load_key = load_key((
        (self.rows, self.width, self.swi_n, self.k_dim, self.top_k, self.route_mode),
        (self.x_bf16, self.write_ids, self.has_bias, self.bias_bf16, self.add_bf16),
        (
            self.unit_bf16,
            self.out_bf16,
            self.has_scale,
            self.scale_bf16,
            self.scale_sig,
            self.swi_bf16,
        ),
        (self.tune, self.max_groups, self.w_bf16, self.logits_bf16, self.scores_bf16),
    )),
)]
struct RocmRouteGemv {
    rows: usize,
    width: usize,
    swi_n: usize,
    k_dim: usize,
    top_k: usize,
    route_mode: u8,
    x_bf16: bool,
    w_bf16: bool,
    logits_bf16: bool,
    scores_bf16: bool,
    write_ids: bool,
    has_bias: bool,
    bias_bf16: bool,
    add_bf16: bool,
    unit_bf16: bool,
    out_bf16: bool,
    has_scale: bool,
    scale_bf16: bool,
    scale_sig: bool,
    swi_bf16: bool,
    route_scale: f32,
    tune: base::Tune,
    max_groups: usize,
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn rg_smem(k: &RocmRouteGemv) -> usize {
    let slots = match (k.rows, k.width <= 256) {
        (1, _) => 1,
        (2, true) => 2,
        (4, true) => 4,
        _ => MAX_ROWS,
    };
    2 * k.tune.warps() * slots * 4 + 4
}

fn rg_needs(k: &RocmRouteGemv) -> Needs {
    needs(Backend::Rocm, rg_smem(k), k.tune.warps() * 32)
}

fn rg_accepts(k: &RocmRouteGemv, input: usize, form: &dyn Stored) -> bool {
    let scale_in = 2 + usize::from(k.has_bias);
    let swi_in = scale_in + usize::from(k.has_scale);
    if input == 0 {
        plain_bf16(form) == Some(k.x_bf16)
    } else if k.has_bias && input == 2 {
        plain_bf16(form) == Some(k.bias_bf16)
    } else if input == 1 {
        plain_bf16(form) == Some(k.w_bf16)
    } else if (k.has_scale && input == scale_in)
        || (k.swi_n > 0 && (input == swi_in || input == swi_in + 1))
    {
        form.name() == BF16_FORM.name()
    } else {
        false
    }
}

fn rg_emits(k: &RocmRouteGemv, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.out_bf16)
}

fn rg_emits_at(k: &RocmRouteGemv, output: usize, form: &dyn Stored) -> bool {
    let scale_out = 1 + usize::from(k.write_ids);
    let swi_out = scale_out + usize::from(k.has_scale);
    if output == 0 {
        plain_bf16(form) == Some(k.out_bf16)
    } else if k.write_ids && output == 1 {
        form.name() == "u32"
    } else if k.has_scale && output == scale_out {
        plain_bf16(form) == Some(k.scale_bf16)
    } else if k.swi_n > 0 && output == swi_out {
        plain_bf16(form) == Some(k.swi_bf16)
    } else {
        true
    }
}

fn rg_source(k: &RocmRouteGemv) -> Source {
    if matches!(k.route_mode, SIGMOID_SCORE | SIGMOID_LOGIT) {
        let entry = if k.x_bf16 {
            "rocm_route_sigmoid_bf16"
        } else {
            "rocm_route_sigmoid_f32"
        };
        return PORT.source(k.tune, entry);
    }
    let entry = match (k.rows, k.width <= 256, k.x_bf16) {
        (1, true, false) => "rocm_route_gemv_f32",
        (1, true, true) => "rocm_route_gemv_bf16",
        (1, false, false) => "rocm_route_wide_f32",
        (1, false, true) => "rocm_route_wide_bf16",
        (2, true, false) => "rocm_route_m2_f32",
        (2, true, true) => "rocm_route_m2_bf16",
        (4, true, false) => "rocm_route_m4_f32",
        (4, true, true) => "rocm_route_m4_bf16",
        (_, _, false) => "rocm_route_many_f32",
        (_, _, true) => "rocm_route_many_bf16",
    };
    PORT.source(k.tune, entry)
}

fn rg_shape(k: &RocmRouteGemv) -> Shape {
    let swi_base = k.width + usize::from(k.has_scale);
    let swi_g = k.swi_n.min(k.max_groups);
    Shape::Grid {
        across: swi_base + swi_g,
        down: 1,
        threads: k.tune.warps() * 32,
    }
}

fn rg_flags(k: &RocmRouteGemv) -> usize {
    usize::from(k.route_mode)
        | (usize::from(k.write_ids) << 3)
        | (usize::from(k.has_bias) << 4)
        | (usize::from(k.bias_bf16) << 5)
        | (usize::from(k.add_bf16) << 6)
        | (usize::from(k.unit_bf16) << 7)
        | (usize::from(k.out_bf16) << 8)
        | (usize::from(k.has_scale) << 9)
        | (usize::from(k.scale_bf16) << 10)
        | (usize::from(k.scale_sig) << 11)
        | (usize::from(k.swi_bf16) << 12)
        | (usize::from(!k.w_bf16) << 13)
        | (usize::from(k.logits_bf16) << 14)
        | (usize::from(k.scores_bf16) << 15)
}

fn rg_launches(k: &RocmRouteGemv, step: &Step) -> Vec<Launch> {
    let bias = if k.has_bias {
        step.read(2)
    } else {
        step.read(1)
    };
    let scale_in = 2 + usize::from(k.has_bias);
    let w_scale = if k.has_scale {
        step.read(scale_in)
    } else {
        step.read(1)
    };
    let swi_in = scale_in + usize::from(k.has_scale);
    let (w_gate, w_up) = if k.swi_n > 0 {
        (step.read(swi_in), step.read(swi_in + 1))
    } else {
        (step.read(1), step.read(1))
    };
    let out_ids = if k.write_ids {
        step.out_at(1)
    } else {
        step.out()
    };
    let scale_out = 1 + usize::from(k.write_ids);
    let out_scale = if k.has_scale {
        step.out_at(scale_out)
    } else {
        step.out()
    };
    let swi_out = scale_out + usize::from(k.has_scale);
    let out_swi = if k.swi_n > 0 {
        step.out_at(swi_out)
    } else {
        step.out()
    };
    let also_n = usize::from(k.write_ids) + usize::from(k.has_scale) + usize::from(k.swi_n > 0);
    let args = vec![
        step.read(0),
        step.read(1),
        bias,
        w_scale,
        w_gate,
        w_up,
        step.out(),
        out_ids,
        out_scale,
        out_swi,
        step.out_at(1 + also_n),
        step.out_at(2 + also_n),
        Arg::value(&k.route_scale),
        Arg::count(k.rows),
        Arg::count(k.width),
        Arg::count(k.swi_n),
        Arg::count(k.k_dim),
        Arg::count(k.top_k),
        Arg::count(rg_flags(k)),
    ];
    vec![Launch {
        args,
        shape: rg_shape(k),
    }]
}

fn rg_load(k: &RocmRouteGemv, _: usize) -> Option<Load> {
    let warps = k.tune.warps();
    let threads = warps * 32;
    let groups = k.width + usize::from(k.has_scale) + k.swi_n;
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let w_width = if k.w_bf16 { 2 } else { 4 };
    let mut reads = vec![
        (k.rows * k.k_dim * x_w) as f64,
        (w_width * k.width * k.k_dim) as f64,
    ];
    if k.has_bias {
        reads.push((k.width * if k.bias_bf16 { 2 } else { 4 }) as f64);
    }
    if k.has_scale {
        reads.push((2 * k.k_dim) as f64);
    }
    if k.swi_n > 0 {
        reads.push((2 * k.swi_n * k.k_dim) as f64);
        reads.push((2 * k.swi_n * k.k_dim) as f64);
    }
    let gate_w = if k.out_bf16 { 2 } else { 4 };
    let written = (k.rows * k.top_k * (gate_w + if k.write_ids { 4 } else { 0 })
        + if k.has_scale {
            k.rows * if k.scale_bf16 { 2 } else { 4 }
        } else {
            0
        }
        + if k.swi_n > 0 {
            k.rows * k.swi_n * if k.swi_bf16 { 2 } else { 4 }
        } else {
            0
        }) as f64;
    let r = k.rows as f64;
    // Count streaming weight vectors as in cooperative GEMV.
    let sigmoid = matches!(k.route_mode, SIGMOID_SCORE | SIGMOID_LOGIT) && k.swi_n == 0;
    let elements = 16 / w_width;
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: k.k_dim.div_ceil(threads * elements) as f64,
        trip: Ops {
            float: if sigmoid { elements as f64 } else { 4.0 * r },
            int: 4.0 + r,
            loads: if sigmoid { 1.0 } else { 2.0 + 0.25 * r },
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written,
        flight: 512.0,
        group_bytes: (2 * warps * MAX_ROWS * 4 + 4) as f64,
    })
}

fn only_use(tree: &Tree, t: T) -> bool {
    tree.readers_of(t).len() == 1 && !tree.outputs.iter().any(|(o, _)| *o == t)
}

fn find_bias(tree: &Tree, top_x: T, scores: T, width: usize) -> Option<Option<(T, bool, bool)>> {
    if top_x == scores {
        return Some(None);
    }
    let &[l, r] = tree.inner(top_x, &Term::Stage(Stage::Add))? else {
        return None;
    };
    let add_bf16 = plain_bf16(tree.node(top_x).form)?;
    for (s, b) in [(l, r), (r, l)] {
        if s == scores && tree.elements(b) == width && tree.node(b).shape.last() == Some(&width) {
            let bias_bf16 = plain_bf16(tree.node(b).form)?;
            return Some(Some((b, bias_bf16, add_bf16)));
        }
    }
    None
}

fn find_scale(
    tree: &Tree,
    x: T,
    at: T,
    rows: usize,
    k_dim: usize,
    want_c: Compute,
) -> Option<(T, T, bool, bool)> {
    let floor = (x.0 + 1).max(at.0.saturating_sub(64));
    for i in (floor..at.0).rev() {
        let t = T(i);
        let n = tree.node(t);
        if tree.elements(t) != rows {
            continue;
        }
        let (mat, scale_sig) = match n.term {
            Term::Stage(Stage::Act(Act::Sigmoid)) if tree.root(t) => {
                let &[m] = n.args.as_slice() else {
                    continue;
                };
                if !only_use(tree, m) {
                    continue;
                }
                (m, true)
            }
            Term::Op(Op::Matmul) => (t, false),
            _ => continue,
        };
        if tree.node(mat).term != Term::Op(Op::Matmul) {
            continue;
        }
        let &[mx, mw] = tree.node(mat).args.as_slice() else {
            continue;
        };
        let Some(scale_bf16) = plain_bf16(tree.node(t).form) else {
            continue;
        };
        if mx != x
            || !tree.leaf(mw)
            || tree.node(mw).form.name() != BF16_FORM.name()
            || tree.node(mw).shape != [1, k_dim]
            || tree.compute_at(mat) != want_c
            || tree.outputs.iter().any(|(o, _)| *o == t)
            || ((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t))
        {
            continue;
        }
        return Some((t, mw, scale_bf16, scale_sig));
    }
    None
}

fn find_swiglu(
    tree: &Tree,
    x: T,
    at: T,
    rows: usize,
    k_dim: usize,
    want_c: Compute,
) -> Option<(T, T, T, usize, bool)> {
    let floor = (x.0 + 1).max(at.0.saturating_sub(64));
    for i in (floor..at.0).rev() {
        let t = T(i);
        let n = tree.node(t);
        if n.term != Term::Stage(Stage::Mul) {
            continue;
        }
        let &[a, b] = n.args.as_slice() else {
            continue;
        };
        let Some(swi_bf16) = plain_bf16(n.form) else {
            continue;
        };
        let Some(&swi_n) = n.shape.last() else {
            continue;
        };
        if swi_n == 0
            || tree.elements(t) != rows * swi_n
            || !only_use(tree, a)
            || !only_use(tree, b)
            || tree.compute_at(t) != want_c
            || ((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t))
        {
            continue;
        }
        for (silu_n, up_mm) in [(a, b), (b, a)] {
            let sn = tree.node(silu_n);
            if sn.term != Term::Stage(Stage::Act(Act::Silu)) {
                continue;
            }
            let &[gate_mm] = sn.args.as_slice() else {
                continue;
            };
            if !only_use(tree, gate_mm)
                || tree.node(gate_mm).term != Term::Op(Op::Matmul)
                || tree.node(up_mm).term != Term::Op(Op::Matmul)
                || tree.compute_at(gate_mm) != want_c
                || tree.compute_at(up_mm) != want_c
            {
                continue;
            }
            let &[gx, wg] = tree.node(gate_mm).args.as_slice() else {
                continue;
            };
            let &[ux, wu] = tree.node(up_mm).args.as_slice() else {
                continue;
            };
            if gx == x
                && ux == x
                && tree.leaf(wg)
                && tree.leaf(wu)
                && tree.node(wg).form.name() == BF16_FORM.name()
                && tree.node(wu).form.name() == BF16_FORM.name()
                && tree.node(wg).shape == [swi_n, k_dim]
                && tree.node(wu).shape == [swi_n, k_dim]
            {
                return Some((t, wg, wu, swi_n, swi_bf16));
            }
        }
    }
    None
}

fn propose_route_gemv(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let RouteHead {
        out_bf16,
        unit_bf16,
        scale: route_scale,
        post_softmax,
        take,
    } = route_head(tree, at)?;
    if !route_scale.is_finite() {
        return None;
    }
    let &[scores, ids] = tree.inner(take, &Term::Op(Op::Select(Select::Take)))? else {
        return None;
    };
    let top: tessera_lower::sites::Top = tree.site(ids)?;
    let (rows, width, top_k) = (top.rows, top.width, top.k);
    if rows == 0
        || rows > MAX_ROWS
        || width == 0
        || width > MAX_WIDTH
        || top_k == 0
        || top_k > MAX_K
        || top_k > width
        || top.first != 0
        || top.whole != width
        || tree.elements(scores) != rows * width
        || tree.node(scores).shape.last() != Some(&width)
    {
        return None;
    }
    let score_bias = find_bias(tree, top.x, scores, width);
    let (route_mode, logits_t, bias) = match (&tree.node(scores).term, post_softmax) {
        (Term::Stage(Stage::Softmax), false) => {
            let &[lg] = tree.node(scores).args.as_slice() else {
                return None;
            };
            if !only_use(tree, lg) {
                return None;
            }
            (3, lg, score_bias?)
        }
        (Term::Stage(Stage::Act(Act::Sigmoid)), false) if rows == 1 => {
            let &[lg] = tree.node(scores).args.as_slice() else {
                return None;
            };
            if let Some(bias) = score_bias {
                if !only_use(tree, lg) {
                    return None;
                }
                (SIGMOID_SCORE, lg, bias)
            } else {
                let bias = find_bias(tree, top.x, lg, width)??;
                if tree.users(lg).len() != 2 || !only_use(tree, scores) {
                    return None;
                }
                (SIGMOID_LOGIT, lg, Some(bias))
            }
        }
        _ => (if post_softmax { 2 } else { 1 }, scores, score_bias?),
    };
    let sigmoid = matches!(route_mode, SIGMOID_SCORE | SIGMOID_LOGIT);
    let logits_bf16 = sigmoid && plain_bf16(tree.node(logits_t).form)?;
    let scores_bf16 = sigmoid && plain_bf16(tree.node(scores).form)?;
    if sigmoid && plain_bf16(tree.node(take).form)? && !scores_bf16 {
        return None;
    }
    if tree.node(logits_t).term != Term::Op(Op::Matmul) {
        return None;
    }
    let &[x, w_router] = tree.node(logits_t).args.as_slice() else {
        return None;
    };
    let w_bf16 = plain_bf16(tree.node(w_router).form)?;
    if !tree.leaf(w_router) || (!sigmoid && !w_bf16) {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(x).form)?;
    let [wn, k_dim] = tree.node(w_router).shape[..] else {
        return None;
    };
    if wn != width
        || k_dim > u32::MAX as usize
        || k_dim < MIN_K_DIM
        || !k_dim.is_multiple_of(8)
        || tree.elements(x) != rows * k_dim
        || tree.elements(logits_t) != rows * width
    {
        return None;
    }
    let (has_bias, bias_bf16, add_bf16, bias_t) = match bias {
        Some((b, b_bf, a_bf)) => (true, b_bf, a_bf, Some(b)),
        None => (false, false, false, None),
    };
    let want_c = tree.compute_at(logits_t);
    let scale_hit = find_scale(tree, x, at, rows, k_dim, want_c);
    let (has_scale, scale_bf16, scale_sig) = match scale_hit {
        Some((_, _, s_bf, s_sig)) => (true, s_bf, s_sig),
        None => (false, false, false),
    };
    let swi_hit = find_swiglu(tree, x, at, rows, k_dim, want_c);
    let (swi_n, swi_bf16) = match swi_hit {
        Some((_, _, _, sn, s_bf)) => (sn, s_bf),
        None => (0, false),
    };
    let write_ids = tree.root(ids);
    let target = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    let tune = port.tune(&tree.knobs, &target);
    let max_groups = RouteTune::at(&tree.knobs, target).swiglu_groups();
    // Reserve two strides for the next paired dot comparison.
    let pair_stride = 2 * tune.warps() * 32 * 8;
    if (!sigmoid || has_scale || swi_n > 0) && k_dim - 8 > u32::MAX as usize - pair_stride {
        return None;
    }
    if swi_n > 0 && swi_n - 1 > u32::MAX as usize - swi_n.min(max_groups) {
        return None;
    }
    let kernel = RocmRouteGemv {
        rows,
        width,
        swi_n,
        k_dim,
        top_k,
        route_mode,
        x_bf16,
        w_bf16,
        logits_bf16,
        scores_bf16,
        write_ids,
        has_bias,
        bias_bf16,
        add_bf16,
        unit_bf16,
        out_bf16,
        has_scale,
        scale_bf16,
        scale_sig,
        swi_bf16,
        route_scale,
        tune,
        max_groups,
    };
    let mut reads = vec![Read::Node(x), Read::Node(w_router)];
    if let Some(b) = bias_t {
        reads.push(Read::Node(b));
    }
    if let Some((_, mw, _, _)) = scale_hit {
        reads.push(Read::Node(mw));
    }
    if let Some((_, wg, wu, _, _)) = swi_hit {
        reads.push(Read::Node(wg));
        reads.push(Read::Node(wu));
    }
    let mut draft = Draft::new(kernel, reads, rows * top_k);
    if write_ids {
        draft = draft.also(ids, rows * top_k);
    }
    if let Some((gate_t, _, _, _)) = scale_hit {
        draft = draft.also(gate_t, rows);
    }
    if let Some((swi_t, _, _, sn, _)) = swi_hit {
        draft = draft.also(swi_t, rows * sn);
    }
    draft = draft.scratch(rows * width).counters(1);
    Some(vec![draft])
}
