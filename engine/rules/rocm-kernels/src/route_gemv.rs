//! Fused ROCm BF16 decode router GEMV and routing.

use tessera_device::{Backend, needs};
use tessera_graph::{Act, Op, Order, Select, Stage};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Term, Tree, load_key,
};

const MAX_ROWS: usize = 8;
const MAX_WIDTH: usize = 512;
const MAX_K: usize = 32;
const MIN_K_DIM: usize = 256;

tessera_registry::knob_table! {
    kernel "rocm_route_gemv" as RouteTune;
    swiglu_groups = 64, knob 1..=65535;
}

mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_registry::kernel_base! {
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

/// Fused BF16 decode router GEMV + routing (+ optional sigmoid shared gate).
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
        (self.tune, self.max_groups),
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
    let slots = if k.rows == 1 { 1 } else { MAX_ROWS };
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
    } else if input == 1
        || (k.has_scale && input == scale_in)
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
    let entry = match (k.rows == 1, k.width <= 256, k.x_bf16) {
        (true, true, false) => "rocm_route_gemv_f32",
        (true, true, true) => "rocm_route_gemv_bf16",
        (true, false, false) => "rocm_route_wide_f32",
        (true, false, true) => "rocm_route_wide_bf16",
        (false, _, false) => "rocm_route_many_f32",
        (false, _, true) => "rocm_route_many_bf16",
    };
    PORT.source(k.tune, entry)
}

fn rg_shape(k: &RocmRouteGemv) -> Shape {
    let swi_base = k.width + usize::from(k.has_scale);
    let swi_g = k.swi_n.min(k.max_groups);
    let across = if k.rows > 1 {
        swi_base.div_ceil(2).max(swi_g)
    } else {
        swi_base + swi_g
    };
    Shape::Grid {
        across,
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
    let mut reads = vec![
        (k.rows * k.k_dim * x_w) as f64,
        (2 * k.width * k.k_dim) as f64,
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
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: k.k_dim.div_ceil(warps * 256) as f64,
        trip: Ops {
            float: 4.0 * r,
            int: 4.0 + r,
            loads: 2.0 + 0.25 * r,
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
    let node = tree.node(at);
    let out_bf16 = plain_bf16(node.form)?;
    let (unit_id, route_scale) = match node.term {
        Term::Stage(Stage::Scale(s)) => {
            let inner = node.args[0];
            if tree.root(inner) || !s.is_finite() {
                return None;
            }
            (inner, s)
        }
        Term::Stage(Stage::UnitSum | Stage::Softmax) => (at, 1.0f32),
        _ => return None,
    };
    let un = tree.node(unit_id);
    let post_softmax = match un.term {
        Term::Stage(Stage::UnitSum) => false,
        Term::Stage(Stage::Softmax) => true,
        _ => return None,
    };
    let unit_bf16 = unit_id != at && plain_bf16(un.form)?;
    let &[scores, ids] = tree.inner(un.args[0], &Term::Op(Op::Select(Select::Take)))? else {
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
    let bias = find_bias(tree, top.x, scores, width)?;
    let (route_mode, logits_t) =
        if !post_softmax && tree.node(scores).term == Term::Stage(Stage::Softmax) {
            let &[lg] = tree.node(scores).args.as_slice() else {
                return None;
            };
            (3u8, lg)
        } else {
            (if post_softmax { 2u8 } else { 1u8 }, scores)
        };
    if tree.node(logits_t).term != Term::Op(Op::Matmul) {
        return None;
    }
    if route_mode == 3 && !only_use(tree, logits_t) {
        return None;
    }
    let &[x, w_router] = tree.node(logits_t).args.as_slice() else {
        return None;
    };
    if !tree.leaf(w_router) || tree.node(w_router).form.name() != BF16_FORM.name() {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(x).form)?;
    let [wn, k_dim] = tree.node(w_router).shape[..] else {
        return None;
    };
    if wn != width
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
    let kernel = RocmRouteGemv {
        rows,
        width,
        swi_n,
        k_dim,
        top_k,
        route_mode,
        x_bf16,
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
