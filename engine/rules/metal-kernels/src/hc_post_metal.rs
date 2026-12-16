//! Fused Metal HyperConn residual injection with grouped RMSNorm and gating.

use crate::form_bf16;
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Step, T, Term, Tree, load_key,
    plan_target,
};

const THREADS: usize = 256;
const NORM_SMEM: usize = 32;
const MAX_HC: usize = 16;
const LACKS: &[Backend] = Backend::Metal.others();

crate::metal_module! {
    kernel = "hc_post_metal",
    file = "hc_post_metal.metal",
    rule = "metal_hc_post_gated",
    check = propose_gated,
    define = threads: MHCP_THREADS = 256,
}

fn is_f32(f: &dyn Stored) -> bool {
    f.name() == F32_FORM.name()
}

fn unreshape(tree: &Tree, mut id: T) -> T {
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(id).term {
        id = tree.node(id).args[0];
    }
    id
}

fn expand_src(tree: &Tree, id: T, axis_want: u32, target: &[usize]) -> Option<T> {
    let n = tree.node(id);
    let Term::Op(Op::View(View::Expand { axis, .. })) = n.term else {
        return None;
    };
    if tree.root(id) || axis != axis_want || n.shape != target {
        return None;
    }
    let inner = n.args[0];
    let s = &tree.node(inner).shape;
    let ok = s.len() == target.len()
        && s[axis_want as usize] == 1
        && s.iter()
            .zip(target)
            .enumerate()
            .all(|(i, (&a, &b))| i == axis_want as usize || a == b);
    ok.then(|| unreshape(tree, inner))
}

struct PostSite {
    rows: usize,
    hc: usize,
    hidden: usize,
    total: usize,
    hyper: T,
    y: T,
    inj: T,
    gated: Option<(T, T)>,
}

fn peel_sigmoid_expand(tree: &Tree, id: T, expect_shape: &[usize], rows: usize) -> Option<T> {
    let last = expect_shape.len().checked_sub(1)? as u32;
    let en = (!tree.root(id)).then(|| tree.node(id))?;
    let Term::Op(Op::View(View::Expand { axis, .. })) = en.term else {
        return None;
    };
    if axis != last || en.shape != expect_shape {
        return None;
    }
    let sig_id = *en.args.first()?;
    let sn = (!tree.root(sig_id)).then(|| tree.node(sig_id))?;
    let ok = sn.term == Term::Stage(Stage::Act(Act::Sigmoid))
        && sn.shape.len() == expect_shape.len()
        && sn.shape[last as usize] == 1
        && sn.shape[..last as usize] == expect_shape[..last as usize]
        && tree.elements(sig_id) == rows;
    if !ok {
        return None;
    }
    let gate = unreshape(tree, *sn.args.first()?);
    (tree.elements(gate) == rows && is_f32(tree.node(gate).form)).then_some(gate)
}

fn match_gated_add(tree: &Tree, y: T, rows: usize, hidden: usize) -> Option<(T, T, T)> {
    let yn = (!tree.root(y)).then(|| tree.node(y))?;
    let [a, b] = yn.args[..] else { return None };
    if yn.term != Term::Stage(Stage::Add) || yn.shape.is_empty() {
        return None;
    }
    let y_elems = rows * hidden;
    [(a, b), (b, a)].into_iter().find_map(|(main_y, mul_id)| {
        let mn = (!tree.root(mul_id)).then(|| tree.node(mul_id))?;
        let [ma, mb] = mn.args[..] else { return None };
        if mn.term != Term::Stage(Stage::Mul)
            || mn.shape != yn.shape
            || tree.elements(main_y) != y_elems
            || !is_f32(tree.node(main_y).form)
        {
            return None;
        }
        [(ma, mb), (mb, ma)].into_iter().find_map(|(y2, exp_id)| {
            if tree.elements(y2) != y_elems || !is_f32(tree.node(y2).form) {
                return None;
            }
            let gate = peel_sigmoid_expand(tree, exp_id, &yn.shape, rows)?;
            Some((main_y, y2, gate))
        })
    })
}

fn find_post(tree: &Tree, at: T) -> Option<PostSite> {
    let add = tree.node(at);
    let [a, b] = add.args[..] else { return None };
    if add.term != Term::Stage(Stage::Add) || !is_f32(add.form) {
        return None;
    }
    for (hyper, mul_id) in [(a, b), (b, a)] {
        if tree.root(mul_id) {
            continue;
        }
        let (hn, mn) = (tree.node(hyper), tree.node(mul_id));
        if !is_f32(hn.form)
            || mn.term != Term::Stage(Stage::Mul)
            || mn.shape != hn.shape
            || add.shape != hn.shape
            || hn.shape.len() < 2
        {
            continue;
        }
        let rank = hn.shape.len();
        let (hc, hidden, total) = (hn.shape[rank - 2], hn.shape[rank - 1], tree.elements(hyper));
        let stride = hc.checked_mul(hidden)?;
        if !(2..=MAX_HC).contains(&hc)
            || hidden == 0
            || total == 0
            || total != tree.elements(at)
            || !total.is_multiple_of(stride)
        {
            continue;
        }
        let rows = total / stride;
        if u32::try_from(rows).is_err() || u32::try_from(hidden).is_err() {
            continue;
        }
        let [ma, mb] = mn.args[..] else { continue };
        for (ye, ie) in [(ma, mb), (mb, ma)] {
            let (Some(y_raw), Some(inj)) = (
                expand_src(tree, ye, (rank - 2) as u32, &hn.shape),
                expand_src(tree, ie, (rank - 1) as u32, &hn.shape),
            ) else {
                continue;
            };
            if !is_f32(tree.node(y_raw).form)
                || !is_f32(tree.node(inj).form)
                || tree.elements(y_raw) != rows.checked_mul(hidden)?
                || tree.elements(inj) != rows.checked_mul(hc)?
            {
                continue;
            }
            let (y, gated) = match match_gated_add(tree, y_raw, rows, hidden) {
                Some((ym, y2, gate)) => (ym, Some((y2, gate))),
                None => (y_raw, None),
            };
            return Some(PostSite {
                hyper,
                y,
                inj,
                gated,
                rows,
                hc,
                hidden,
                total,
            });
        }
    }
    None
}

/// Fused Metal HyperConn gated residual injection.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_hc_post_gated",
    sizes = [self.rows, self.hc, self.hidden],
    work = self.rows * self.hc * self.hidden,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    accepts = is_f32(form),
    emits = is_f32(form),
    needs = Needs::metal(THREADS, 0),
    source = PORT.source(self.tune, "mhcp_post_gated"),
    launches = gated_launches,
    load = gated_load,
    load_key = load_key((self.rows, self.hc, self.hidden, self.tune)),
)]
struct MetalHcPostGated {
    rows: usize,
    hc: usize,
    hidden: usize,
    tune: base::Tune,
}

fn gated_items(rows: usize, hidden: usize) -> usize {
    rows * if hidden.is_multiple_of(8) {
        hidden / 8
    } else {
        hidden
    }
}

fn gated_launches(k: &MetalHcPostGated, step: &Step) -> Vec<Launch> {
    let groups = gated_items(k.rows, k.hidden).div_ceil(THREADS);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.hc),
        Arg::count(k.hidden),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: groups,
            down: 1,
            threads: THREADS,
        },
    }]
}

fn gated_load(k: &MetalHcPostGated, _: usize) -> Option<Load> {
    let h = k.rows * k.hc * k.hidden;
    let y = k.rows * k.hidden;
    Some(Load {
        threads: gated_items(k.rows, k.hidden).div_ceil(THREADS) * THREADS,
        group: THREADS,
        trips: k.hc as f64,
        reads: vec![
            (4 * h) as f64,
            (4 * y) as f64,
            (4 * k.rows * k.hc) as f64,
            (4 * y) as f64,
            (4 * k.rows) as f64,
        ],
        written: (4 * h) as f64,
        flight: THREADS as f64,
        ..Load::default()
    })
}

/// Fused Metal HyperConn residual injection and grouped RMSNorm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_hc_post_norm",
    sizes = [self.rows, self.hc, self.hidden],
    work = self.rows * self.hc * self.hidden,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    accepts = pn_accepts,
    emits = is_f32(form),
    emits_at = is_f32(form),
    needs = Needs::metal(THREADS, NORM_SMEM),
    source = PORT.source(self.tune, if self.gated { "mhcp_post_norm_gated" } else { "mhcp_post_norm_plain" }),
    launches = pn_launches,
    load = pn_load,
    load_key = load_key((self.rows, self.hc, self.hidden, self.gated, self.gain_bf16, self.tune)),
)]
struct MetalHcPostNorm {
    rows: usize,
    hc: usize,
    hidden: usize,
    eps: f32,
    gated: bool,
    gain_bf16: bool,
    tune: base::Tune,
}

fn pn_accepts(k: &MetalHcPostNorm, i: usize, f: &dyn Stored) -> bool {
    if i == 3 {
        form_bf16(f) == Some(k.gain_bf16)
    } else {
        i < if k.gated { 6 } else { 4 } && is_f32(f)
    }
}

fn pn_launches(k: &MetalHcPostNorm, step: &Step) -> Vec<Launch> {
    let mut args: Vec<Arg> = (0..if k.gated { 6 } else { 4 })
        .map(|i| step.read(i))
        .collect();
    let bf_flag = u32::from(k.gain_bf16);
    args.extend([
        step.out_at(0),
        step.out_at(1),
        Arg::count(k.rows),
        Arg::count(k.hc),
        Arg::count(k.hidden),
        Arg::value(&k.eps),
        Arg::value(&bf_flag),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.rows * k.hc,
            down: 1,
            threads: THREADS,
        },
    }]
}

fn pn_load(k: &MetalHcPostNorm, _: usize) -> Option<Load> {
    let h = k.rows * k.hc * k.hidden;
    let y = k.rows * k.hidden;
    let g_bytes = if k.gain_bf16 { 2 } else { 4 } * k.hc * k.hidden;
    let mut reads = vec![
        (4 * h) as f64,
        (4 * y) as f64,
        (4 * k.rows * k.hc) as f64,
        g_bytes as f64,
    ];
    if k.gated {
        reads.push((4 * y) as f64);
        reads.push((4 * k.rows) as f64);
    }
    Some(Load {
        threads: k.rows * k.hc * THREADS,
        group: THREADS,
        trips: k.hidden.div_ceil(THREADS * 8) as f64,
        reads,
        written: (8 * h) as f64,
        flight: THREADS as f64,
        group_bytes: NORM_SMEM as f64,
        ..Load::default()
    })
}

fn gain_shape_ok(shape: &[usize], hc: usize, hidden: usize) -> bool {
    let trimmed: Vec<usize> = shape.iter().copied().skip_while(|&d| d == 1).collect();
    trimmed == [hc * hidden] || trimmed == [hc, hidden]
}

fn propose_gated(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let site = find_post(tree, at)?;
    let (y2, gate) = site.gated?;
    let items = site.rows.checked_mul(if site.hidden.is_multiple_of(8) {
        site.hidden / 8
    } else {
        site.hidden
    })?;
    u32::try_from(items.div_ceil(THREADS)).ok()?;
    let k = MetalHcPostGated {
        rows: site.rows,
        hc: site.hc,
        hidden: site.hidden,
        tune: port.tune(&tree.knobs, &plan_target(tree, site.rows)),
    };
    Some(vec![Draft::new(
        k,
        [site.hyper, site.y, site.inj, y2, gate],
        site.total,
    )])
}

fn propose_post_norm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let add = tree.node(at);
    let [a, b] = add.args[..] else { return None };
    if add.term != Term::Stage(Stage::Add) || !is_f32(add.form) {
        return None;
    }
    for (r_id, mul_id) in [(a, b), (b, a)] {
        if tree.root(mul_id) {
            continue;
        }
        let mn = tree.node(mul_id);
        let [ma, mb] = mn.args[..] else { continue };
        if mn.term != Term::Stage(Stage::Mul)
            || mn.shape != add.shape
            || tree.node(r_id).shape != add.shape
        {
            continue;
        }
        let gain_id = if ma == r_id {
            mb
        } else if mb == r_id {
            ma
        } else {
            continue;
        };
        let Some(g_bf16) = form_bf16(tree.node(gain_id).form) else {
            continue;
        };
        let rms_id = unreshape(tree, r_id);
        let Term::Stage(Stage::Rms { eps }) = tree.node(rms_id).term else {
            continue;
        };
        if tree.root(rms_id) || !eps.is_finite() || eps < 0.0 {
            continue;
        }
        let post_id = tree.node(rms_id).args[0];
        if !tree.root(post_id) || post_id.0 >= at.0 {
            continue;
        }
        let Some(site) = find_post(tree, post_id) else {
            continue;
        };
        if tree.node(rms_id).shape != tree.node(post_id).shape
            || tree.elements(at) != site.total
            || !gain_shape_ok(&tree.node(gain_id).shape, site.hc, site.hidden)
            || site
                .rows
                .checked_mul(site.hc)
                .and_then(|g| u32::try_from(g).ok())
                .is_none()
            || ((post_id.0 + 1)..at.0)
                .map(T)
                .any(|u| u != rms_id && tree.node(u).args.contains(&post_id))
        {
            continue;
        }
        let (reads, gated) = match site.gated {
            Some((y2, gate)) => (vec![site.hyper, site.y, site.inj, gain_id, y2, gate], true),
            None => (vec![site.hyper, site.y, site.inj, gain_id], false),
        };
        let k = MetalHcPostNorm {
            rows: site.rows,
            hc: site.hc,
            hidden: site.hidden,
            eps,
            gated,
            gain_bf16: g_bf16,
            tune: PORT.tune(&tree.knobs, &plan_target(tree, site.rows)),
        };
        return Some(vec![
            Draft::new(k, reads, site.total).also(post_id, site.total),
        ]);
    }
    None
}

fn why(_: &Tree, _: T) -> Option<String> {
    None
}

tessera_lower::rule!(
    "metal_hc_post_norm",
    propose_post_norm,
    why = why,
    lacks = LACKS
);
