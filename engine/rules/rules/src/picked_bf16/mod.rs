//! CUDA warp-cooperative BF16 and MXFP8 picked decode kernels.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::sites;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree, load_key,
};

mod grouped;

const SRC: &str = include_str!("decode.cu");

tessera_device::device_module!(
    picked_bf16_source,
    picked_bf16_source_with = Cuda(
        "picked_bf16_dec.kernel",
        SRC,
        &[tessera_cuda_linear::picked_group::HEADER]
    )
);

tessera_lower::knob_table! {
    kernel "cuda_picked_bf16" as PickedBf16Tune;
    max_rows = 48, knob 0..=1024;
    warps, knob 1..=8, unset;
    rn, knob 1..=4, unset;
    min_blocks = 4, knob 1..=8;
    mix_min_blocks, knob 1..=8, unset;
    mix_min_blocks = 2, chip "sm_121";
    evict, knob 0..=2, unset;
    rn = 1, chip "sm_121";
    evict = 2, chip "sm_121";
    grp_min_rows = 49, knob 0..=1024;
    grp_max_rpe = 0, knob 0..=64;
    grp_max_rpe = 6, chip "sm_121";
    grp_warps = 4, knob 1..=8;
    grp_min_blocks = 4, knob 1..=8;
    grp_rn = 1, knob 1..=8;
    grp_rn = 4, chip "sm_121";
}

pub(crate) fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

fn check_bounds(site: &sites::Matmul, pick: &sites::Picked, w_mxfp8: bool) -> Option<usize> {
    let (rows, n, k) = (site.m, site.n, site.k);
    let first = pick.first.unwrap_or(0);
    let k_align = if w_mxfp8 { 32 } else { 8 };
    let ok = rows > 0
        && n > 0
        && k > 0
        && k.is_multiple_of(k_align)
        && pick.count > 0
        && pick.stride > 0
        && pick.repeat > 0
        && rows.is_multiple_of(pick.repeat)
        && pick.offset.checked_add(n)? <= pick.stride;
    if !ok {
        return None;
    }
    u16::try_from(rows).ok()?;
    for dim in [
        n,
        k,
        pick.count,
        pick.stride,
        pick.offset,
        pick.repeat,
        first,
    ] {
        u32::try_from(dim).ok()?;
    }
    let x_rows = rows / pick.repeat;
    x_rows.checked_mul(k)?.checked_mul(4)?;
    let w_row = if w_mxfp8 {
        (k / 32).checked_mul(33)?
    } else {
        k.checked_mul(2)?
    };
    pick.count.checked_mul(pick.stride)?.checked_mul(w_row)?;
    rows.checked_mul(n)?.checked_mul(4)?;
    Some(x_rows)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PickKind {
    Plain,
    Swiglu,
    Mix,
}

/// Warp-cooperative BF16/MXFP8 picked decode matmul, SwiGLU, or down-mix.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = match (self.w_mxfp8, self.kind) {
        (false, PickKind::Plain) => "cuda_picked_bf16",
        (false, PickKind::Swiglu) => "cuda_picked_bf16_gu",
        (false, PickKind::Mix) => "cuda_picked_bf16_mix",
        (true, PickKind::Plain) => "cuda_picked_mxfp8",
        (true, PickKind::Swiglu) => "cuda_picked_mxfp8_gu",
        (true, PickKind::Mix) => "cuda_picked_mxfp8_mix",
    },
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k * if self.kind == PickKind::Swiglu { 2 } else { 1 },
    accepts = dec_accepts,
    emits = dec_emits,
    needs = needs(Backend::Cuda, if self.w_mxfp8 { self.warps * 136 * 4 } else { 0 }, self.warps * 32),
    order = Order::PerConfig,
    source = dec_source(self),
    launches = dec_launches,
    shape = dec_shape(self),
    load = dec_load,
    load_key = load_key((
        (self.rows, self.n, self.k, self.count, self.stride, self.offset, self.repeat, self.topk),
        (
            self.first,
            self.x_bf16,
            self.y_bf16,
            self.g_bf16,
            self.w_mxfp8,
            self.over_cap,
            self.kind,
            self.warps,
            self.rn,
            self.rm,
            self.min_blocks,
            self.evict,
        ),
    )),
    unproven,
)]
struct CudaPickedBf16 {
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
    topk: usize,
    first: usize,
    x_bf16: bool,
    y_bf16: bool,
    g_bf16: bool,
    w_mxfp8: bool,
    over_cap: bool,
    kind: PickKind,
    warps: usize,
    rn: usize,
    rm: usize,
    min_blocks: usize,
    evict: Option<usize>,
}

fn dec_accepts(k: &CudaPickedBf16, input: usize, form: &dyn Stored) -> bool {
    let w_name = if k.w_mxfp8 { "mxfp8" } else { "bf16" };
    match (k.kind, input) {
        (_, 0) => plain_bf16(form) == Some(k.x_bf16),
        (PickKind::Plain, 1) => form.name() == w_name,
        (PickKind::Plain, 2) => form.name() == "u32",
        (PickKind::Swiglu, 1 | 2) => form.name() == w_name,
        (PickKind::Swiglu, 3) => form.name() == "u32",
        (PickKind::Mix, 1) => form.name() == w_name,
        (PickKind::Mix, 2) => form.name() == "u32",
        (PickKind::Mix, 3) => plain_bf16(form) == Some(k.g_bf16),
        _ => false,
    }
}

fn dec_emits(k: &CudaPickedBf16, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.y_bf16)
}

fn dec_shape(k: &CudaPickedBf16) -> Shape {
    let down = if k.kind == PickKind::Mix {
        k.rows / k.topk
    } else {
        k.rows.div_ceil(k.rm)
    };
    Shape::grid((k.n.div_ceil(k.warps * k.rn), down), k.warps * 32)
}

pub(crate) struct DecSourceSpec {
    pub(crate) warps: usize,
    pub(crate) min_blocks: usize,
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    pub(crate) w_mxfp8: bool,
    pub(crate) evict: Option<usize>,
}

pub(crate) fn picked_dec_source(
    entry: &'static str,
    spec: DecSourceSpec,
    extra: &[(&'static str, usize)],
) -> Source {
    let mut defs = Vec::with_capacity(6 + extra.len());
    defs.extend([
        ("PBF16_DEC_WARPS", spec.warps),
        ("PBF16_DEC_MIN_BLK", spec.min_blocks),
        ("PBF16_DEC_X_BF16", usize::from(spec.x_bf16)),
        ("PBF16_DEC_Y_BF16", usize::from(spec.y_bf16)),
        ("PBF16_DEC_W_MXFP8", usize::from(spec.w_mxfp8)),
    ]);
    defs.extend_from_slice(extra);
    if let Some(ev) = spec.evict {
        defs.push(("PBF16_DEC_EVICT", ev));
    }
    picked_bf16_source_with(entry, defs)
}

fn dec_source(k: &CudaPickedBf16) -> Source {
    let entry = match k.kind {
        PickKind::Plain => "cuda_picked_bf16_dec",
        PickKind::Swiglu => "cuda_picked_bf16_gu",
        PickKind::Mix => "cuda_picked_bf16_mix",
    };
    let spec = DecSourceSpec {
        warps: k.warps,
        min_blocks: k.min_blocks,
        x_bf16: k.x_bf16,
        y_bf16: k.y_bf16,
        w_mxfp8: k.w_mxfp8,
        evict: k.evict,
    };
    let extra = [
        ("PBF16_DEC_RN", k.rn),
        ("PBF16_DEC_RM", k.rm),
        ("PBF16_DEC_G_BF16", usize::from(k.g_bf16)),
    ];
    picked_dec_source(entry, spec, &extra)
}

fn dec_launches(k: &CudaPickedBf16, step: &Step) -> Vec<Launch> {
    let mut args = match k.kind {
        PickKind::Plain => vec![step.read(0), step.read(1), step.read(2), step.out()],
        PickKind::Swiglu | PickKind::Mix => vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
        ],
    };
    let span = if k.kind == PickKind::Mix {
        k.topk
    } else {
        k.repeat
    };
    let counts = [k.n, k.k, k.count, k.stride, k.offset, span, k.first];
    args.extend(counts.into_iter().map(Arg::count));
    if k.kind == PickKind::Plain {
        args.push(Arg::count(k.rows));
    }
    vec![Launch {
        args,
        shape: dec_shape(k),
    }]
}

fn dec_load(k: &CudaPickedBf16, _: usize) -> Option<Load> {
    let w_factor = if k.kind == PickKind::Swiglu { 2 } else { 1 };
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let x_rows = k.rows / k.repeat;
    let out_rows = if k.kind == PickKind::Mix {
        k.rows / k.topk
    } else {
        k.rows
    };
    let across = k.n.div_ceil(k.warps * k.rn);
    let threads = k.warps * 32;
    let w_row_bytes = if k.w_mxfp8 { (k.k / 32) * 33 } else { 2 * k.k };
    // Prefer grouped GEMM above `max_rows` while beating scalar `picked`.
    let w_bytes = (k.rows * k.n * w_row_bytes) as f64 * if k.over_cap { 1.5 } else { 1.0 };
    let mut reads = vec![w_bytes];
    if k.kind == PickKind::Swiglu {
        reads.push(w_bytes);
    }
    reads.push((x_elem * x_rows * k.k) as f64);
    reads.push((4 * k.rows) as f64);
    if k.kind == PickKind::Mix {
        let g_elem = if k.g_bf16 { 2 } else { 4 };
        reads.push((g_elem * k.rows) as f64);
    }
    let trips = if k.kind == PickKind::Mix {
        (k.topk * k.k.div_ceil(256)) as f64
    } else {
        k.k.div_ceil(256) as f64
    };
    Some(Load {
        threads: across * out_rows * threads,
        group: threads,
        trips,
        trip: Ops {
            float: (k.rn * 16) as f64,
            int: (k.rn * 8) as f64,
            loads: (1 + k.rn) as f64,
            width: (16 * w_factor) as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written: (y_elem * out_rows * k.n) as f64,
        flight: (512 * w_factor) as f64,
        ..Load::default()
    })
}

fn match_pick(tree: &Tree, at: T) -> Option<(sites::Matmul, sites::Picked, bool, bool)> {
    let site: sites::Matmul = tree.site(at)?;
    let pick = site.picked?;
    let w_name = site.form.name();
    if !matches!(w_name, "bf16" | "mxfp8") || tree.node(pick.ids).form.name() != "u32" {
        return None;
    }
    let w_mxfp8 = w_name == "mxfp8";
    let x_bf16 = plain_bf16(tree.node(site.x).form)?;
    let x_rows = check_bounds(&site, &pick, w_mxfp8)?;
    if tree.elements(site.x) != x_rows * site.k
        || tree.elements(pick.ids) != site.m
        || tree.elements(at) != site.m * site.n
    {
        return None;
    }
    Some((site, pick, x_bf16, w_mxfp8))
}

fn batch_rm(w_mxfp8: bool, kind: PickKind, repeat: usize, rows: usize, n: usize) -> usize {
    let ok =
        !w_mxfp8 && kind == PickKind::Plain && repeat == 1 && (2..=16).contains(&rows) && n >= 1024;
    match (ok, rows) {
        (false, _) => 1,
        (true, 1..=2) => 2,
        (true, 3..=4) => 4,
        (true, _) => 8,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_draft(
    tree: &Tree,
    site: &sites::Matmul,
    pick: &sites::Picked,
    x_bf16: bool,
    y_bf16: bool,
    g_bf16: bool,
    w_mxfp8: bool,
    kind: PickKind,
    topk: usize,
    extra: Option<T>,
) -> Option<Vec<Draft>> {
    let tok_rows = if kind == PickKind::Mix {
        site.m / topk
    } else {
        site.m / pick.repeat
    };
    let target = crate::plan_target(tree, tok_rows);
    let tune = PickedBf16Tune::at(&tree.knobs, target);
    let max_rows = tune.max_rows();
    if max_rows == 0 {
        return None;
    }
    if w_mxfp8
        && let Some(drafts) =
            grouped::make_grouped_draft(site, pick, x_bf16, y_bf16, kind, extra, &tune)
    {
        return Some(drafts);
    }
    // Skip `down + mix` above `max_rows` so `down` selects grouped.
    if kind == PickKind::Mix && site.m > max_rows {
        return None;
    }
    let over_cap = site.m > max_rows;
    let rm = batch_rm(w_mxfp8, kind, pick.repeat, site.m, site.n);
    let warps = tune.warps().unwrap_or(if w_mxfp8 { 8 } else { 4 });
    let rn = tune.rn().unwrap_or(if w_mxfp8 || rm > 1 { 1 } else { 2 });
    let has = |k| tree.knobs.at("cuda_picked_bf16", k, &target).is_some();
    let use_mix = w_mxfp8
        && kind == PickKind::Mix
        && site.k >= 512
        && (has("mix_min_blocks") || !has("min_blocks"));
    let min_blocks = if use_mix {
        tune.mix_min_blocks().unwrap_or(tune.min_blocks())
    } else {
        tune.min_blocks()
    };
    u32::try_from(site.n.div_ceil(warps * rn)).ok()?;
    let dec = CudaPickedBf16 {
        rows: site.m,
        n: site.n,
        k: site.k,
        count: pick.count,
        stride: pick.stride,
        offset: pick.offset,
        repeat: pick.repeat,
        topk,
        first: pick.first.unwrap_or(0),
        x_bf16,
        y_bf16,
        g_bf16,
        w_mxfp8,
        over_cap,
        kind,
        warps,
        rn,
        rm,
        min_blocks,
        evict: if w_mxfp8 { tune.evict() } else { None },
    };
    let (reads, out_len) = match kind {
        PickKind::Plain => (vec![site.x, site.w, pick.ids], site.m * site.n),
        PickKind::Swiglu => (vec![site.x, site.w, extra?, pick.ids], site.m * site.n),
        PickKind::Mix => (vec![site.x, site.w, pick.ids, extra?], tok_rows * site.n),
    };
    Some(vec![Draft::new(dec, reads, out_len)])
}

fn match_down_mix(tree: &Tree, at: T, y_bf16: bool) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    let &[down_at, gates_t] = node.args.as_slice() else {
        return None;
    };
    if tree.root(down_at) {
        return None;
    }
    let g_bf16 = plain_bf16(tree.node(gates_t).form)?;
    let xs = &tree.node(down_at).shape;
    let ax = axis as usize;
    if xs.len() < 2 || ax + 2 != xs.len() {
        return None;
    }
    let topk = xs[ax];
    let toks: usize = xs[..ax].iter().product();
    let out_dim = xs[ax + 1];
    let total_rows = toks.checked_mul(topk)?;
    if toks == 0
        || topk <= 1
        || tree.elements(gates_t) != total_rows
        || tree.elements(at) != toks.checked_mul(out_dim)?
    {
        return None;
    }
    let (site, pick, x_bf16, w_mxfp8) = match_pick(tree, down_at)?;
    if pick.repeat != 1 || site.m != total_rows || site.n != out_dim {
        return None;
    }
    make_draft(
        tree,
        &site,
        &pick,
        x_bf16,
        y_bf16,
        g_bf16,
        w_mxfp8,
        PickKind::Mix,
        topk,
        Some(gates_t),
    )
}

fn match_fused_gu(tree: &Tree, at: T, y_bf16: bool) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let (a, b) = (node.args[0], *node.args.get(1)?);
    let silu = Term::Stage(Stage::Act(Act::Silu));
    for (cand, other) in [(a, b), (b, a)] {
        if cand == other || tree.root(cand) || tree.root(other) {
            continue;
        }
        let cnode = tree.node(cand);
        if cnode.term != silu {
            continue;
        }
        let gate_mat = cnode.args[0];
        if tree.root(gate_mat) {
            continue;
        }
        let Some((gs, gp, x_bf16, w_mxfp8)) = match_pick(tree, gate_mat) else {
            continue;
        };
        let Some((us, up, _, u_mxfp8)) = match_pick(tree, other) else {
            continue;
        };
        let same = gs.x == us.x
            && gp.ids == up.ids
            && gs.m == us.m
            && gs.n == us.n
            && gs.k == us.k
            && gp.count == up.count
            && gp.stride == up.stride
            && gp.offset == up.offset
            && gp.repeat == up.repeat
            && gp.first == up.first
            && w_mxfp8 == u_mxfp8;
        if same {
            return make_draft(
                tree,
                &gs,
                &gp,
                x_bf16,
                y_bf16,
                false,
                w_mxfp8,
                PickKind::Swiglu,
                1,
                Some(us.w),
            );
        }
    }
    None
}

fn propose_picked_bf16(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(writable(tree.node(at).form))?;
    if let Some(drafts) = match_down_mix(tree, at, y_bf16) {
        return Some(drafts);
    }
    if let Some(drafts) = match_fused_gu(tree, at, y_bf16) {
        return Some(drafts);
    }
    let (site, pick, x_bf16, w_mxfp8) = match_pick(tree, at)?;
    make_draft(
        tree,
        &site,
        &pick,
        x_bf16,
        y_bf16,
        false,
        w_mxfp8,
        PickKind::Plain,
        1,
        None,
    )
}

cuda_rule!("cuda_picked_bf16", propose_picked_bf16);

#[cfg(test)]
mod batch_test;
