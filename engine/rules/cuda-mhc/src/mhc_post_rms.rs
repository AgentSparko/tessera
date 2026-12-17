//! Fused 4-stream mHC post-mix + RMSNorm + 24-col BF16 projection CUDA rule.

use crate::mhc::{MhcPort, MhcPortTune, PostMixMatch, match_post_mix};
use crate::{
    bf16_mask, flag_bf16, flag_bytes, form_bf16, plan_target, strip_reshapes, with_cuda_define,
};
use tessera_device::{Backend, needs};
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const THREADS: usize = 128;
const SMEM: usize = (32 * 16 + 32 * 4 + 4 * 32 * 32 + 4 * 24 * 32) * 4;

tessera_lower::knob_table! {
    kernel "mhc_post_rms" as PostRmsTune;
    enable = 1, knob 0..=1;
    enable = 0, rows 1..=1024, chip "sm_120";
    enable = 0, rows 1..=128, chip "sm_121";
    min_blocks, knob 1..=3, unset;
    stream = 0, knob 0..=1;
    stream = 1, rows 256..=u64::MAX, chip "sm_121";
    split_k, knob 1..=16, unset;
}

/// Picks split-K factor so row tiles saturate device SMs cleanly.
pub(crate) fn auto_split_k(rtiles: usize, chunks: usize) -> usize {
    const GOAL: usize = 96;
    if rtiles >= GOAL || chunks < 4 {
        return 1;
    }
    let max_ks = (chunks / 4).clamp(1, 48);
    GOAL.div_ceil(rtiles).clamp(1, max_ks)
}

/// Fused 4-stream post-mix and RMSNorm 24-col BF16 projection kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mhc_post_rms",
    sizes = [self.rows, self.dim],
    work = self.rows * 4 * self.dim * 25,
    guess = GUESS * 0.04,
    order = Order::PerConfig,
    accepts = post_rms_accepts,
    emits = post_rms_emits,
    emits_at = post_rms_emits_at,
    needs = Needs { bf16_tile: true, ..needs(Backend::Cuda, SMEM, THREADS) },
    source = post_rms_source(self),
    launches = post_rms_launches,
    load = post_rms_load,
    load_key = load_key((
        (
            self.rows,
            self.row_off,
            self.dim,
            self.fused,
            self.sh_iters,
            self.sh_stride,
            self.sh_off,
        ),
        (
            self.bf16,
            self.w_bf16,
            self.tune,
            self.min_blocks,
            self.stream,
            self.split_k,
        ),
    )),
    pdl,
)]
struct MhcPostRms {
    rows: usize,
    row_off: usize,
    dim: usize,
    scale_post: f32,
    fused: bool,
    sh_iters: usize,
    sh_eps: f32,
    sh_stride: usize,
    sh_off: usize,
    rms_eps: f32,
    /// Bitmask: 0=hyper(1), 1=y(1), 2=post, 3=comb, 4=scale, 5=base, 6=out_proj.
    bf16: u8,
    w_bf16: bool,
    port: &'static MhcPort,
    tune: MhcPortTune,
    min_blocks: Option<usize>,
    stream: bool,
    split_k: usize,
}

fn post_rms_source(k: &MhcPostRms) -> Source {
    let entry = if k.split_k > 1 {
        "tessera_mhc_prms_sk"
    } else {
        "tessera_mhc_post_rms"
    };
    let mut src = k.port.source(k.tune, entry);
    src = with_cuda_define(src, "MHC_POST_RMS", 1);
    if !k.w_bf16 {
        src = with_cuda_define(src, "MHC_W_F32", 1);
    }
    if k.stream {
        src = with_cuda_define(src, "MHC_STREAM", 1);
    }
    if let Some(mb) = k.min_blocks {
        src = with_cuda_define(src, "MHC_POST_RMS_MIN_BLOCKS", mb);
    }
    src
}

fn post_rms_accepts(k: &MhcPostRms, input: usize, form: &dyn Stored) -> bool {
    let want = match input {
        0 | 1 => true,
        2 => flag_bf16(k.bf16, 2),
        3 => flag_bf16(k.bf16, 3),
        4 => k.w_bf16,
        5 => flag_bf16(k.bf16, 4),
        6 => flag_bf16(k.bf16, 5),
        _ => return false,
    };
    form_bf16(form) == Some(want)
}

fn post_rms_emits(k: &MhcPostRms, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(flag_bf16(k.bf16, 6))
}

fn post_rms_emits_at(k: &MhcPostRms, output: usize, form: &dyn Stored) -> bool {
    match output {
        0 => form_bf16(form) == Some(flag_bf16(k.bf16, 6)),
        1 => form_bf16(form) == Some(true),
        _ => false,
    }
}

/// Peels a leading-axis row slice inserted by row-owned sharding.
pub(crate) fn peel_row_slice(
    tree: &Tree,
    t: T,
    rows: usize,
    rank: usize,
) -> Option<(T, usize, usize)> {
    if tree.root(t) || rank < 3 {
        return None;
    }
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice {
        axis: 0, ref start, ..
    })) = n.term
    else {
        return None;
    };
    let off = usize::try_from(tree.eval(start)?).ok()?;
    let inner = n.args[0];
    let in_sh = &tree.node(inner).shape;
    if in_sh.len() != rank || in_sh[1..] != n.shape[1..] {
        return None;
    }
    let lead_rest: usize = n.shape[1..rank - 2].iter().product();
    let whole0 = in_sh[0];
    (n.shape[0] * lead_rest == rows && whole0 > n.shape[0] && off + n.shape[0] <= whole0)
        .then_some((inner, off * lead_rest, whole0 * lead_rest))
}

/// Builds offset read args for a row-sliced post-mix launch.
pub(crate) fn post_read_args(
    step: &Step,
    dim: usize,
    fused: bool,
    sh_iters: usize,
    sh_stride: usize,
    row_off: usize,
) -> [Arg; 4] {
    if row_off == 0 {
        return [step.read(0), step.read(1), step.read(2), step.read(3)];
    }
    let post_st = if fused { 24 } else { 4 };
    let comb_st = if sh_iters > 0 { sh_stride } else { 16 };
    [
        Arg::at(step.reads[0], row_off * 4 * dim),
        step.read(1),
        Arg::at(step.reads[2], row_off * post_st),
        Arg::at(step.reads[3], row_off * comb_st),
    ]
}

fn post_rms_launches(k: &MhcPostRms, step: &Step) -> Vec<Launch> {
    let c = Arg::count;
    let v = Arg::value::<f32>;
    let mut args = Vec::with_capacity(23);
    args.extend(post_read_args(
        step,
        k.dim,
        k.fused,
        k.sh_iters,
        k.sh_stride,
        k.row_off,
    ));
    args.extend((4..7).map(|i| step.read(i)));
    args.extend([step.out_at(0), step.out_at(1)]);
    if k.split_k > 1 {
        args.extend([step.out_at(2), step.out_at(3)]);
    }
    args.extend([c(k.rows), c(k.dim)]);
    if k.split_k > 1 {
        args.push(c(k.split_k));
    }
    args.extend([
        v(&k.scale_post),
        c(usize::from(k.fused)),
        c(k.sh_iters),
        v(&k.sh_eps),
        c(k.sh_stride),
        c(k.sh_off),
        v(&k.rms_eps),
        c(usize::from(k.bf16)),
    ]);
    vec![Launch {
        args,
        shape: Shape::grid((k.rows.div_ceil(32).max(1), k.split_k), THREADS),
    }]
}

fn post_rms_load(k: &MhcPostRms, _: usize) -> Option<Load> {
    let (r, dim, depth, ks) = (k.rows, k.dim, k.dim * 4, k.split_k);
    let mut trip = Ops::default();
    (
        trip.loads,
        trip.stores,
        trip.bf16_flops,
        trip.float,
        trip.width,
    ) = (4.5, 1.0, 1536.0, 16.0, 8.0);
    let wb = if k.w_bf16 { 2 } else { 4 };
    let rd = (2 * r * depth + 2 * r * dim + wb * 24 * depth) as f64;
    let wr = (2 * r * depth) as f64 + flag_bytes(k.bf16, 6, r * 24);
    Some(Load {
        threads: r.div_ceil(32).max(1) * ks * THREADS,
        group: THREADS,
        trips: (depth / 64).div_ceil(ks).max(1) as f64,
        trip,
        reads: vec![rd],
        written: wr,
        flight: 24.0,
        group_bytes: SMEM as f64,
    })
}

/// Peels reshape and expand broadcast views off `t`.
pub(crate) fn strip_broadcast_views(tree: &Tree, mut t: T) -> T {
    while !tree.root(t)
        && matches!(
            tree.node(t).term,
            Term::Op(Op::View(View::Reshape(_) | View::Expand { .. }))
        )
    {
        t = tree.node(t).args[0];
    }
    t
}

fn match_scale_slice(tree: &Tree, t: T, want_start: u64, want_len: usize) -> Option<T> {
    let n = tree.node(t);
    if !matches!(n.term, Term::Op(Op::View(View::Expand { axis: 0, .. }))) || n.shape != [want_len]
    {
        return None;
    }
    let sl = tree.node(n.args[0]);
    let Term::Op(Op::View(View::Slice {
        axis: 0, ref start, ..
    })) = sl.term
    else {
        return None;
    };
    let sc = sl.args[0];
    if *start != tessera_graph::DimExpr::Const(want_start)
        || sl.shape != [1]
        || tree.node(sc).shape != [3]
    {
        return None;
    }
    let inner = match tree.node(sc).term {
        Term::Stage(Stage::Scale(v)) if (v - 1.0).abs() < 1e-6 => tree.node(sc).args[0],
        _ => sc,
    };
    (tree.node(inner).shape == [3]).then_some(inner)
}

fn match_hc_scales(tree: &Tree, t: T) -> Option<T> {
    let n2 = tree.node(strip_broadcast_views(tree, t));
    if !matches!(n2.term, Term::Op(Op::View(View::Concat))) || n2.shape != [24] {
        return None;
    }
    let n1 = tree.node(n2.args[0]);
    if !matches!(n1.term, Term::Op(Op::View(View::Concat))) || n1.shape != [8] {
        return None;
    }
    let (s0, s1, s2) = (
        match_scale_slice(tree, n1.args[0], 0, 4)?,
        match_scale_slice(tree, n1.args[1], 1, 4)?,
        match_scale_slice(tree, n2.args[1], 2, 16)?,
    );
    (s0 == s1 && s1 == s2).then_some(s0)
}

/// Matches a 24-column mHC scale+bias node `at`.
pub(crate) fn match_scale_bias_site(tree: &Tree, at: T) -> Option<(T, T, T, usize)> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 1] != 24 {
        return None;
    }
    let rows: usize = end.shape[..rank - 1].iter().product();
    let try_pair = |mul_t: T, bias_t: T| -> Option<(T, T, T)> {
        let (base, mn) = (strip_broadcast_views(tree, bias_t), tree.node(mul_t));
        if tree.node(base).shape != [24] || mn.term != Term::Stage(Stage::Mul) {
            return None;
        }
        let (ma, mb) = (mn.args[0], mn.args[1]);
        let (proj, scale) = match_hc_scales(tree, mb)
            .map(|s| (ma, s))
            .or_else(|| match_hc_scales(tree, ma).map(|s| (mb, s)))?;
        (tree.elements(proj) == rows * 24).then_some((proj, scale, base))
    };
    let (proj, scale, base) =
        try_pair(end.args[0], end.args[1]).or_else(|| try_pair(end.args[1], end.args[0]))?;
    Some((proj, scale, base, rows))
}

pub(crate) fn propose_post_rms(tree: &Tree, at: T, port: &'static MhcPort) -> Option<Vec<Draft>> {
    let (proj, scale, base, rows) = match_scale_bias_site(tree, at)?;
    if rows < 16 || u32::try_from(rows).is_err() || tree.root(proj) {
        return None;
    }
    let mm = tree.node(proj);
    if mm.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [rms_id, w_id] = mm.args[..] else {
        return None;
    };
    if !tree.leaf(w_id) || tree.root(rms_id) {
        return None;
    }
    let w_bf16 = form_bf16(tree.node(w_id).form)?;
    let [24, depth] = tree.node(w_id).shape[..] else {
        return None;
    };
    let Term::Stage(Stage::Rms { eps: rms_eps }) = tree.node(rms_id).term else {
        return None;
    };
    let post_id = strip_reshapes(tree, tree.node(rms_id).args[0]);
    if !tree.root(post_id) || tree.elements(post_id) != rows * depth {
        return None;
    }
    let pm: PostMixMatch = match_post_mix(tree, post_id)?;
    if pm.rows != rows
        || pm.dim * 4 != depth
        || !pm.dim.is_multiple_of(64)
        || u32::try_from(depth).is_err()
        || form_bf16(tree.node(pm.hyper).form) != Some(true)
        || form_bf16(tree.node(pm.y).form) != Some(true)
        || form_bf16(writable(tree.node(post_id).form)) != Some(true)
    {
        return None;
    }
    let tgt = plan_target(tree, rows);
    let tune_k = PostRmsTune::at(&tree.knobs, tgt);
    if tune_k.enable() == 0 {
        return None;
    }
    let bf16 = bf16_mask(&[
        true,
        true,
        form_bf16(tree.node(pm.post).form)?,
        form_bf16(tree.node(pm.comb_in).form)?,
        form_bf16(tree.node(scale).form)?,
        form_bf16(tree.node(base).form)?,
        form_bf16(writable(tree.node(at).form))?,
    ]);
    let rtiles = rows.div_ceil(32).max(1);
    let chunks = pm.dim / 64;
    let split_k = match tune_k.split_k() {
        Some(v) => v.clamp(1, chunks.max(1)),
        None => auto_split_k(rtiles, chunks),
    };
    let kernel = MhcPostRms {
        rows,
        row_off: pm.row_off,
        dim: pm.dim,
        scale_post: pm.scale,
        fused: pm.fused,
        sh_iters: pm.sh_it,
        sh_eps: pm.sh_eps,
        sh_stride: pm.sh_st,
        sh_off: pm.sh_off,
        rms_eps,
        bf16,
        w_bf16,
        port,
        tune: port.tune(&tree.knobs, &tgt),
        min_blocks: tune_k.min_blocks(),
        stream: tune_k.stream() != 0,
        split_k,
    };
    let reads = [pm.hyper, pm.y, pm.post, pm.comb_in, w_id, scale, base];
    let mut draft = Draft::new(kernel, reads, rows * 24)
        .also(post_id, rows * depth)
        .choice(2);
    if split_k > 1 {
        draft = draft.scratch(rtiles * split_k * 896).counters(rtiles);
    }
    Some(vec![draft])
}
