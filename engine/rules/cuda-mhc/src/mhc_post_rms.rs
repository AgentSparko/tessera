//! Fused 4-stream mHC post-mix + RMSNorm + 24-col BF16 projection CUDA rule.

use crate::mhc::{MhcPort, MhcPortTune, PostMixMatch, match_post_mix, peel_scaled_slice};
use crate::{bf16_mask, flag_bf16, flag_bytes, form_bf16, plan_target, with_cuda_define};
use tessera_device::{Backend, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const THREADS: usize = 128;
const THREADS_BK128: usize = 256;
const SMEM: usize = (32 * 16 + 32 * 4 + 4 * 32 * 32 + 4 * 24 * 32) * 4;
const PRE_SMEM: usize = SMEM + 32 * 4 * 4;
const PRE_SMEM_16: usize = (16 * 16 + 16 * 4 + 16 * 4 + 4 * 16 * 32 + 4 * 24 * 32) * 4;
const PRE_SMEM_16_BK128: usize = (16 * 16 + 16 * 4 + 16 * 4 + 8 * 16 * 32 + 8 * 24 * 32) * 4;
const BK128_SRC: &str = include_str!("mhc_pre_bk128.cu");
const BK128_LOCAL: &[(&str, &str)] = &[("mhc_common.cuh", include_str!("mhc_common.cuh"))];

tessera_device::device_module!(
    mhc_pre_bk128_mod = Cuda("mhc_pre_bk128.cu", BK128_SRC, BK128_LOCAL)
);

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

tessera_lower::knob_table! {
    kernel "mhc_post_rms_pre" as PostRmsPreTune;
    enable = 0, knob 0..=1;
    min_rows = 129, knob 1..=4096;
    min_blocks = 1, knob 1..=3;
    stream = 1, knob 0..=1;
    max_ctas = 0, knob 0..=256;
    rows16 = 0, knob 0..=2;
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

#[derive(Clone, Copy, Debug)]
struct PreCfg {
    row_off: usize,
    stride: usize,
    hc_eps: f32,
    norm_eps: f32,
    max_ctas: usize,
    rows16: bool,
    bk128: bool,
    /// Bitmask: 0=pre_scaled, 1=pre_gain.
    bf16: u8,
}

fn post_rms_threads(pre: Option<PreCfg>) -> usize {
    if pre.is_some_and(|p| p.bk128) {
        THREADS_BK128
    } else {
        THREADS
    }
}

fn post_rms_smem(pre: Option<PreCfg>) -> usize {
    match pre {
        Some(p) if p.bk128 => PRE_SMEM_16_BK128,
        Some(p) if p.rows16 => PRE_SMEM_16,
        Some(_) => PRE_SMEM,
        None => SMEM,
    }
}

fn post_rms_grid_x(rows: usize, pre: Option<PreCfg>) -> (usize, usize) {
    let row_tile = if pre.is_some_and(|p| p.rows16) {
        16
    } else {
        32
    };
    let n_tiles = rows.div_ceil(row_tile).max(1);
    let max_ctas = pre.map_or(0, |p| p.max_ctas);
    let grid_x = if max_ctas > 0 {
        n_tiles.min(max_ctas)
    } else {
        n_tiles
    };
    (n_tiles, grid_x)
}

/// Fused 4-stream post-mix and RMSNorm 24-col BF16 projection kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.pre.is_some() { "cuda_mhc_post_rms_pre" } else { "cuda_mhc_post_rms" },
    sizes = [self.rows, self.dim],
    work = self.rows * 4 * self.dim * if self.pre.is_some() { 27 } else { 25 },
    guess = GUESS * if self.pre.is_some() { 0.02 } else { 0.04 },
    order = Order::PerConfig,
    accepts = post_rms_accepts,
    emits = post_rms_emits,
    emits_at = post_rms_emits_at,
    needs = Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, post_rms_smem(self.pre), post_rms_threads(self.pre))
    },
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
            self.pre.map(|p| (p.max_ctas, p.rows16, p.bk128)),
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
    pre: Option<PreCfg>,
}

fn post_rms_source(k: &MhcPostRms) -> Source {
    let mut src = if k.pre.is_some_and(|p| p.bk128) {
        Source::cuda(mhc_pre_bk128_mod(), "tessera_mhc_prms_pre")
    } else {
        let entry = if k.pre.is_some() {
            "tessera_mhc_prms_pre"
        } else if k.split_k > 1 {
            "tessera_mhc_prms_sk"
        } else {
            "tessera_mhc_post_rms"
        };
        let mut s = k.port.source(k.tune, entry);
        s = with_cuda_define(s, "MHC_POST_RMS", 1);
        if let Some(p) = k.pre {
            s = with_cuda_define(s, "MHC_POST_PRE", 1);
            if p.rows16 {
                s = with_cuda_define(s, "MHC_PRE_R16", 1);
            }
        }
        s
    };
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
        7 => match k.pre {
            Some(p) => flag_bf16(p.bf16, 0),
            None => return false,
        },
        8 => match k.pre {
            Some(p) => flag_bf16(p.bf16, 1),
            None => return false,
        },
        _ => return false,
    };
    form_bf16(form) == Some(want)
}

fn post_rms_emits(k: &MhcPostRms, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(k.pre.is_some() || flag_bf16(k.bf16, 6))
}

fn post_rms_emits_at(k: &MhcPostRms, output: usize, form: &dyn Stored) -> bool {
    match (k.pre.is_some(), output) {
        (true, 0 | 2) | (false, 1) => form_bf16(form) == Some(true),
        (true, 1) | (false, 0) => form_bf16(form) == Some(flag_bf16(k.bf16, 6)),
        _ => false,
    }
}

fn peel_axis0_slice(tree: &Tree, t: T, rows: usize, trail: usize) -> Option<(T, usize, usize)> {
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    let rank = n.shape.len();
    if rank <= trail {
        return None;
    }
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
    let lead_rest: usize = n.shape[1..rank - trail].iter().product();
    let whole0 = in_sh[0];
    (n.shape[0] * lead_rest == rows && whole0 > n.shape[0] && off + n.shape[0] <= whole0)
        .then_some((inner, off * lead_rest, whole0 * lead_rest))
}

/// Peels a leading-axis row slice inserted by row-owned sharding.
pub(crate) fn peel_row_slice(
    tree: &Tree,
    t: T,
    rows: usize,
    rank: usize,
) -> Option<(T, usize, usize)> {
    (rank >= 3)
        .then(|| peel_axis0_slice(tree, t, rows, 2))
        .flatten()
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
    if let Some(p) = k.pre {
        let sc = if p.row_off == 0 {
            step.read(7)
        } else {
            Arg::at(step.reads[7], p.row_off * p.stride)
        };
        args.extend([
            sc,
            step.read(8),
            step.out_at(0),
            step.out_at(1),
            step.out_at(2),
        ]);
    } else {
        args.extend([step.out_at(0), step.out_at(1)]);
        if k.split_k > 1 {
            args.extend([step.out_at(2), step.out_at(3)]);
        }
    }
    args.extend([c(k.rows), c(k.dim)]);
    if k.pre.is_none() && k.split_k > 1 {
        args.push(c(k.split_k));
    }
    let mask = usize::from(k.bf16) | k.pre.map_or(0, |p| usize::from(p.bf16) << 7);
    args.extend([
        v(&k.scale_post),
        c(usize::from(k.fused)),
        c(k.sh_iters),
        v(&k.sh_eps),
        c(k.sh_stride),
        c(k.sh_off),
        v(&k.rms_eps),
    ]);
    if let Some(p) = k.pre {
        args.extend([v(&p.hc_eps), v(&p.norm_eps), c(p.stride)]);
    }
    let (_, grid_x) = post_rms_grid_x(k.rows, k.pre);
    args.push(c(mask));
    vec![Launch {
        args,
        shape: Shape::grid((grid_x, k.split_k), post_rms_threads(k.pre)),
    }]
}

fn post_rms_load(k: &MhcPostRms, _: usize) -> Option<Load> {
    let (r, dim, depth, ks) = (k.rows, k.dim, k.dim * 4, k.split_k);
    let (n_tiles, grid_x) = post_rms_grid_x(r, k.pre);
    let threads = post_rms_threads(k.pre);
    let loops = n_tiles.div_ceil(grid_x);
    let mut trip = Ops::default();
    (
        trip.loads,
        trip.stores,
        trip.bf16_flops,
        trip.float,
        trip.width,
    ) = (4.5, 1.0, 1536.0, 16.0, 8.0);
    let wb = if k.w_bf16 { 2 } else { 4 };
    let pre_rd = k.pre.map_or(0, |p| flag_bytes(p.bf16, 1, dim) as usize);
    let pre_wr = k.pre.map_or(0, |_| 2 * r * dim);
    let rd = (2 * r * depth + 2 * r * dim + wb * 24 * depth + pre_rd) as f64;
    let wr = (2 * r * depth + pre_wr) as f64 + flag_bytes(k.bf16, 6, r * 24);
    let bk = if k.pre.is_some_and(|p| p.bk128) {
        128
    } else {
        64
    };
    Some(Load {
        threads: grid_x * ks * threads,
        group: threads,
        trips: ((depth / bk).div_ceil(ks).max(1) * loops) as f64,
        trip,
        reads: vec![rd],
        written: wr,
        flight: 24.0,
        group_bytes: post_rms_smem(k.pre) as f64,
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

struct PostRmsSite {
    post_id: T,
    pm: PostMixMatch,
    w_id: T,
    scale: T,
    base: T,
    rows: usize,
    depth: usize,
    rms_eps: f32,
    w_bf16: bool,
    bf16: u8,
}

fn match_post_rms_site(tree: &Tree, at: T, want_post: Option<T>) -> Option<PostRmsSite> {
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
    let post_id = tree.strip_reshapes(tree.node(rms_id).args[0]);
    if want_post.is_some_and(|w| w != post_id)
        || !tree.root(post_id)
        || tree.elements(post_id) != rows * depth
    {
        return None;
    }
    let pm = match_post_mix(tree, post_id)?;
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
    let bf16 = bf16_mask(&[
        true,
        true,
        form_bf16(tree.node(pm.post).form)?,
        form_bf16(tree.node(pm.comb_in).form)?,
        form_bf16(tree.node(scale).form)?,
        form_bf16(tree.node(base).form)?,
        form_bf16(writable(tree.node(at).form))?,
    ]);
    Some(PostRmsSite {
        post_id,
        pm,
        w_id,
        scale,
        base,
        rows,
        depth,
        rms_eps,
        w_bf16,
        bf16,
    })
}

fn build_kernel(
    s: &PostRmsSite,
    port: &'static MhcPort,
    tune: MhcPortTune,
    min_blocks: Option<usize>,
    stream: bool,
    split_k: usize,
    pre: Option<PreCfg>,
) -> MhcPostRms {
    MhcPostRms {
        rows: s.rows,
        row_off: s.pm.row_off,
        dim: s.pm.dim,
        scale_post: s.pm.scale,
        fused: s.pm.fused,
        sh_iters: s.pm.sh_it,
        sh_eps: s.pm.sh_eps,
        sh_stride: s.pm.sh_st,
        sh_off: s.pm.sh_off,
        rms_eps: s.rms_eps,
        bf16: s.bf16,
        w_bf16: s.w_bf16,
        port,
        tune,
        min_blocks,
        stream,
        split_k,
        pre,
    }
}

pub(crate) fn propose_post_rms(tree: &Tree, at: T, port: &'static MhcPort) -> Option<Vec<Draft>> {
    let s = match_post_rms_site(tree, at, None)?;
    let tgt = plan_target(tree, s.rows);
    let tune_k = PostRmsTune::at(&tree.knobs, tgt);
    if tune_k.enable() == 0 {
        return None;
    }
    let (rtiles, chunks) = (s.rows.div_ceil(32).max(1), s.pm.dim / 64);
    let split_k = tune_k.split_k().map_or_else(
        || auto_split_k(rtiles, chunks),
        |v| v.clamp(1, chunks.max(1)),
    );
    let kernel = build_kernel(
        &s,
        port,
        port.tune(&tree.knobs, &tgt),
        tune_k.min_blocks(),
        tune_k.stream() != 0,
        split_k,
        None,
    );
    let reads = [
        s.pm.hyper,
        s.pm.y,
        s.pm.post,
        s.pm.comb_in,
        s.w_id,
        s.scale,
        s.base,
    ];
    let mut draft = Draft::new(kernel, reads, s.rows * 24)
        .also(s.post_id, s.rows * s.depth)
        .choice(2);
    if split_k > 1 {
        draft = draft.scratch(rtiles * split_k * 896).counters(rtiles);
    }
    Some(vec![draft])
}

fn match_pre_sliced(tree: &Tree, mix_t: T) -> Option<(T, T, usize, usize, usize, f32, usize)> {
    let n = tree.node(mix_t);
    let Term::Op(Op::Mix(axis)) = n.term else {
        return None;
    };
    let (hyper, pre) = (n.args[0], n.args[1]);
    let hs = &tree.node(hyper).shape;
    let rank = hs.len();
    if rank < 2 || axis as usize != rank - 2 || hs[rank - 2] != 4 {
        return None;
    }
    let (dim, rows): (usize, usize) = (hs[rank - 1], hs[..rank - 2].iter().product());
    if rows < 16 || !dim.is_multiple_of(64) {
        return None;
    }
    let (pre_in, mut row_off, mut whole) =
        peel_axis0_slice(tree, pre, rows, 1).unwrap_or((pre, 0, rows));
    if tree.root(pre_in) {
        return None;
    }
    let Term::Stage(Stage::Shift(hc_eps)) = tree.node(pre_in).term else {
        return None;
    };
    let sl0 = tree.inner(
        tree.node(pre_in).args[0],
        &Term::Stage(Stage::Act(Act::Sigmoid)),
    )?[0];
    let sl = if whole == rows {
        match peel_axis0_slice(tree, sl0, rows, 1) {
            Some((inner, o, w)) => {
                (row_off, whole) = (o, w);
                inner
            }
            None => sl0,
        }
    } else {
        sl0
    };
    let (mut scaled, stride) = peel_scaled_slice(tree, sl, whole, 0, 4).map_or_else(
        || (tree.elements(sl) == whole * 4).then_some((sl, 4)),
        |s| Some((s, 24)),
    )?;
    if whole == rows
        && let Some((inner, o, _)) = peel_axis0_slice(tree, scaled, rows, 1)
    {
        (scaled, row_off) = (inner, o);
    }
    Some((hyper, scaled, rows, dim, row_off, hc_eps, stride))
}

pub(crate) fn propose_post_rms_pre(
    tree: &Tree,
    at: T,
    port: &'static MhcPort,
) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let Term::Stage(Stage::RmsNorm { eps: norm_eps }) = end.term else {
        return None;
    };
    if tree.root(end.args[0]) || form_bf16(writable(end.form)) != Some(true) {
        return None;
    }
    let (post_id, pre_sc, rows, dim, pre_off, hc_eps, stride) =
        match_pre_sliced(tree, end.args[0])?;
    if !tree.root(post_id) {
        return None;
    }
    let gain = strip_broadcast_views(tree, end.args[1]);
    if tree.node(gain).shape != [dim] {
        return None;
    }
    let tgt = plan_target(tree, rows);
    let tune_k = PostRmsPreTune::at(&tree.knobs, tgt);
    if tune_k.enable() == 0 || rows < tune_k.min_rows() {
        return None;
    }
    let pre_bf16 = bf16_mask(&[
        form_bf16(tree.node(pre_sc).form)?,
        form_bf16(tree.node(gain).form)?,
    ]);
    let mut found = None;
    for idx in (post_id.0 + 1)..at.0 {
        let cand = T(idx);
        if let Some(s) = match_post_rms_site(tree, cand, Some(post_id))
            && s.rows == rows
            && s.pm.dim == dim
        {
            found = Some((cand, s));
            break;
        }
    }
    let (proj_id, s) = found?;
    let r16_mode = tune_k.rows16();
    let bk128 = r16_mode >= 2 && dim.is_multiple_of(128);
    let pre = PreCfg {
        row_off: pre_off,
        stride,
        hc_eps,
        norm_eps,
        max_ctas: tune_k.max_ctas(),
        rows16: r16_mode != 0,
        bk128,
        bf16: pre_bf16,
    };
    let kernel = build_kernel(
        &s,
        port,
        port.tune(&tree.knobs, &tgt),
        Some(tune_k.min_blocks()),
        tune_k.stream() != 0,
        1,
        Some(pre),
    );
    let reads = [
        s.pm.hyper,
        s.pm.y,
        s.pm.post,
        s.pm.comb_in,
        s.w_id,
        s.scale,
        s.base,
        pre_sc,
        gain,
    ];
    let draft = Draft::new(kernel, reads, rows * dim)
        .also(proj_id, rows * 24)
        .also(s.post_id, rows * s.depth)
        .choice(3);
    Some(vec![draft])
}
