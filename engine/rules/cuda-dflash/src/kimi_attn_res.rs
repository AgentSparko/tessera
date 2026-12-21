//! Fused weighted-RMS depth attention residual and output RMSNorm rule.

use crate::kit::{flag_bf16, flag_bytes, form_bf16, plan_target};
use tessera_graph::{DType, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::kernels::GatherRows;
use tessera_lower::{
    Arg, Backend, Draft, Extent, GUESS, Home, Kernel, Launch, Load, Read, Shape, Source, Step, T,
    Term, Tree, define_prefix, load_key, prefixed,
};

const LANES: usize = 32;
const WIDE: usize = 4;
const MAX_PREV: usize = 31;
const MAX_V8_SLOTS: usize = 4;
const SPLIT_PART_STRIDE: usize = 65;
pub(crate) const MAX_ROWS: usize = i32::MAX as usize;
pub(crate) const MAX_WIDTH: usize = (u32::MAX as usize) - 4096;

const F_HAS_ONORM: u8 = 1 << 6;

tessera_lower::knob_table! {
    kernel "kimi_attn_res_v8" as KarV8Tune;
    vec8 = 1, knob 0..=1;
    cache, knob 0..=16, unset;
    warps, knob 1..=32, unset;
    min_groups, knob 1..=4, unset;
    gather_last = 1, knob 0..=1;
    stream_ld = 0, knob 0..=2;
    stream_ld = 1, chip "sm_121";
    split_h, knob 0..=16, unset;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct KarSplitCfg {
    splits: usize,
    score_warps: usize,
    score_slots: usize,
    score_mg: usize,
}

fn pick_split_h(site: &KarSite, v8: &KarV8Cfg, tune: &KarV8Tune) -> Option<KarSplitCfg> {
    if site.width < 4096 || !site.width.is_multiple_of(8) {
        return None;
    }
    let rows = site.outer.most();
    let splits = match tune.split_h() {
        Some(1) => return None,
        Some(0) | None => {
            if rows > 8 {
                return None;
            }
            if rows <= 2 {
                7
            } else if rows <= 4 {
                4
            } else {
                2
            }
        }
        Some(s) => s,
    };
    if splits < 2 {
        return None;
    }
    let chunk_v8 = (site.width / 8).div_ceil(splits);
    let score_warps = chunk_v8.div_ceil(LANES).clamp(1, 32);
    let score_slots = chunk_v8.div_ceil(score_warps * LANES);
    if score_slots == 0 || score_slots > MAX_V8_SLOTS || v8.slots > MAX_V8_SLOTS {
        return None;
    }
    let score_mg = if score_warps <= 8 {
        4
    } else if score_warps <= 16 {
        2
    } else {
        1
    };
    Some(KarSplitCfg {
        splits,
        score_warps,
        score_slots,
        score_mg,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct KarV8Cfg {
    warps: usize,
    min_groups: usize,
    slots: usize,
    cache: usize,
    j_bf16: bool,
    l_bf16: bool,
    stream_ld: usize,
}

fn pick_v8(site: &KarSite, v8: &KarV8Tune) -> Option<KarV8Cfg> {
    if v8.vec8() == 0 || !site.width.is_multiple_of(8) {
        return None;
    }
    let j_bf16 = flag_bf16(site.flags, 0);
    let l_bf16 = flag_bf16(site.flags, 1);
    let auto_warps = if site.width <= 4096 {
        site.width.div_ceil(256).clamp(4, 16)
    } else if site.width <= 8192 {
        site.width.div_ceil(256).clamp(16, 32)
    } else {
        site.width.div_ceil(512).clamp(16, 32)
    };
    let warps = v8.warps().unwrap_or(auto_warps);
    let slots = site.width.div_ceil(warps * LANES * 8);
    if slots == 0 || slots > MAX_V8_SLOTS {
        return None;
    }
    let j_regs = if j_bf16 { 4 } else { 8 };
    let l_regs = if l_bf16 { 4 } else { 8 };
    let default_mg = if warps <= 16 && slots == 1 { 2 } else { 1 };
    let min_groups = v8.min_groups().unwrap_or(default_mg);
    // Register budget per thread (8-reg granularity for 65536 regs/SM).
    let max_regs = (65536 / (warps * LANES * min_groups).max(1)) & !7;
    let overhead = slots * 4 + 32;
    let budget = max_regs.saturating_sub(overhead);
    let max_cache = if budget >= slots * l_regs {
        1 + (budget - slots * l_regs) / (slots * j_regs)
    } else {
        0
    }
    .min(16);
    let cache = v8
        .cache()
        .map_or((site.prev + 1).min(max_cache), |c| c.min(site.prev + 1));
    Some(KarV8Cfg {
        warps,
        min_groups,
        slots,
        cache,
        j_bf16,
        l_bf16,
        stream_ld: v8.stream_ld(),
    })
}

fn prepend_defines(src: Source, defs: &[(&str, usize)]) -> Source {
    let Source::Fixed { text, entry } = src else {
        return src;
    };
    let vals: Vec<String> = defs.iter().map(|(_, v)| format!("{v}u")).collect();
    let pairs: Vec<(&str, &str)> = defs
        .iter()
        .zip(vals.iter())
        .map(|((k, _), v)| (*k, v.as_str()))
        .collect();
    let prefix = define_prefix(pairs).expect("valid define");
    Source::only(Backend::Cuda, prefixed(&prefix, text[Backend::Cuda]), entry)
}

mod base {
    use super::propose;
    use tessera_lower::{Draft, T, Tree};

    const REQ: &[&str] = &["warps", "trips"];

    tessera_lower::kernel_base! {
        kernel "kimi_attn_res";
        abstract {}
        concrete {
            warps: KAR_WARPS = 16, knob 1..=32;
            trips: KAR_TRIPS = 4, knob 1..=8;
            min_groups: KAR_MIN_GROUPS = 1, knob 1..=16;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        REQ
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        propose(tree, at, port)
    }
}

tessera_lower::kernel_module! {
    file = "kimi_attn_res.cu",
    base = base,
    rule = "kimi_attn_res_cuda",
}

pub(crate) fn check_bounds(rows: usize, prev: usize, width: usize) -> Option<()> {
    if rows == 0
        || rows > MAX_ROWS
        || !(1..=MAX_PREV).contains(&prev)
        || width == 0
        || width > MAX_WIDTH
        || !width.is_multiple_of(WIDE)
    {
        return None;
    }
    u32::try_from(rows).ok()?;
    u32::try_from(prev).ok()?;
    u32::try_from(width).ok()?;
    rows.checked_mul(prev)?.checked_mul(width)?.checked_mul(4)?;
    Some(())
}

fn strip_reshapes(tree: &Tree, mut t: T) -> Option<T> {
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        form_bf16(plain(tree.node(t).form))?;
        t = tree.node(t).args[0];
    }
    Some(t)
}

/// Fused weighted-RMS depth attention residual kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.has_onorm() { "kimi_attn_res_norm_cuda" } else { "kimi_attn_res_cuda" },
    sizes = [self.outer.most(), self.prev, self.width],
    work = self.outer.most() * (self.prev + 1) * self.width,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    accepts = kar_accepts,
    emits = kar_emits,
    needs = PORT.module.needs(self.group_bytes(), self.warps() * LANES),
    source = kar_source(self),
    launches = kar_launches,
    load = kar_load,
    load_key = load_key((
        self.outer.most(),
        self.prev,
        self.width,
        self.flags,
        self.tune,
        self.v8,
    )),
    pdl,
)]
struct KimiAttnRes {
    outer: Extent,
    prev: usize,
    width: usize,
    res_eps: f32,
    out_eps: f32,
    /// Bits 0..=5 select BF16 I/O and bit 6 enables `out_norm`.
    flags: u8,
    tune: base::Tune,
    v8: Option<KarV8Cfg>,
}

impl KimiAttnRes {
    fn has_onorm(&self) -> bool {
        (self.flags & F_HAS_ONORM) != 0
    }

    fn warps(&self) -> usize {
        self.v8.map_or(self.tune.warps(), |c| c.warps)
    }

    fn group_bytes(&self) -> usize {
        let warps = self.warps();
        // Shared buffers: `red_dot`, `red_sq`, `rms_red`, `s_wt`, and `s_bad_mask`.
        (4 * (warps * 65 + 33)).next_multiple_of(16)
    }
}

fn kar_source(k: &KimiAttnRes) -> Source {
    let Some(c) = k.v8 else {
        return PORT.source(k.tune, "kar_mix");
    };
    let src = PORT.source(k.tune, "kar_mix_v8");
    prepend_defines(
        src,
        &[
            ("KAR_V8_WARPS", c.warps),
            ("KAR_V8_MIN_GROUPS", c.min_groups),
            ("KAR_SLOTS", c.slots),
            ("KAR_CACHE", c.cache),
            ("KAR_V8_J_BF16", usize::from(c.j_bf16)),
            ("KAR_V8_L_BF16", usize::from(c.l_bf16)),
            ("KAR_V8_STREAM_LD", c.stream_ld),
        ],
    )
}

fn kar_input_ok(flags: u8, input: usize, form: &dyn Stored) -> bool {
    let bit = match input {
        0..=3 => input as u8,
        4 if (flags & F_HAS_ONORM) != 0 => 4,
        _ => return false,
    };
    form_bf16(form) == Some(flag_bf16(flags, bit))
}

fn kar_accepts(k: &KimiAttnRes, input: usize, form: &dyn Stored) -> bool {
    kar_input_ok(k.flags, input, form)
}

fn kar_emits(k: &KimiAttnRes, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(flag_bf16(k.flags, 5))
}

fn kar_mix_launches(
    step: &Step,
    outer: Extent,
    dims: [usize; 2],
    threads: usize,
    eps: [f32; 2],
    flags: u8,
    splits: Option<usize>,
) -> Vec<Launch> {
    let has_onorm = (flags & F_HAS_ONORM) != 0;
    let onorm = if has_onorm {
        step.read(4)
    } else {
        step.read(2)
    };
    let mut args = vec![step.read(0), step.read(1), step.read(2), step.read(3), onorm];
    if splits.is_some() {
        args.push(step.read(if has_onorm { 5 } else { 4 }));
    }
    args.extend([
        step.out(),
        Arg::size(outer),
        Arg::count(dims[0]),
        Arg::count(dims[1]),
    ]);
    if let Some(s) = splits {
        args.push(Arg::count(s));
    }
    args.extend([
        Arg::value(&eps[0]),
        Arg::value(&eps[1]),
        Arg::count(flags as usize),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: outer.most(),
            down: 1,
            threads,
        },
    }]
}

fn kar_launches(k: &KimiAttnRes, step: &Step) -> Vec<Launch> {
    kar_mix_launches(
        step,
        k.outer,
        [k.prev, k.width],
        k.warps() * LANES,
        [k.res_eps, k.out_eps],
        k.flags,
        None,
    )
}

fn kar_mix_load(
    flags: u8,
    outer: usize,
    prev: usize,
    width: usize,
    threads: usize,
    group_bytes: usize,
    extra_read: Option<f64>,
) -> Option<Load> {
    let mut reads = vec![
        flag_bytes(flags, 0, outer * prev * width),
        flag_bytes(flags, 1, outer * width),
        flag_bytes(flags, 2, width),
        flag_bytes(flags, 3, width),
    ];
    if (flags & F_HAS_ONORM) != 0 {
        reads.push(flag_bytes(flags, 4, width));
    }
    if let Some(extra) = extra_read {
        reads.push(extra);
    }
    Some(Load {
        threads: outer * threads,
        group: threads,
        trips: (prev + 1) as f64,
        reads,
        written: flag_bytes(flags, 5, outer * width),
        flight: 256.0,
        group_bytes: group_bytes as f64,
        ..Load::default()
    })
}

struct GatherLast {
    last_gr: T,
    inner_last: T,
    len: usize,
    start: usize,
    wire: DType,
    bf16: bool,
}

fn kar_load(k: &KimiAttnRes, _: usize) -> Option<Load> {
    kar_mix_load(
        k.flags,
        k.outer.most(),
        k.prev,
        k.width,
        k.warps() * LANES,
        k.group_bytes(),
        None,
    )
}

struct KarSite {
    outer: Extent,
    prev: usize,
    width: usize,
    res_eps: f32,
    out_eps: f32,
    joined: T,
    last: T,
    res_norm: T,
    res_proj: T,
    out_norm: Option<T>,
    flags: u8,
    gathered: Option<GatherLast>,
}

fn peel_concat(
    tree: &Tree,
    v_id: T,
    outer_ext: &[Extent],
    depth: usize,
    width: usize,
) -> Option<(T, T, usize)> {
    let cat_id = strip_reshapes(tree, v_id)?;
    if tree.root(cat_id) || tree.node(cat_id).term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    let cat = tree.node(cat_id);
    form_bf16(plain(cat.form))?;
    let [a_id, b_id] = cat.args[..] else {
        return None;
    };
    let (a, b) = (tree.node(a_id), tree.node(b_id));
    let (a_last, b_last) = (*a.extents.last()?, *b.extents.last()?);
    let (Extent::Fixed(a_cols), Extent::Fixed(b_cols)) = (a_last, b_last) else {
        return None;
    };
    if width == 0 || !a_cols.is_multiple_of(width) || b_cols != width {
        return None;
    }
    let a_pre = &a.extents[..a.extents.len() - 1];
    let b_pre = &b.extents[..b.extents.len() - 1];
    let prev = a_cols / width;
    if a_pre != outer_ext || b_pre != outer_ext || prev + 1 != depth {
        return None;
    }
    Some((a_id, b_id, prev))
}

fn match_score_branch(
    tree: &Tree,
    branch: T,
    want_src: T,
    outer_ext: &[Extent],
    want_cols: usize,
    width: usize,
) -> Option<(T, T, f32)> {
    let b_node = tree.node(branch);
    let b_len = b_node.extents.len();
    if b_len == 0
        || &b_node.extents[..b_len - 1] != outer_ext
        || *b_node.extents.last()? != Extent::Fixed(want_cols)
    {
        return None;
    }
    let mat_id = strip_reshapes(tree, branch)?;
    if tree.root(mat_id) || tree.node(mat_id).term != Term::Op(Op::Matmul) {
        return None;
    }
    form_bf16(plain(tree.node(mat_id).form))?;
    let [rn_id, proj] = tree.node(mat_id).args[..] else {
        return None;
    };
    if tree.elements(proj) != width || tree.node(proj).shape.as_slice() != [1, width] {
        return None;
    }
    if tree.root(rn_id) {
        return None;
    }
    let rn = tree.node(rn_id);
    form_bf16(plain(rn.form))?;
    let Term::Stage(Stage::RmsNorm { eps }) = rn.term else {
        return None;
    };
    if !eps.is_finite() || eps < 0.0 {
        return None;
    }
    let [src, norm] = rn.args[..] else {
        return None;
    };
    let s_ext = &tree.node(src).extents;
    let s_ok = *s_ext.last()? == Extent::Fixed(width)
        && ((want_cols == 1 && &s_ext[..s_ext.len() - 1] == outer_ext)
            || (s_ext.len() == outer_ext.len() + 2
                && &s_ext[..outer_ext.len()] == outer_ext
                && s_ext[outer_ext.len()] == Extent::Fixed(want_cols)));
    if !s_ok || tree.node(norm).shape.as_slice() != [width] {
        return None;
    }
    if strip_reshapes(tree, src)? != want_src {
        return None;
    }
    Some((norm, proj, eps))
}

fn match_gathered_last(
    tree: &Tree,
    c1: T,
    last: T,
    outer_ext: &[Extent],
    width: usize,
) -> Option<((T, T, f32), GatherLast)> {
    if outer_ext.is_empty() {
        return None;
    }
    let c1n = tree.node(c1);
    if c1n.extents.len() != outer_ext.len() + 1
        || &c1n.extents[..outer_ext.len()] != outer_ext
        || *c1n.extents.last()? != Extent::Fixed(1)
    {
        return None;
    }
    let (c1_gr, last_gr) = (strip_reshapes(tree, c1)?, strip_reshapes(tree, last)?);
    if tree.outputs.iter().any(|&(o, _)| o == c1_gr) {
        return None;
    }
    let (cn, ln) = (tree.node(c1_gr), tree.node(last_gr));
    if cn.term != Term::Stage(Stage::GatherRows) || ln.term != Term::Stage(Stage::GatherRows) {
        return None;
    }
    let ([inner_c1], [inner_last]) = (cn.args.as_slice(), ln.args.as_slice()) else {
        return None;
    };
    form_bf16(plain(cn.form))?;
    form_bf16(plain(ln.form))?;
    let il_node = tree.node(*inner_last);
    form_bf16(plain(il_node.form))?;
    let il_ext = &il_node.extents;
    if il_ext.len() != outer_ext.len() + 1 || *il_ext.last()? != Extent::Fixed(width) {
        return None;
    }
    let inner_outer = &il_ext[..outer_ext.len()];
    if inner_outer[1..] != outer_ext[1..] {
        return None;
    }
    let (ranks, rank, _) = tree.overlap_info(1024, 1, 1)?;
    let (row_first, row_count) = tessera_graph::Parts::even(ranks).rows(ln.shape[0], rank);
    let w_tail: usize = ln.shape[1..].iter().product();
    if row_count == 0
        || il_node.shape.first() != Some(&row_count)
        || tree.elements(*inner_last) != row_count * w_tail
    {
        return None;
    }
    let wire = tree.wire(last_gr)?;
    let len = tree.elements(last_gr);
    let start = row_first * w_tail;
    let bf16 = il_node.form.name() == "bf16" && ln.form.name() == "bf16";
    let want_src = strip_reshapes(tree, *inner_last)?;
    let branch = match_score_branch(tree, *inner_c1, want_src, inner_outer, 1, width)?;
    Some((
        branch,
        GatherLast {
            last_gr,
            inner_last: *inner_last,
            len,
            start,
            wire,
            bf16,
        },
    ))
}

fn match_site(tree: &Tree, at: T) -> Option<KarSite> {
    let at_node = tree.node(at);
    let out_bf16 = form_bf16(writable(at_node.form))?;
    let (mix_id, out_norm, out_eps) = match at_node.term {
        Term::Stage(Stage::RmsNorm { eps }) => {
            if !eps.is_finite() || eps < 0.0 {
                return None;
            }
            let [mix_id, onorm] = at_node.args[..] else {
                return None;
            };
            if tree.root(mix_id) {
                return None;
            }
            form_bf16(plain(tree.node(mix_id).form))?;
            (mix_id, Some(onorm), eps)
        }
        Term::Op(Op::Mix(_)) => (at, None, 0.0),
        _ => return None,
    };

    let mix = tree.node(mix_id);
    let Term::Op(Op::Mix(axis)) = mix.term else {
        return None;
    };
    let [v_id, probs_id] = mix.args[..] else {
        return None;
    };
    let axis = axis as usize;
    let v_node = tree.node(v_id);
    let Extent::Fixed(depth) = *v_node.extents.get(axis)? else {
        return None;
    };
    if !v_node.extents[axis + 1..]
        .iter()
        .all(|e| matches!(e, Extent::Fixed(_)))
    {
        return None;
    }
    let width: usize = v_node.shape[axis + 1..].iter().product();
    let outer_ext = &v_node.extents[..axis];
    let outer = match outer_ext {
        [] => Extent::Fixed(1),
        [one] => *one,
        many if many.iter().all(|e| matches!(e, Extent::Fixed(_))) => {
            Extent::Fixed(v_node.shape[..axis].iter().product())
        }
        _ => return None,
    };
    let (joined, last, prev) = peel_concat(tree, v_id, outer_ext, depth, width)?;
    check_bounds(outer.most(), prev, width)?;
    if out_norm.is_some() && *mix.extents.last()? != Extent::Fixed(width) {
        return None;
    }

    let j_bf16 = form_bf16(plain(tree.node(joined).form))?;
    let l_bf16 = form_bf16(plain(tree.node(last).form))?;
    let on_bf16 = match out_norm {
        Some(on) => {
            if tree.node(on).shape.as_slice() != [width] {
                return None;
            }
            form_bf16(plain(tree.node(on).form))?
        }
        None => false,
    };

    let probs = strip_reshapes(tree, probs_id)?;
    if tree.root(probs) || tree.node(probs).term != Term::Stage(Stage::Softmax) {
        return None;
    }
    form_bf16(plain(tree.node(probs).form))?;
    let cat_scores = strip_reshapes(tree, tree.node(probs).args[0])?;
    if tree.root(cat_scores) || tree.node(cat_scores).term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    form_bf16(plain(tree.node(cat_scores).form))?;
    let cs_ext = &tree.node(cat_scores).extents;
    if cs_ext.len() != outer_ext.len() + 1
        || &cs_ext[..outer_ext.len()] != outer_ext
        || *cs_ext.last()? != Extent::Fixed(depth)
        || tree.node(probs).extents != *cs_ext
    {
        return None;
    }
    let [c0, c1] = tree.node(cat_scores).args[..] else {
        return None;
    };
    let (rn0, rp0, eps0) = match_score_branch(tree, c0, joined, outer_ext, prev, width)?;
    let (gathered, (rn1, rp1, eps1)) =
        if let Some(m) = match_score_branch(tree, c1, last, outer_ext, 1, width) {
            (None, m)
        } else {
            let (m, g) = match_gathered_last(tree, c1, last, outer_ext, width)?;
            (Some(g), m)
        };
    if rn0 != rn1 || rp0 != rp1 || eps0 != eps1 {
        return None;
    }
    let rn_bf16 = form_bf16(plain(tree.node(rn0).form))?;
    let rp_bf16 = form_bf16(plain(tree.node(rp0).form))?;

    let is_static_w = |id| {
        matches!(
            tree.node(id).term,
            Term::Leaf(Home::Weight(_) | Home::Part(..))
        )
    };
    let static_w = is_static_w(rn0) && is_static_w(rp0);

    let flags = u8::from(j_bf16)
        | (u8::from(l_bf16) << 1)
        | (u8::from(rn_bf16) << 2)
        | (u8::from(rp_bf16) << 3)
        | (u8::from(on_bf16) << 4)
        | (u8::from(out_bf16) << 5)
        | (u8::from(out_norm.is_some()) << 6)
        | (u8::from(static_w) << 7);

    Some(KarSite {
        outer,
        prev,
        width,
        res_eps: eps0,
        out_eps,
        joined,
        last,
        res_norm: rn0,
        res_proj: rp0,
        out_norm,
        flags,
        gathered,
    })
}

/// Split-H Stage 1: multi-CTA partial `(dot, sq)` reduction.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "kimi_attn_res_split_score_cuda",
    sizes = [self.outer.most(), self.prev, self.width, self.split.splits],
    work = self.outer.most() * (self.prev + 1) * self.width,
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    accepts = kar_split_score_accepts,
    emits = form.name() == "f32",
    needs = PORT.module.needs(self.group_bytes(), self.split.score_warps * LANES),
    source = kar_split_score_source(self),
    launches = kar_split_score_launches,
    load = kar_split_score_load,
    load_key = load_key((
        self.outer.most(),
        self.prev,
        self.width,
        self.flags,
        self.tune,
        self.v8,
        self.split,
    )),
    pdl,
)]
struct KimiAttnResSplitScore {
    outer: Extent,
    prev: usize,
    width: usize,
    flags: u8,
    tune: base::Tune,
    v8: KarV8Cfg,
    split: KarSplitCfg,
}

impl KimiAttnResSplitScore {
    fn group_bytes(&self) -> usize {
        (4 * (self.split.score_warps * 64 + 2)).next_multiple_of(16)
    }
}

fn kar_split_score_source(k: &KimiAttnResSplitScore) -> Source {
    let src = PORT.source(k.tune, "kar_split_score");
    prepend_defines(
        src,
        &[
            ("KAR_V8_WARPS", k.split.score_warps),
            ("KAR_V8_MIN_GROUPS", k.split.score_mg),
            ("KAR_SLOTS", k.split.score_slots),
            ("KAR_CACHE", 0),
            ("KAR_V8_J_BF16", usize::from(k.v8.j_bf16)),
            ("KAR_V8_L_BF16", usize::from(k.v8.l_bf16)),
        ],
    )
}

fn kar_split_score_accepts(k: &KimiAttnResSplitScore, input: usize, form: &dyn Stored) -> bool {
    if input > 3 {
        return false;
    }
    form_bf16(form) == Some(flag_bf16(k.flags, input as u8))
}

fn kar_split_score_launches(k: &KimiAttnResSplitScore, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.split.splits,
        down: k.outer.most(),
        threads: k.split.score_warps * LANES,
    };
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
            Arg::size(k.outer),
            Arg::count(k.prev),
            Arg::count(k.width),
            Arg::count(k.split.splits),
            Arg::count(k.flags as usize),
        ],
        shape,
    }]
}

fn kar_split_score_load(k: &KimiAttnResSplitScore, _: usize) -> Option<Load> {
    let outer = k.outer.most();
    let threads = k.split.score_warps * LANES;
    Some(Load {
        threads: outer * k.split.splits * threads,
        group: threads,
        trips: (k.prev + 1) as f64,
        reads: vec![
            flag_bytes(k.flags, 0, outer * k.prev * k.width),
            flag_bytes(k.flags, 1, outer * k.width),
            flag_bytes(k.flags, 2, k.width),
            flag_bytes(k.flags, 3, k.width),
        ],
        written: (4 * outer * k.split.splits * SPLIT_PART_STRIDE) as f64,
        flight: 256.0,
        group_bytes: k.group_bytes() as f64,
        ..Load::default()
    })
}

/// Split-H Stage 2: softmax, weighted mix, and optional RMSNorm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.has_onorm() { "kimi_attn_res_split_norm_cuda" } else { "kimi_attn_res_split_cuda" },
    sizes = [self.outer.most(), self.prev, self.width, self.splits],
    work = self.outer.most() * (self.prev + 1) * self.width,
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    accepts = kar_split_finish_accepts,
    emits = kar_split_finish_emits,
    needs = PORT.module.needs(self.group_bytes(), self.v8.warps * LANES),
    source = kar_split_finish_source(self),
    launches = kar_split_finish_launches,
    load = kar_split_finish_load,
    load_key = load_key((
        self.outer.most(),
        self.prev,
        self.width,
        self.splits,
        self.flags,
        self.tune,
        self.v8,
    )),
    pdl,
)]
struct KimiAttnResSplitFinish {
    outer: Extent,
    prev: usize,
    width: usize,
    splits: usize,
    res_eps: f32,
    out_eps: f32,
    flags: u8,
    tune: base::Tune,
    v8: KarV8Cfg,
}

impl KimiAttnResSplitFinish {
    fn has_onorm(&self) -> bool {
        (self.flags & F_HAS_ONORM) != 0
    }

    fn group_bytes(&self) -> usize {
        (4 * (self.v8.warps + 34)).next_multiple_of(16)
    }
}

fn kar_split_finish_source(k: &KimiAttnResSplitFinish) -> Source {
    let src = PORT.source(k.tune, "kar_split_finish");
    prepend_defines(
        src,
        &[
            ("KAR_V8_WARPS", k.v8.warps),
            ("KAR_V8_MIN_GROUPS", k.v8.min_groups),
            ("KAR_SLOTS", k.v8.slots),
            ("KAR_CACHE", 0),
            ("KAR_V8_J_BF16", usize::from(k.v8.j_bf16)),
            ("KAR_V8_L_BF16", usize::from(k.v8.l_bf16)),
        ],
    )
}

fn kar_split_finish_accepts(k: &KimiAttnResSplitFinish, input: usize, form: &dyn Stored) -> bool {
    let part_idx = if k.has_onorm() { 5 } else { 4 };
    if input == part_idx {
        return form.name() == "f32";
    }
    kar_input_ok(k.flags, input, form)
}

fn kar_split_finish_emits(k: &KimiAttnResSplitFinish, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(flag_bf16(k.flags, 5))
}

fn kar_split_finish_launches(k: &KimiAttnResSplitFinish, step: &Step) -> Vec<Launch> {
    kar_mix_launches(
        step,
        k.outer,
        [k.prev, k.width],
        k.v8.warps * LANES,
        [k.res_eps, k.out_eps],
        k.flags,
        Some(k.splits),
    )
}

fn kar_split_finish_load(k: &KimiAttnResSplitFinish, _: usize) -> Option<Load> {
    let outer = k.outer.most();
    kar_mix_load(
        k.flags,
        outer,
        k.prev,
        k.width,
        k.v8.warps * LANES,
        k.group_bytes(),
        Some((4 * outer * k.splits * SPLIT_PART_STRIDE) as f64),
    )
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    let site = match_site(tree, at)?;
    let target = plan_target(tree, site.outer.most());
    let tune = port.tune(&tree.knobs, &target);
    let v8_tune = KarV8Tune::at(&tree.knobs, target);
    if site.gathered.is_some() && v8_tune.gather_last() == 0 {
        return None;
    }
    let legacy_tuned = tune.warps() != 16 || tune.trips() != 4 || tune.min_groups() != 1;
    let v8 = (!legacy_tuned).then(|| pick_v8(&site, &v8_tune)).flatten();
    let out_len = site.outer.most() * site.width;
    let mut drafts = Vec::new();
    let last_read = if let Some(ref g) = site.gathered {
        let gr = GatherRows { len: g.len, start: g.start, wire: g.wire, bf16: g.bf16 };
        let mut d0 = Draft::new(gr, [Read::Node(g.inner_last)], g.len);
        d0.writes = Some(g.last_gr);
        drafts.push(d0);
        Read::Draft(0)
    } else {
        Read::Node(site.last)
    };
    let mut reads = vec![
        Read::Node(site.joined),
        last_read,
        Read::Node(site.res_norm),
        Read::Node(site.res_proj),
    ];
    if let Some(v8_cfg) = v8
        && let Some(split) = pick_split_h(&site, &v8_cfg, &v8_tune)
    {
        let part_len = site.outer.most() * split.splits * SPLIT_PART_STRIDE;
        let score = KimiAttnResSplitScore {
            outer: site.outer, prev: site.prev, width: site.width,
            flags: site.flags, tune, v8: v8_cfg, split,
        };
        let finish = KimiAttnResSplitFinish {
            outer: site.outer, prev: site.prev, width: site.width,
            splits: split.splits, res_eps: site.res_eps, out_eps: site.out_eps,
            flags: site.flags, tune, v8: v8_cfg,
        };
        let score_idx = drafts.len();
        drafts.push(Draft::new(score, reads.clone(), part_len));
        if let Some(on) = site.out_norm { reads.push(Read::Node(on)); }
        reads.push(Read::Draft(score_idx));
        drafts.push(Draft::new(finish, reads, out_len));
        return Some(Ok(drafts));
    }
    let kernel = KimiAttnRes {
        outer: site.outer, prev: site.prev, width: site.width,
        res_eps: site.res_eps, out_eps: site.out_eps, flags: site.flags, tune, v8,
    };
    if let Some(on) = site.out_norm { reads.push(Read::Node(on)); }
    drafts.push(Draft::new(kernel, reads, out_len));
    Some(Ok(drafts))
}
