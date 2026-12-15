//! Fused coalesced GroupNorm with optional SiLU activation.

use tessera_codegen::prelude::*;
use tessera_graph::{Act, Op, Stage, View};
use tessera_lower::form::{Load as Stored, plain, plan_entry, writable};
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, ToArg,
    Tree,
};

const STATS_THREADS: usize = 256;
const WIDE: usize = 4;

/// Optional SiLU activation.
#[kernel]
fn gn_act(v: f32, #[build] silu: bool) -> f32 {
    if silu { v / (1.0f32 + exp(-v)) } else { v }
}

/// Pass 1: coalesced per-chunk (count, mean, m2) per group.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn gn_stats(
    #[form(x_form)] x: Buf<Dyn>,
    mut stats: BufMut<F32>,
    seqs: u32,
    pixels: u32,
    width: u32,
    groups: u32,
    chunks: u32,
    g_tiles: u32,
    g_per: u32,
    per_s: u32,
    tile_w: u32,
    row_step: u32,
    active: u32,
    #[build] wide: bool,
    #[build] x_form: &'static dyn Stored,
) {
    let blk = gid() / STATS_THREADS as u32;
    let tid = lid();
    let g_tile = blk % g_tiles;
    let rem = blk / g_tiles;
    let chunk = rem % chunks;
    let seq = rem / chunks;
    if seq >= seqs {
        return;
    }
    let g0 = g_tile * g_per;
    let c_len = (pixels + chunks - 1u32) / chunks;
    let p_start = chunk * c_len;
    let p_end = if p_start < pixels {
        if p_start + c_len < pixels {
            p_start + c_len
        } else {
            pixels
        }
    } else {
        p_start
    };
    let mut cnt = 0.0f32;
    let mut mu = 0.0f32;
    let mut m2 = 0.0f32;
    if tid < active {
        let local_c = tid % tile_w;
        let row_off = tid / tile_w;
        let local_g = local_c / per_s;
        let g = g0 + local_g;
        if g < groups {
            let c_step = g0 * per_s + local_c;
            let col = if wide { c_step * 4u32 } else { c_step };
            let p0 = p_start + row_off;
            if p0 < p_end {
                let s_base = seq as u64 * pixels as u64 * width as u64 + col as u64;
                let mut s = 0.0f32;
                let mut sq = 0.0f32;
                let mut r0 = 0.0f32;
                if wide {
                    let v0 = x.load4(s_base + p0 as u64 * width as u64);
                    r0 = v0.x;
                    let d1 = v0.y - r0;
                    let d2 = v0.z - r0;
                    let d3 = v0.w - r0;
                    s = d1 + d2 + d3;
                    sq = d1 * d1 + d2 * d2 + d3 * d3;
                    cnt = 4.0f32;
                    for p in ((p0 + row_step)..p_end).by(row_step) {
                        let v = x.load4(s_base + p as u64 * width as u64);
                        let e0 = v.x - r0;
                        let e1 = v.y - r0;
                        let e2 = v.z - r0;
                        let e3 = v.w - r0;
                        s += (e0 + e1) + (e2 + e3);
                        sq += e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
                        cnt += 4.0f32;
                    }
                } else {
                    r0 = x[s_base + p0 as u64 * width as u64];
                    cnt = 1.0f32;
                    for p in ((p0 + row_step)..p_end).by(row_step) {
                        let d = x[s_base + p as u64 * width as u64] - r0;
                        s += d;
                        sq += d * d;
                        cnt += 1.0f32;
                    }
                }
                mu = r0 + s / cnt;
                m2 = max(0.0f32, sq - s * s / cnt);
            }
        }
    }
    let mut sh_n = shared::<f32>(STATS_THREADS as u32);
    let mut sh_m = shared::<f32>(STATS_THREADS as u32);
    let mut sh_v = shared::<f32>(STATS_THREADS as u32);
    sh_n[tid] = cnt;
    sh_m[tid] = mu;
    sh_v[tid] = m2;
    barrier();
    if tid < g_per {
        let g = g0 + tid;
        if g < groups {
            let mut tot_n = 0.0f32;
            let mut tot_m = 0.0f32;
            let mut tot_v = 0.0f32;
            for ri in 0..row_step {
                let r_off = ri * tile_w + tid * per_s;
                for k in 0..per_s {
                    let st = r_off + k;
                    let nb = sh_n[st];
                    if nb > 0.0f32 {
                        let mb = sh_m[st];
                        let vb = sh_v[st];
                        if tot_n == 0.0f32 {
                            tot_n = nb;
                            tot_m = mb;
                            tot_v = vb;
                        } else {
                            let n = tot_n + nb;
                            let d = mb - tot_m;
                            tot_m += d * (nb / n);
                            tot_v += vb + d * d * (tot_n * nb / n);
                            tot_n = n;
                        }
                    }
                }
            }
            let out_off =
                ((seq as u64 * groups as u64 + g as u64) * chunks as u64 + chunk as u64) * 3u64;
            stats[out_off] = tot_n;
            stats[out_off + 1u64] = tot_m;
            stats[out_off + 2u64] = tot_v;
        }
    }
}

/// Pass 2: merges chunk stats into (mean, inv_std) per group.
#[kernel]
fn gn_merge(
    stats: Buf<F32>,
    mut params: BufMut<F32>,
    seqs: u32,
    groups: u32,
    chunks: u32,
    eps: f32,
    #[build] lanes: u32,
) {
    let sg = gid() / lanes;
    if sg >= seqs * groups {
        return;
    }
    let tid = lid();
    let mut tn = 0.0f32;
    let mut tm = 0.0f32;
    let mut tv = 0.0f32;
    for c in (tid..chunks).by(lanes) {
        let base = (sg as u64 * chunks as u64 + c as u64) * 3u64;
        let nb = stats[base];
        if nb > 0.0f32 {
            let mb = stats[base + 1u64];
            let vb = stats[base + 2u64];
            if tn == 0.0f32 {
                tn = nb;
                tm = mb;
                tv = vb;
            } else {
                let n = tn + nb;
                let d = mb - tm;
                tm += d * (nb / n);
                tv += vb + d * d * (tn * nb / n);
                tn = n;
            }
        }
    }
    let mut sh_n = shared::<f32>(lanes);
    let mut sh_m = shared::<f32>(lanes);
    let mut sh_v = shared::<f32>(lanes);
    sh_n[tid] = tn;
    sh_m[tid] = tm;
    sh_v[tid] = tv;
    barrier();
    if tid == 0 {
        let mut fn_tot = 0.0f32;
        let mut fm = 0.0f32;
        let mut fv = 0.0f32;
        for l in 0..lanes {
            let nb = sh_n[l];
            if nb > 0.0f32 {
                let mb = sh_m[l];
                let vb = sh_v[l];
                if fn_tot == 0.0f32 {
                    fn_tot = nb;
                    fm = mb;
                    fv = vb;
                } else {
                    let n = fn_tot + nb;
                    let d = mb - fm;
                    fm += d * (nb / n);
                    fv += vb + d * d * (fn_tot * nb / n);
                    fn_tot = n;
                }
            }
        }
        let inv = rsqrt(fv / max(fn_tot, 1.0f32) + eps);
        params[sg as u64 * 2u64] = fm;
        params[sg as u64 * 2u64 + 1u64] = inv;
    }
}

/// Pass 3: normalizes, scales, biases, and optionally applies SiLU.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn gn_apply(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(b_form)] b: Buf<Dyn>,
    params: Buf<F32>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    total: u32,
    pixels: u32,
    groups: u32,
    w_step: u32,
    per_s: u32,
    #[build] wide: bool,
    #[build] silu: bool,
    #[build] multi_seq: bool,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
) {
    let i = gid();
    if i >= total {
        return;
    }
    let c = i % w_step;
    let seq = if multi_seq {
        (i / w_step) / pixels
    } else {
        0u32
    };
    let g = c / per_s;
    let p_off = (seq as u64 * groups as u64 + g as u64) * 2u64;
    let mean = params[p_off];
    let inv = params[p_off + 1u64];
    if wide {
        let idx = i as u64 * 4u64;
        let col = c as u64 * 4u64;
        let v = x.load4(idx);
        let gw = w.load4(col);
        let gb = b.load4(col);
        let y0 = gn_act((v.x - mean) * inv * gw.x + gb.x, silu);
        let y1 = gn_act((v.y - mean) * inv * gw.y + gb.y, silu);
        let y2 = gn_act((v.z - mean) * inv * gw.z + gb.z, silu);
        let y3 = gn_act((v.w - mean) * inv * gw.w + gb.w, silu);
        out.store4(idx, F32x4::new(y0, y1, y2, y3));
    } else {
        let idx = i as u64;
        let col = c as u64;
        let y = gn_act((x[idx] - mean) * inv * w[col] + b[col], silu);
        out[idx] = y;
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "group_norm_stats",
    sizes = [self.seqs.most(), self.pixels, self.groups, self.per, self.chunks],
    work = self.seqs.most() * self.pixels * self.groups * self.per * 3,
    accepts = stats_accepts,
    emits = form.name() == "f32",
    needs = stats_needs(self),
    source = stats_source(self),
    launches = stats_launches,
    load = stats_load,
    load_key = tessera_lower::load_key((
        self.seqs, self.pixels, self.groups, self.per, self.chunks, self.x_form.name(),
    )),
)]
struct GnStats {
    seqs: Extent,
    pixels: usize,
    groups: usize,
    per: usize,
    chunks: usize,
    x_form: &'static dyn Stored,
}

impl GnStats {
    fn wide(&self) -> bool {
        self.per.is_multiple_of(WIDE)
    }

    fn per_s(&self) -> usize {
        if self.wide() {
            self.per / WIDE
        } else {
            self.per
        }
    }

    fn tiling(&self) -> (usize, usize, usize, usize, usize) {
        let per_s = self.per_s();
        let g_per = (STATS_THREADS / per_s).min(self.groups);
        let g_tiles = self.groups.div_ceil(g_per);
        let tile_w = g_per * per_s;
        let row_step = STATS_THREADS / tile_w;
        let active = row_step * tile_w;
        (g_tiles, g_per, tile_w, row_step, active)
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        gn_stats_ir(self.wide(), self.x_form)
    }
}

fn stats_accepts(k: &GnStats, input: usize, form: &dyn Stored) -> bool {
    input == 0 && form.name() == k.x_form.name()
}

fn stats_needs(_: &GnStats) -> Needs {
    Needs {
        group_bytes: 3 * 4 * STATS_THREADS,
        group_threads: STATS_THREADS,
        ..Needs::default()
    }
}

fn stats_source(k: &GnStats) -> Source {
    let stem = if k.wide() {
        "group_norm_stats_x4"
    } else {
        "group_norm_stats"
    };
    Source::named(k.body(), plan_entry(stem, &[k.x_form.name()]))
}

fn make_launch(
    body: &tessera_codegen::ir::Body,
    step: &Step,
    shape: Shape,
    scalars: &[(&str, Arg)],
) -> Vec<Launch> {
    vec![Launch::of(
        body,
        step,
        false,
        &|name| {
            scalars
                .iter()
                .find(|(s, _)| *s == name)
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| panic!("unexpected scalar `{name}`"))
        },
        shape,
    )]
}

fn stats_launches(k: &GnStats, step: &Step) -> Vec<Launch> {
    let (g_tiles, g_per, tile_w, row_step, active) = k.tiling();
    let width = k.groups * k.per;
    let scalars = [
        ("seqs", Arg::size(k.seqs)),
        ("pixels", k.pixels.arg()),
        ("width", width.arg()),
        ("groups", k.groups.arg()),
        ("chunks", k.chunks.arg()),
        ("g_tiles", g_tiles.arg()),
        ("g_per", g_per.arg()),
        ("per_s", k.per_s().arg()),
        ("tile_w", tile_w.arg()),
        ("row_step", row_step.arg()),
        ("active", active.arg()),
    ];
    let shape = Shape::Grid {
        across: k.seqs.most() * k.chunks * g_tiles,
        down: 1,
        threads: STATS_THREADS,
    };
    make_launch(&k.body(), step, shape, &scalars)
}

fn stats_load(k: &GnStats, _: usize) -> Option<Load> {
    let (g_tiles, _, _, row_step, _) = k.tiling();
    let elems = k.seqs.most() * k.pixels * k.groups * k.per;
    let out_elems = k.seqs.most() * k.groups * k.chunks * 3;
    Some(Load {
        threads: k.seqs.most() * k.chunks * g_tiles * STATS_THREADS,
        group: STATS_THREADS,
        group_bytes: (3 * 4 * STATS_THREADS) as f64,
        trips: k.pixels.div_ceil(k.chunks * row_step).max(1) as f64,
        trip: k.body().trip(),
        reads: vec![k.x_form.bytes(elems) as f64],
        written: (4 * out_elems) as f64,
        flight: k.x_form.element_bytes() * if k.wide() { 4.0 } else { 1.0 },
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "group_norm_merge",
    sizes = [self.seqs.most(), self.groups, self.chunks],
    work = self.seqs.most() * self.groups * self.chunks * 8,
    accepts = merge_accepts,
    emits = form.name() == "f32",
    needs = merge_needs(self),
    source = Source::named(self.body(), format!("plan_group_norm_merge_l{}", self.lanes)),
    launches = merge_launches,
    load = merge_load,
    load_key = tessera_lower::load_key((
        self.seqs, self.groups, self.chunks, self.eps.to_bits(), self.lanes,
    )),
)]
struct GnMerge {
    seqs: Extent,
    groups: usize,
    chunks: usize,
    eps: f32,
    lanes: usize,
}

impl GnMerge {
    fn body(&self) -> tessera_codegen::ir::Body {
        gn_merge_ir(self.lanes as u32)
    }
}

fn merge_accepts(_: &GnMerge, input: usize, form: &dyn Stored) -> bool {
    input == 0 && form.name() == "f32"
}

fn merge_needs(k: &GnMerge) -> Needs {
    Needs {
        lanes: k.lanes,
        group_bytes: 3 * 4 * k.lanes,
        group_threads: k.lanes,
        ..Needs::default()
    }
}

fn merge_launches(k: &GnMerge, step: &Step) -> Vec<Launch> {
    let scalars = [
        ("seqs", Arg::size(k.seqs)),
        ("groups", k.groups.arg()),
        ("chunks", k.chunks.arg()),
        ("eps", k.eps.arg()),
    ];
    let shape = Shape::Grid {
        across: k.seqs.most() * k.groups,
        down: 1,
        threads: k.lanes,
    };
    make_launch(&k.body(), step, shape, &scalars)
}

fn merge_load(k: &GnMerge, _: usize) -> Option<Load> {
    let in_elems = k.seqs.most() * k.groups * k.chunks * 3;
    let out_elems = k.seqs.most() * k.groups * 2;
    Some(Load {
        threads: k.seqs.most() * k.groups * k.lanes,
        group: k.lanes,
        group_bytes: (3 * 4 * k.lanes) as f64,
        trips: k.chunks.div_ceil(k.lanes).max(1) as f64,
        trip: k.body().trip(),
        reads: vec![(4 * in_elems) as f64],
        written: (4 * out_elems) as f64,
        flight: 12.0,
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.silu { "group_norm_silu" } else { "group_norm" },
    sizes = [self.seqs.most(), self.pixels, self.groups, self.per],
    work = self.seqs.most() * self.pixels * self.groups * self.per * if self.silu { 5 } else { 3 },
    accepts = apply_accepts,
    emits = apply_emits,
    needs = Needs::default(),
    source = apply_source(self),
    launches = apply_launches,
    load = apply_load,
    load_key = tessera_lower::load_key((
        self.seqs, self.pixels, self.groups, self.per, self.silu,
        self.x_form.name(), self.w_form.name(), self.b_form.name(), self.o_form.name(),
    )),
)]
struct GnApply {
    seqs: Extent,
    pixels: usize,
    groups: usize,
    per: usize,
    silu: bool,
    x_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    b_form: &'static dyn Stored,
    o_form: &'static dyn Stored,
}

impl GnApply {
    fn wide(&self) -> bool {
        self.per.is_multiple_of(WIDE)
    }

    fn per_s(&self) -> usize {
        if self.wide() {
            self.per / WIDE
        } else {
            self.per
        }
    }

    fn w_step(&self) -> usize {
        self.groups * self.per_s()
    }

    fn multi_seq(&self) -> bool {
        self.seqs.most() > 1
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        gn_apply_ir(
            self.wide(),
            self.silu,
            self.multi_seq(),
            self.x_form,
            self.w_form,
            self.b_form,
            self.o_form,
        )
    }
}

fn apply_accepts(k: &GnApply, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 => form.name() == k.w_form.name(),
        2 => form.name() == k.b_form.name(),
        3 => form.name() == "f32",
        _ => false,
    }
}

fn apply_emits(k: &GnApply, form: &dyn Stored) -> bool {
    form.name() == k.o_form.name()
}

fn apply_source(k: &GnApply) -> Source {
    let stem = match (k.silu, k.wide(), k.multi_seq()) {
        (true, true, true) => "group_norm_silu_x4m",
        (true, true, false) => "group_norm_silu_x4",
        (true, false, true) => "group_norm_silu_m",
        (true, false, false) => "group_norm_silu",
        (false, true, true) => "group_norm_x4m",
        (false, true, false) => "group_norm_x4",
        (false, false, true) => "group_norm_m",
        (false, false, false) => "group_norm",
    };
    let entry = plan_entry(
        stem,
        &[
            k.x_form.name(),
            k.w_form.name(),
            k.b_form.name(),
            k.o_form.name(),
        ],
    );
    Source::named(k.body(), entry)
}

fn apply_launches(k: &GnApply, step: &Step) -> Vec<Launch> {
    let w_step = k.w_step();
    let total = k.seqs.times(k.pixels * w_step);
    let scalars = [
        ("total", Arg::size(total)),
        ("pixels", k.pixels.arg()),
        ("groups", k.groups.arg()),
        ("w_step", w_step.arg()),
        ("per_s", k.per_s().arg()),
    ];
    make_launch(&k.body(), step, Shape::line(total), &scalars)
}

fn apply_load(k: &GnApply, _: usize) -> Option<Load> {
    let width = k.groups * k.per;
    let elems = k.seqs.most() * k.pixels * width;
    let p_bytes = (4 * 2 * k.seqs.most() * k.groups) as f64;
    let mult = if k.wide() { 4.0 } else { 1.0 };
    Some(Load {
        threads: k.seqs.most() * k.pixels * k.w_step(),
        trip: k.body().trip(),
        reads: vec![
            k.x_form.bytes(elems) as f64,
            k.w_form.bytes(width) as f64,
            k.b_form.bytes(width) as f64,
            p_bytes,
        ],
        written: k.o_form.bytes(elems) as f64,
        flight: k.x_form.element_bytes() * mult,
        ..Load::default()
    })
}

struct GnSite {
    x: T,
    w: T,
    b: T,
    seqs: Extent,
    pixels: usize,
    groups: usize,
    per: usize,
    eps: f32,
    silu: bool,
    len: usize,
}

fn peel_reshape(tree: &Tree, t: T) -> Option<T> {
    match &tree.node(t).term {
        Term::Op(Op::View(View::Reshape(_))) => {
            let p = tree.node(t).args[0];
            (tree.node(p).form.name() == tree.node(t).form.name()).then_some(p)
        }
        _ => None,
    }
}

fn peel_swap_perm(tree: &Tree, t: T) -> Option<(T, usize)> {
    let Term::Op(Op::View(View::Permute(order))) = &tree.node(t).term else {
        return None;
    };
    let n = order.len();
    if n < 3 {
        return None;
    }
    let lead_ok = order[..n - 3]
        .iter()
        .enumerate()
        .all(|(i, &ax)| ax as usize == i);
    if !lead_ok
        || order[n - 3] as usize != n - 2
        || order[n - 2] as usize != n - 3
        || order[n - 1] as usize != n - 1
    {
        return None;
    }
    Some((tree.node(t).args[0], n))
}

fn match_vec_op(tree: &Tree, t: T, stage: Stage, len: usize, width: usize) -> Option<(T, T)> {
    let n = tree.node(t);
    if n.term != Term::Stage(stage) || n.args.len() != 2 {
        return None;
    }
    let [a, b] = [n.args[0], n.args[1]];
    for (main, vec) in [(a, b), (b, a)] {
        if tree.elements(main) == len
            && tree.elements(vec) == width
            && tree.node(vec).shape.last() == Some(&width)
        {
            return Some((main, vec));
        }
    }
    None
}

fn match_site(tree: &Tree, at: T) -> Option<GnSite> {
    let (add_t, silu) = if tree.node(at).term == Term::Stage(Stage::Act(Act::Silu)) {
        (tree.node(at).args[0], true)
    } else {
        (at, false)
    };
    let len = tree.elements(at);
    let width = *tree.node(at).shape.last()?;
    if len == 0 || width == 0 {
        return None;
    }
    let (mul_t, bias) = match_vec_op(tree, add_t, Stage::Add, len, width)?;
    let (r4, weight) = match_vec_op(tree, mul_t, Stage::Mul, len, width)?;
    let p2 = peel_reshape(tree, r4)?;
    let (r3, rank) = peel_swap_perm(tree, p2)?;
    let p2_node = tree.node(p2);
    let (Extent::Fixed(pixels), Extent::Fixed(groups), Extent::Fixed(per)) = (
        p2_node.extents[rank - 3],
        p2_node.extents[rank - 2],
        p2_node.extents[rank - 1],
    ) else {
        return None;
    };
    if pixels == 0 || groups == 0 || per == 0 || groups * per != width {
        return None;
    }
    let seqs = crate::split_glu::leading_rows(&p2_node.extents[..rank - 3])?;
    if seqs.most().checked_mul(pixels)?.checked_mul(width)? != len {
        return None;
    }
    let rms_t = peel_reshape(tree, r3)?;
    let Term::Stage(Stage::Rms { eps }) = tree.node(rms_t).term else {
        return None;
    };
    if tree.node(rms_t).shape.last() != Some(&(pixels * per)) {
        return None;
    }
    let cen_t = tree.node(rms_t).args[0];
    if tree.node(cen_t).term != Term::Stage(Stage::Center) {
        return None;
    }
    let r2 = tree.node(cen_t).args[0];
    let p1 = peel_reshape(tree, r2)?;
    let (r1, rank1) = peel_swap_perm(tree, p1)?;
    if rank1 != rank || tree.node(r1).shape != p2_node.shape {
        return None;
    }
    let x = peel_reshape(tree, r1)?;
    if tree.elements(x) != len {
        return None;
    }
    let per_s = if per.is_multiple_of(WIDE) {
        per / WIDE
    } else {
        per
    };
    if per_s > STATS_THREADS {
        return None;
    }
    Some(GnSite {
        x,
        w: weight,
        b: bias,
        seqs,
        pixels,
        groups,
        per,
        eps,
        silu,
        len,
    })
}

fn pick_chunks(seqs: usize, pixels: usize, groups: usize, per_s: usize) -> usize {
    let g_per = (STATS_THREADS / per_s).min(groups);
    let g_tiles = groups.div_ceil(g_per);
    let target: usize = if pixels >= 65_536 { 512 } else { 256 };
    target
        .div_ceil((seqs * g_tiles).max(1))
        .min(pixels.div_ceil(32))
        .clamp(1, 512)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let s = match_site(tree, at)?;
    let per_s = if s.per.is_multiple_of(WIDE) {
        s.per / WIDE
    } else {
        s.per
    };
    let chunks = pick_chunks(s.seqs.most(), s.pixels, s.groups, per_s);
    let x_form = plain(tree.node(s.x).form);
    let w_form = plain(tree.node(s.w).form);
    let b_form = plain(tree.node(s.b).form);
    let o_form = writable(tree.node(at).form);
    let stats = GnStats {
        seqs: s.seqs,
        pixels: s.pixels,
        groups: s.groups,
        per: s.per,
        chunks,
        x_form,
    };
    let merge = GnMerge {
        seqs: s.seqs,
        groups: s.groups,
        chunks,
        eps: s.eps,
        lanes: tree.lanes,
    };
    let apply = GnApply {
        seqs: s.seqs,
        pixels: s.pixels,
        groups: s.groups,
        per: s.per,
        silu: s.silu,
        x_form,
        w_form,
        b_form,
        o_form,
    };
    Some(vec![
        Draft::new(
            stats,
            [Read::Node(s.x)],
            s.seqs.most() * s.groups * chunks * 3,
        ),
        Draft::new(merge, [Read::Draft(0)], s.seqs.most() * s.groups * 2),
        Draft::new(
            apply,
            [
                Read::Node(s.x),
                Read::Node(s.w),
                Read::Node(s.b),
                Read::Draft(1),
            ],
            s.len,
        ),
    ])
}

tessera_lower::rule!("group_norm", propose);
