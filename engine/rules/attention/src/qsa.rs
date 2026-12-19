//! Qwen Sparse Attention block key preparation and selection.

use tessera_codegen::form::U32_FORM;
use tessera_codegen::ir::Param;
use tessera_codegen::kept::{self, Dense, Layout};
use tessera_codegen::prelude::*;
use tessera_graph::{DType, Op, Qsa};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, Extent, Home, Kernel, Launch, Read, Shape, Source, Step, T, Term, Tree,
};

/// Sentinel index skipped by listed attention.
const SKIP: u32 = 0xffff_ffffu32;

/// Pools one dimension across `r` rows via scaled TwoSum.
#[kernel]
fn qsa_pool(
    #[form(kf)] k: Buf<Dyn>,
    s: u32,
    b0: u32,
    dim: u32,
    r: u32,
    d: u32,
    #[build] kf: &'static dyn Stored,
) -> f32 {
    let up = f32::from_bits(0x5f80_0000u32);
    let dn = f32::from_bits(0x1f80_0000u32);
    let mut h0 = 0.0f32;
    let mut h1 = 0.0f32;
    let mut l0 = 0.0f32;
    let mut l1 = 0.0f32;
    for o in 0..r {
        let v = k[kept_row(s, b0 + o) as u64 * dim as u64 + d as u64];
        if v > -1.0f32 && v < 1.0f32 {
            let x = v * up;
            let t = l0 + x;
            let bb = t - l0;
            l1 = l1 + ((l0 - (t - bb)) + (x - bb));
            l0 = t;
        } else {
            let x = v * dn;
            let t = h0 + x;
            let inf = (t.to_bits() & 0x7f80_0000u32) == 0x7f80_0000u32;
            if !inf {
                let bb = t - h0;
                h1 = h1 + ((h0 - (t - bb)) + (x - bb));
            }
            h0 = t;
        }
    }
    let rf = r as f32;
    (h0 / rf + h1 / rf) * up + (l0 / rf + l1 / rf) * dn
}

/// Pools, normalizes and rotates block keys (whole or incremental cache).
#[kernel]
#[allow(clippy::too_many_arguments)]
fn qsa_keys(
    #[form(k_form)] k: Buf<Dyn>,
    #[form(n_form)] kn: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mrope: Buf<U32>,
    #[form(b_form)] mut out: BufMut<Dyn>,
    theta: f32,
    eps: f32,
    jobs: u32,
    max_blocks: u32,
    live_keys: u32,
    dim: u32,
    compress: u32,
    rotary: u32,
    axes: u32,
    s0: u32,
    s1: u32,
    s2: u32,
    mrope_stride: u32,
    #[build] inc: bool,
    #[build] contig: bool,
    #[build] has_mrope: bool,
    #[build] interleaved: bool,
    #[build] k_form: &'static dyn Stored,
    #[build] n_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
) {
    let g = gid();
    if g >= jobs {
        return;
    }
    let mut s = 0u32;
    let mut start = 0u32;
    if inc {
        let pos = positions[g as u64];
        let b = pos / compress;
        if b >= live_keys / compress {
            return;
        }
        s = slots[g as u64];
        for j in (g + 1)..jobs {
            if slots[j as u64] == s && positions[j as u64] / compress == b {
                return;
            }
        }
        start = b * compress;
    } else {
        s = g / max_blocks;
        let b = g % max_blocks;
        if b >= live_keys / compress {
            for d in 0..dim {
                out[g as u64 * dim as u64 + d as u64] = 0.0f32;
            }
            return;
        }
        start = b * compress;
    }
    let row_w = dim / compress;
    let mut max_abs = 0.0f32;
    for d in 0..dim {
        let sum = qsa_pool(k, s, start, dim, compress, d, k_form);
        max_abs = max(max_abs, if sum < 0.0f32 { -sum } else { sum });
    }
    let fin = (max_abs.to_bits() & 0x7f80_0000) != 0x7f80_0000;
    let norm_sc = if fin && (max_abs > 1e10f32 || (max_abs > 0.0f32 && max_abs < 1e-10f32)) {
        max(max_abs, if eps > 0.0f32 { eps * rsqrt(eps) } else { 0.0 })
    } else {
        1.0f32
    };
    let mut sq = 0.0f32;
    for d in 0..dim {
        let u = qsa_pool(k, s, start, dim, compress, d, k_form) / norm_sc;
        sq += u * u;
    }
    let inv = rsqrt(sq / dim as f32 + (eps / norm_sc) / norm_sc);
    let base = if !inc {
        g as u64 * dim as u64
    } else if contig {
        kept_row(s, start) as u64 * row_w as u64
    } else {
        0u64
    };
    let pairs = rotary / 2;
    let mut mr_row = start;
    if has_mrope {
        mr_row = if mrope_stride == 0 {
            kept_row(s, start)
        } else {
            s * mrope_stride + start
        };
    }
    let fpos = start as f32;
    for j in 0..pairs {
        let j2 = j + pairs;
        let a = qsa_pool(k, s, start, dim, compress, j, k_form) / norm_sc * inv;
        let c = qsa_pool(k, s, start, dim, compress, j2, k_form) / norm_sc * inv;
        let a = a * (1.0f32 + kn[j as u64]);
        let c = c * (1.0f32 + kn[j2 as u64]);
        let mut ang = fpos * pow(theta, -((2 * j) as f32) / rotary as f32);
        if has_mrope {
            let mut axis = 0u32;
            let mut local = j;
            let mut denom = rotary;
            if interleaved {
                let rem = j % 3;
                if rem == 1 && j < s1 * 3 {
                    axis = 1;
                } else {
                    if rem == 2 && j < s2 * 3 {
                        axis = 2;
                    }
                }
            } else {
                if j < s0 {
                    denom = 2 * s0;
                } else {
                    if j < s0 + s1 {
                        axis = 1;
                        local = j - s0;
                        denom = 2 * s1;
                    } else {
                        axis = 2;
                        local = j - s0 - s1;
                        denom = 2 * s2;
                    }
                }
            }
            let pos = mrope[mr_row as u64 * axes as u64 + axis as u64] as f32;
            ang = pos * pow(theta, -((2 * local) as f32) / denom as f32);
        }
        let cs = cos(ang);
        let sn = sin(ang);
        let d0 = if inc && !contig {
            kept_row(s, start + j / row_w) as u64 * row_w as u64 + (j % row_w) as u64
        } else {
            base + j as u64
        };
        let d1 = if inc && !contig {
            kept_row(s, start + j2 / row_w) as u64 * row_w as u64 + (j2 % row_w) as u64
        } else {
            base + j2 as u64
        };
        out[d0] = a * cs - c * sn;
        out[d1] = a * sn + c * cs;
    }
    for d in rotary..dim {
        let m = qsa_pool(k, s, start, dim, compress, d, k_form);
        let v = (m / norm_sc) * inv * (1.0f32 + kn[d as u64]);
        let dst = if !inc || contig {
            base + d as u64
        } else {
            kept_row(s, start + d / row_w) as u64 * row_w as u64 + (d % row_w) as u64
        };
        out[dst] = v;
    }
}

/// Scores every visible complete block with ReLU-rectified head dots.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn qsa_score(
    #[form(q_form)] q: Buf<Dyn>,
    #[form(b_form)] bk: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<F32>,
    rows: u32,
    queries: u32,
    max_blocks: u32,
    heads: u32,
    dim: u32,
    compress: u32,
    ragged: u32,
    #[build] cached: bool,
    #[build] contig: bool,
    #[build] q_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
) {
    if gid() >= rows * max_blocks {
        return;
    }
    let row = gid() / max_blocks;
    let b = gid() % max_blocks;
    let mut slot = row / queries;
    let mut pos = row % queries;
    if ragged == 1 {
        slot = slots[row as u64];
        pos = positions[row as u64];
    }
    if b >= (pos + 1) / compress {
        out[gid() as u64] = f32::NEG_INFINITY;
        return;
    }
    let start = b * compress;
    let row_w = dim / compress;
    let kb = if cached && contig {
        kept_row(slot, start) as u64 * row_w as u64
    } else {
        (slot * max_blocks + b) as u64 * dim as u64
    };
    let mut sum = 0.0f32;
    for h in 0..heads {
        let qh = (row * heads + h) as u64 * dim as u64;
        let mut dot = 0.0f32;
        if cached && !contig {
            for d in 0..dim {
                let idx =
                    kept_row(slot, start + d / row_w) as u64 * row_w as u64 + (d % row_w) as u64;
                dot += q[qh + d as u64] * bk[idx];
            }
        } else {
            for d in 0..dim {
                dot += q[qh + d as u64] * bk[kb + d as u64];
            }
        }
        if dot > 0.0f32 {
            sum += dot;
        }
    }
    out[gid() as u64] = sum;
}

/// Selects top `k` blocks per row, lower index wins.
#[kernel]
fn qsa_top(x: Buf<F32>, mut out: BufMut<U32>, rows: u32, width: u32, k: u32) {
    if gid() >= rows * width {
        return;
    }
    let row = gid() / width;
    let t = gid() % width;
    let at = row as u64 * width as u64;
    let v = x[at + t as u64];
    let mut place = 0u32;
    let mut finite = 0u32;
    for i in 0..width {
        let w = x[at + i as u64];
        if w > f32::NEG_INFINITY {
            finite += 1;
        }
        if w > v || (w == v && i < t) {
            place += 1;
        }
    }
    if v > f32::NEG_INFINITY && place < k {
        out[(row * k + place) as u64] = t;
    }
    if t >= finite && t < k {
        out[(row * k + t) as u64] = width;
    }
}

/// Expands selected blocks into token indices plus the incomplete tail.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn qsa_expand(
    top: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<U32>,
    rows: u32,
    queries: u32,
    picks: u32,
    block_topk: u32,
    compress: u32,
    ragged: u32,
    #[build] all: bool,
) {
    if gid() >= rows * picks {
        return;
    }
    let row = gid() / picks;
    let i = gid() % picks;
    let mut pos = row % queries;
    if ragged == 1 {
        pos = positions[row as u64];
    }
    let complete = (pos + 1) / compress;
    if all || complete <= block_topk {
        out[gid() as u64] = if i <= pos { i } else { SKIP };
        return;
    }
    let block_tokens = block_topk * compress;
    let tail_len = (pos + 1) % compress;
    if i < block_tokens {
        out[gid() as u64] = top[(row * block_topk + i / compress) as u64] * compress + i % compress;
    } else if i < block_tokens + tail_len {
        out[gid() as u64] = complete * compress + (i - block_tokens);
    } else {
        out[gid() as u64] = SKIP;
    }
}

/// Sizes and storage forms for one QSA indexer launch.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    op: Qsa,
    rows: usize,
    rows_ext: Extent,
    seqs: usize,
    queries: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    heads: usize,
    dim: usize,
    axes: usize,
    mrope_stride: usize,
    cached: bool,
    /// `[q, k, k_norm, block_cache]` storage forms.
    forms: [&'static dyn Stored; 4],
}

impl Sizes {
    fn r(&self) -> usize {
        self.op.compress as usize
    }
    fn blocks(&self) -> usize {
        self.keys.most() / self.r()
    }
    fn kept_launch(
        &self,
        step: &Step,
        lay: &'static dyn Layout,
        out: Arg,
        mrope_read: Option<usize>,
        extra: &[Arg],
        n: usize,
    ) -> Vec<Launch> {
        let mut args: Vec<_> = (0..4)
            .map(|i| step.read(i))
            .chain(mrope_read.map(|i| step.read(i)))
            .collect();
        args.push(out);
        args.extend(step.kept_for(lay, true));
        args.extend_from_slice(extra);
        args.extend(crate::kept_args(lay, self.seqs, self.context));
        vec![Launch {
            args,
            shape: Shape::Line(n),
        }]
    }
}

/// Pass 1: pool, norm and rotate block keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_keys",
    sizes = [self.0.seqs, self.0.blocks(), self.0.dim],
    work = if self.0.cached { self.0.rows * self.0.dim } else { self.0.seqs * self.0.blocks() * self.0.dim * self.0.r() },
    accepts = keys_accepts,
    source = keys_source,
    launches = keys_launches,
)]
struct QsaKeys(Sizes);

fn keys_accepts(k: &QsaKeys, input: usize, form: &dyn Stored) -> bool {
    let f = k.0.forms;
    match input {
        0 => form.name() == f[1].name(),
        1 => form.name() == f[2].name(),
        2 | 3 if !k.0.cached => true,
        4 if k.0.cached => form.name() == f[3].name(),
        i if i == 4 + usize::from(k.0.cached) && k.0.op.mrope.is_some() => {
            form.dtype() == DType::U32
        }
        _ => !form.narrow(),
    }
}

fn keys_source(k: &QsaKeys) -> Source {
    let (s, [_, kf, nf, bf]) = (&k.0, k.0.forms);
    let contig = s.kept.run(s.context) >= s.r();
    let (has_mr, interl) = s.op.mrope.map_or((false, false), |m| (true, m.interleaved));
    let mut body = qsa_keys_ir(s.cached, contig, has_mr, interl, kf, nf, bf);
    let mtag = match s.op.mrope {
        Some(mr) if mr.interleaved => "_mrope_i",
        Some(_) => "_mrope",
        None => {
            body.params.retain(|p| {
                !matches!(
                    p.name(),
                    "mrope" | "axes" | "s0" | "s1" | "s2" | "mrope_stride"
                )
            });
            ""
        }
    };
    let body = kept::attach(body, s.kept);
    let m = ["_v2", "_inc_s", "_inc_c"][usize::from(s.cached) * (1 + usize::from(contig))];
    let tag = crate::listed::Sizes::form_suffix(&[kf, nf, bf]);
    Source::named(
        body,
        format!("plan_qsa_keys{m}_{}{mtag}{tag}", s.kept.name()),
    )
}

fn keys_launches(k: &QsaKeys, step: &Step) -> Vec<Launch> {
    let n = k.0.seqs * k.0.blocks();
    let s = &k.0;
    let (out, jobs, threads) = if s.cached {
        (step.read(4), Arg::size(s.rows_ext), s.rows)
    } else {
        (step.out(), Arg::count(n), n)
    };
    let mut ex = vec![
        Arg::value(&s.op.theta),
        Arg::value(&s.op.eps),
        jobs,
        Arg::count(s.blocks()),
        Arg::size(s.keys),
        Arg::count(s.dim),
        Arg::count(s.r()),
        Arg::count(s.op.rotary as usize),
    ];
    let mr_idx = s.op.mrope.map(|mr| {
        let [a, b, c] = mr.sections.map(|x| x as usize);
        ex.extend([s.axes, a, b, c, s.mrope_stride].map(Arg::count));
        if s.cached { 5 } else { 4 }
    });
    s.kept_launch(step, s.kept, out, mr_idx, &ex, threads)
}

/// Pass 2: score block keys per query row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_score",
    sizes = [self.0.rows, self.0.blocks(), self.0.heads, self.0.dim],
    work = self.0.rows * self.0.blocks() * self.0.heads * self.0.dim,
    accepts = score_accepts,
    source = score_source,
    launches = score_launches,
)]
struct QsaScore(Sizes);

fn score_accepts(k: &QsaScore, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.0.forms[0].name(),
        1 if k.0.cached => form.name() == k.0.forms[3].name(),
        2 | 3 if !k.0.op.ragged => true,
        4 if k.0.cached => true,
        _ => !form.narrow(),
    }
}

fn score_source(k: &QsaScore) -> Source {
    let (s, [qf, _, _, bf]) = (&k.0, k.0.forms);
    let lay: &dyn Layout = if s.cached { s.kept } else { &Dense };
    let contig = s.kept.run(s.context) >= s.r();
    let body = kept::attach(qsa_score_ir(s.cached, contig, qf, bf), lay);
    let suf = crate::listed::Sizes::form_suffix(&[qf, bf][..1 + usize::from(s.cached)]);
    let m = ["s", "c"][usize::from(contig)];
    let name = if s.cached {
        format!("plan_qsa_score_cached_{}_{m}{suf}", lay.name())
    } else {
        format!("plan_qsa_score_v2{suf}")
    };
    Source::named(body, name)
}

fn score_launches(k: &QsaScore, step: &Step) -> Vec<Launch> {
    let (s, b) = (&k.0, k.0.blocks());
    let lay: &dyn Layout = if s.cached { s.kept } else { &Dense };
    let score_c = [
        s.rows,
        s.queries,
        b,
        s.heads,
        s.dim,
        s.r(),
        s.op.ragged as usize,
    ];
    s.kept_launch(
        step,
        lay,
        step.out(),
        None,
        &score_c.map(Arg::count),
        s.rows * b,
    )
}

/// Pass 3: stable top-k over block scores.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(qsa_top, threads = self.rows * self.width, work = self.rows * self.width * self.width)]
struct QsaTop {
    rows: usize,
    width: usize,
    k: usize,
}

/// Pass 4: expand top blocks and tail, or all tokens.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_expand",
    sizes = [self.0.rows, self.0.op.picks() as usize],
    work = self.0.rows * self.0.op.picks() as usize,
    accepts = expand_accepts,
    source = expand_source,
    launches = expand_launches,
)]
struct QsaExpand(Sizes, bool);

fn expand_accepts(k: &QsaExpand, input: usize, form: &dyn Stored) -> bool {
    match (k.1, input) {
        (true, 0..=2) => form.name() == k.0.forms[input].name(),
        (true, 3 | 4) | (false, 1) if !k.0.op.ragged => true,
        (true, 5) if k.0.op.mrope.is_some() => form.dtype() == DType::U32,
        _ => !form.narrow(),
    }
}

fn expand_source(k: &QsaExpand) -> Source {
    let mut body = qsa_expand_ir(k.1);
    let mtag = if k.1 && k.0.op.mrope.is_some() {
        body.params.insert(
            2,
            Param::Buffer {
                name: "_mrope".into(),
                form: U32_FORM,
                writes: false,
            },
        );
        "_mrope"
    } else {
        ""
    };
    let n = ["plan_qsa_expand", "plan_qsa_all_v2"][usize::from(k.1)];
    Source::named(body, format!("{n}{mtag}"))
}

fn expand_launches(k: &QsaExpand, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let (pk, tk) = (
        s.op.picks() as usize,
        (s.op.budget / s.op.compress) as usize,
    );
    let r = |i| step.read(if k.1 { 4 } else { i });
    let mut args = vec![r(0), r(1)];
    if k.1 && s.op.mrope.is_some() {
        args.push(step.read(5));
    }
    args.push(step.out());
    args.extend([s.rows, s.queries, pk, tk, s.r(), s.op.ragged as usize].map(Arg::count));
    let shape = Shape::Line(s.rows * pk);
    vec![Launch { args, shape }]
}

/// Shared QSA score-site metadata for native backend rules.
#[derive(Clone, Copy, Debug)]
pub struct ScoreSite {
    pub seqs: usize,
    pub rows: usize,
    pub rows_ext: Extent,
    pub queries: usize,
    pub blocks: usize,
    pub heads: usize,
    pub dim: usize,
    pub compress: usize,
    pub block_topk: usize,
    pub picks: usize,
    pub ragged: bool,
    pub q_bf16: bool,
    pub k_bf16: bool,
}

impl ScoreSite {
    /// Whether keys and queries allow four-channel wide loads.
    pub fn quads(&self, cached: bool) -> bool {
        self.dim.is_multiple_of(4) && (!cached || (self.dim / self.compress).is_multiple_of(4))
    }
}

/// Validates and extracts common QSA score-site geometry and dtypes.
pub fn score_site(tree: &Tree, at: T, max_topk: usize, threads: usize) -> Option<ScoreSite> {
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    let (q, k) = (node.args[0], node.args[1]);
    let &[seqs, most, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let (rows, rows_ext, queries, heads, keys) = if op.ragged {
        let &[rows, heads, _] = &tree.node(q).shape[..] else {
            return None;
        };
        (
            rows,
            tree.node(q).extents[0],
            1,
            heads,
            tree.node(k).extents[1],
        )
    } else {
        let &[_, queries, heads, _] = &tree.node(q).shape[..] else {
            return None;
        };
        let rows = seqs * queries;
        (
            rows,
            Extent::Fixed(rows),
            queries,
            heads,
            Extent::Fixed(most),
        )
    };
    let compress = op.compress as usize;
    let block_topk = (op.budget / op.compress) as usize;
    let picks = op.picks() as usize;
    if compress == 0 || block_topk > max_topk || heads == 0 || dim == 0 {
        return None;
    }
    // 32-bit loop counters step by up to one group.
    if heads.max(dim).max(picks) > u32::MAX as usize - threads {
        return None;
    }
    let q_form = plain(tree.node(q).form).name();
    if !matches!(q_form, "f32" | "bf16") {
        return None;
    }
    Some(ScoreSite {
        seqs,
        rows,
        rows_ext,
        queries,
        blocks: keys.most() / compress,
        heads,
        dim,
        compress,
        block_topk,
        picks,
        ragged: op.ragged,
        q_bf16: q_form == "bf16",
        k_bf16: plain(tree.node(k).form).name() != "f32",
    })
}

/// QSA drafts: block keys, scores, top-k, expansion.
pub fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    use Read::{Draft as Rd, Kept as Rk, Node as Rn};
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    let [q, k, kn] = [node.args[0], node.args[1], node.args[2]];
    let &[seqs, most, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let [qf, kf, nf] = [q, k, kn].map(|n| plain(tree.node(n).form));
    let mut s = Sizes {
        op,
        rows: 0,
        rows_ext: Extent::Fixed(0),
        seqs,
        queries: 1,
        keys: Extent::Fixed(most),
        context: most,
        kept: &Dense,
        heads: 0,
        dim,
        axes: 0,
        mrope_stride: 0,
        cached: false,
        forms: [qf, kf, nf, F32_FORM],
    };
    let (sl, pos) = if op.ragged {
        let &[rows, heads, _] = &tree.node(q).shape[..] else {
            return None;
        };
        if let Term::Op(Op::Append(ki)) = &tree.node(k).term {
            let (_, l, c) = tree.kept_layout(*ki)?;
            (s.kept, s.context) = (l, c);
        }
        (s.rows, s.rows_ext) = (rows, tree.node(q).extents[0]);
        (s.heads, s.keys) = (heads, tree.node(k).extents[1]);
        (node.args[3], node.args[4])
    } else {
        let &[_, queries, heads, _] = &tree.node(q).shape[..] else {
            return None;
        };
        let ke = tree.node(k).extents[1];
        if ke.runtime() || tree.kept.run(ke.most()) < ke.most() {
            return None;
        }
        let rows = seqs * queries;
        (s.rows, s.rows_ext, s.queries, s.heads) = (rows, Extent::Fixed(rows), queries, heads);
        (q, q)
    };
    let mrope_node = if let Some(idx) = op.mrope_arg() {
        let mr = node.args[idx];
        let &[m_seqs, m_most, axes] = &tree.node(mr).shape[..] else {
            return None;
        };
        if tree.node(mr).form.dtype() != DType::U32 || m_seqs != seqs {
            return None;
        }
        let stride = if let Term::Op(Op::Append(mi)) = &tree.node(mr).term {
            let (_, ml, mc) = tree.kept_layout(*mi)?;
            if ml.name() != s.kept.name() || mc != s.context || tree.is_sparse_kept(*mi) {
                return None;
            }
            0
        } else {
            m_most
        };
        (s.axes, s.mrope_stride) = (axes, stride);
        Some(mr)
    } else {
        None
    };
    let direct_k = matches!(&tree.node(k).term, Term::Op(Op::Append(_)))
        && tree.node(k).args[1..3] == [sl, pos]
        && matches!(&tree.node(kn).term, Term::Leaf(Home::Weight(_)));
    let r = op.compress as usize;
    let cached_bk = op.block_cache.filter(|&bk| {
        direct_k
            && dim.is_multiple_of(r)
            && tree
                .kept_layout(bk)
                .is_some_and(|(_, l, c)| (l, c) == (s.kept, s.context))
            && s.kept.page().is_none_or(|p| p >= r && p.is_multiple_of(r))
    });
    if cached_bk.is_some() {
        (s.cached, s.forms[3]) = (true, [F32_FORM, BF16_FORM][usize::from(kf.name() != "f32")]);
    }
    let inc = |bk| {
        let rd: Vec<_> = [Rn(k), Rn(kn), Rn(sl), Rn(pos), Rk(bk)]
            .into_iter()
            .chain(mrope_node.map(Rn))
            .collect();
        Draft::new(QsaKeys(s), rd, 1)
    };
    let (b, tk) = (s.blocks(), (s.op.budget / s.op.compress) as usize);
    if cached_bk.is_some() && tree.qsa_cert_active(at) {
        return None;
    }
    let out = s.rows * s.op.picks() as usize;
    if b <= tk {
        let mut d: Vec<_> = cached_bk.into_iter().map(inc).collect();
        let er: Vec<_> = [q, k, kn, sl, pos]
            .into_iter()
            .chain(mrope_node)
            .map(Rn)
            .collect();
        d.push(Draft::new(QsaExpand(s, true), er, out));
        return Some(d);
    }
    let (prep, sr) = match cached_bk {
        Some(bk) => (inc(bk), vec![Rn(q), Rk(bk), Rn(sl), Rn(pos), Rd(0)]),
        None => {
            let kr: Vec<_> = [k, kn, k, k]
                .into_iter()
                .chain(mrope_node)
                .map(Rn)
                .collect();
            (
                Draft::new(QsaKeys(s), kr, seqs * b * dim),
                vec![Rn(q), Rd(0), Rn(sl), Rn(pos)],
            )
        }
    };
    let top = QsaTop {
        rows: s.rows,
        width: b,
        k: tk,
    };
    Some(vec![
        prep,
        Draft::new(QsaScore(s), sr, s.rows * b),
        Draft::new(top, [Rd(1)], s.rows * tk),
        Draft::new(QsaExpand(s, false), [Rd(2), Rn(pos)], out),
    ])
}

tessera_lower::rule!("qsa", propose);
