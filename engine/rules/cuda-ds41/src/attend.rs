//! CUDA Blackwell rules for DeepSeek-V4.1 `Op::DualAttend`.

use crate::{fmt_code, resolve_cache};
use tessera_cuda_attention::{io_match, kept_stride, page_shift, plain_io, wave_splits};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{DimExpr, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, kv_read};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Term, Tree, load_key, plan_target,
};

const ATTN_SRC: &str = include_str!("attend.cu");
const ATTN_MX8_CUH: &str = include_str!("attend_mx8.cuh");
const ATTN_MX8_64_CUH: &str = include_str!("attend_mx8_64.cuh");
const ATTN_LOCAL: &[(&str, &str)] = &[
    ("mla_common.cuh", tessera_cuda_attention::MLA_COMMON_CUH),
    ("attend_mx8.cuh", ATTN_MX8_CUH),
    ("attend_mx8_64.cuh", ATTN_MX8_64_CUH),
];
const THREADS: usize = 256;
const MERGE_THREADS: usize = 128;
const THREADS_W16: usize = 512;
const SMEM_MX8_64: usize = 71 * 1024;
const SMEM_MX8_64_W16: usize = 92 * 1024;
const WIDTH: usize = 512;
const STRIDE: usize = WIDTH + 4;

tessera_device::device_module!(ds41_attn_mod = Cuda("ds41_attend.cu", ATTN_SRC, ATTN_LOCAL));

tessera_lower::knob_table! {
    kernel "fast_ds41_dual_attend" as Ds41DaTune;
    splits, knob 1..=64, unset;
    split_cap = 32, knob 1..=64;
    split_cap = 48, chip "sm_121";
    split_wave, knob 1..=512, unset;
    split_wave = 192, chip "sm_121";
    hg64_split_wave, knob 1..=512, unset;
    split_min_keys = 64, knob 16..=256;
    split_min_keys = 40, chip "sm_121";
    tc_min_rows = 4, knob 1..=256;
    mx8 = 1, knob 0..=1;
    hg64 = 0, knob 0..=2;
    fuse_rope = 0, knob 0..=1;
}

fn da_source(entry: &'static str) -> Source {
    let text = ds41_attn_mod();
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

fn da_entry(mode: u8, out_mx8: bool) -> &'static str {
    match (mode, out_mx8) {
        (0, _) => "tessera_ds41_da_dec512",
        (1, _) => "tessera_ds41_da_tc512",
        (3, _) => "tessera_ds41_da_mx8n",
        (4, _) => "tessera_ds41_da_mx8f",
        (5, false) => "tessera_ds41_da_mx8n64",
        (5, true) => "tessera_ds41_da_mx8n64_mx8",
        (6, false) => "tessera_ds41_da_mx8n64_w16",
        (6, true) => "tessera_ds41_da_mx8n64_w16_mx8",
        _ => "tessera_ds41_da_gen",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_dual_attend",
    sizes = [self.seqs, self.total_rows.most(), self.heads, self.dim, self.splits],
    work = self.total_rows.most() * self.heads * (self.window + self.topk) * self.dim,
    accepts = da_accepts,
    emits = da_emits,
    needs = da_needs(self),
    order = Order::PerConfig,
    source = da_source(da_entry(self.mode, self.out_mx8)),
    launches = da_launches,
    load = da_load,
    load_key = load_key(((self.seqs, self.total_rows, self.heads, self.splits, self.mode, self.window, self.ratio, self.id_stride, self.topk, self.dim, self.cd), (self.swa_mode, self.swa_stride, self.comp_ctx, self.ragged, self.packed_ids, self.has_dep, self.swa_sparse, self.comp_sparse), (self.swa_kept.name(), self.comp_kept.name(), self.q_bf16, self.swa_fmt, self.comp_fmt, self.out_bf16, self.out_mx8, self.rope_flags))),
    unproven,
)]
struct Ds41DaStep {
    mode: u8,
    ragged: bool,
    packed_ids: bool,
    has_dep: bool,
    swa_mode: u32,
    seqs: usize,
    total_rows: Extent,
    live_ctx: Extent,
    heads: usize,
    splits: usize,
    window: usize,
    ratio: usize,
    id_stride: usize,
    topk: usize,
    dim: usize,
    cd: usize,
    scale: f32,
    swa_stride: usize,
    swa_kept: &'static dyn Layout,
    swa_sparse: bool,
    comp_ctx: usize,
    comp_kept: &'static dyn Layout,
    comp_sparse: bool,
    q_bf16: bool,
    swa_fmt: u8,
    comp_fmt: u8,
    out_bf16: bool,
    out_mx8: bool,
    rope_flags: u8,
    rope_cos_off: usize,
}

fn da_needs(k: &Ds41DaStep) -> Needs {
    let (smem, dyn_smem, thr) = match k.mode {
        0 => (17 * 1024, 0, THREADS),
        1 => (26 * 1024, 0, THREADS),
        3 => (45 * 1024, 0, THREADS),
        4 => (43 * 1024, 0, THREADS),
        5 => (0, SMEM_MX8_64, THREADS),
        6 => (0, SMEM_MX8_64_W16, THREADS_W16),
        _ => (64, 0, THREADS),
    };
    Needs {
        fp16_tile: k.mode == 1,
        mxfp8_tile: matches!(k.mode, 3..=6),
        dynamic_shared: dyn_smem,
        ..needs(Backend::Cuda, smem, thr)
    }
}

fn da_accepts(k: &Ds41DaStep, input: usize, form: &dyn Stored) -> bool {
    let dep_i = 5 + 2 * usize::from(k.ragged);
    let cos_i = dep_i + usize::from(k.has_dep);
    match input {
        0 => io_match(k.q_bf16, form),
        1 => fmt_code(form.name()) == Some(k.swa_fmt),
        2 => fmt_code(form.name()) == Some(k.comp_fmt),
        3 => form.name() == "u32",
        4 => form.name() == "f32",
        5 | 6 if k.ragged => form.name() == "u32",
        i if k.has_dep && i == dep_i => plain_io(form),
        i if k.rope_flags != 0 && i == cos_i => io_match((k.rope_flags & 4) != 0, form),
        i if k.rope_flags != 0 && i == cos_i + 1 => io_match((k.rope_flags & 8) != 0, form),
        _ => false,
    }
}

fn da_emits(k: &Ds41DaStep, form: &dyn Stored) -> bool {
    if k.out_mx8 || k.splits > 1 {
        form.name() == "f32"
    } else {
        io_match(k.out_bf16, form)
    }
}

fn da_launches(k: &Ds41DaStep, step: &Step) -> Vec<Launch> {
    let swa_pt = if k.ragged && k.swa_mode == 2 {
        step.kept_for(k.swa_kept, !k.swa_sparse)
            .unwrap_or_else(|| step.read(3))
    } else {
        step.read(3)
    };
    let comp_pt = if k.ragged {
        step.kept_for(k.comp_kept, !k.comp_sparse)
            .unwrap_or_else(|| step.read(3))
    } else {
        step.read(3)
    };
    let swa_pshift = if k.ragged && k.swa_mode == 2 {
        page_shift(k.swa_kept)
    } else {
        0
    };
    let swa_param = if k.ragged && k.swa_mode == 2 {
        kept_stride(k.swa_kept, k.swa_stride).map_or(k.swa_stride, |(s, _)| s)
    } else {
        k.swa_stride
    };
    let comp_pshift = if k.ragged { page_shift(k.comp_kept) } else { 0 };
    let comp_param = if k.ragged {
        kept_stride(k.comp_kept, k.comp_ctx).map_or(k.comp_ctx, |(s, _)| s)
    } else {
        k.comp_ctx
    };
    let rows = k.total_rows.most().max(1);
    let blocks = match k.mode {
        0 => rows * k.splits,
        1 | 3 | 4 => rows * (k.heads / 16) * k.splits,
        5 | 6 => rows * (k.heads / 64) * k.splits,
        _ => rows * k.heads,
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        if k.ragged { step.read(5) } else { step.read(3) },
        if k.ragged { step.read(6) } else { step.read(3) },
        step.out(),
        swa_pt,
        comp_pt,
        Arg::value(&k.scale),
        Arg::count(k.seqs),
        Arg::size(k.total_rows),
        Arg::size(k.live_ctx),
        Arg::count(k.heads),
        Arg::count(k.splits),
        Arg::count(k.window),
        Arg::count(k.ratio),
        Arg::count(k.id_stride),
        Arg::count(k.topk),
        Arg::count(k.dim),
        Arg::count(k.cd),
        Arg::count(k.swa_mode as usize),
        Arg::count(swa_param),
        Arg::count(swa_pshift),
        Arg::count(comp_param),
        Arg::count(comp_pshift),
        Arg::count(usize::from(k.ragged)),
        Arg::count(usize::from(k.packed_ids)),
        Arg::count(usize::from(k.q_bf16)),
        Arg::count(k.swa_fmt as usize),
        Arg::count(k.comp_fmt as usize),
        Arg::count(if k.splits > 1 {
            0
        } else {
            usize::from(k.out_bf16)
        }),
    ];
    if matches!(k.mode, 5 | 6) {
        let cos_i = 5 + 2 * usize::from(k.ragged) + usize::from(k.has_dep);
        let (cos_arg, sin_arg) = if k.rope_flags != 0 {
            (step.read(cos_i), step.read(cos_i + 1))
        } else {
            (step.read(0), step.read(0))
        };
        args.extend([
            cos_arg,
            sin_arg,
            Arg::count(k.rope_flags as usize),
            Arg::count(k.rope_cos_off),
        ]);
    }
    let thr = if k.mode == 6 { THREADS_W16 } else { THREADS };
    vec![Launch {
        args,
        shape: Shape::grid((blocks.max(1), 1), thr),
    }]
}

fn fmt_elem_bytes(fmt: u8) -> f64 {
    match fmt {
        4 => 9.0 / 16.0,
        2 => 1.0,
        1 => 2.0,
        _ => 4.0,
    }
}

fn da_load(k: &Ds41DaStep, _: usize) -> Option<Load> {
    let keys = (k.window + k.topk) as f64;
    let rows = k.total_rows.most() as f64;
    let swa_b = k.window as f64 * fmt_elem_bytes(k.swa_fmt);
    let comp_b = k.topk as f64 * fmt_elem_bytes(k.comp_fmt);
    let bytes = rows * (swa_b + comp_b) * k.dim as f64;
    Some(Load {
        threads: k.total_rows.most().max(1) * k.splits * THREADS,
        group: THREADS,
        trips: keys,
        trip: Ops::default(),
        reads: vec![bytes],
        written: rows * k.heads as f64 * if k.out_mx8 { 528.0 } else { k.dim as f64 * 2.0 },
        ..Default::default()
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_dual_merge",
    sizes = [self.lists.most(), self.splits],
    work = self.lists.most() * self.splits * WIDTH,
    accepts = m_accepts,
    emits = m_emits,
    needs = needs(Backend::Cuda, 512, MERGE_THREADS),
    order = Order::PerConfig,
    source = da_source("tessera_ds41_da_merge"),
    launches = m_launches,
    load = m_load,
    load_key = load_key((self.lists, self.heads, self.splits, self.out_bf16)),
    unproven,
)]
struct Ds41DaMerge {
    lists: Extent,
    heads: usize,
    splits: usize,
    out_bf16: bool,
}

fn m_accepts(_: &Ds41DaMerge, input: usize, form: &dyn Stored) -> bool {
    matches!(input, 0 | 1) && form.name() == "f32"
}

fn m_emits(k: &Ds41DaMerge, form: &dyn Stored) -> bool {
    io_match(k.out_bf16, form)
}

fn m_launches(k: &Ds41DaMerge, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::size(k.lists),
        Arg::count(k.heads),
        Arg::count(k.splits),
        Arg::count(usize::from(k.out_bf16)),
    ];
    let grid = Shape::grid((k.lists.most().max(1), 1), MERGE_THREADS);
    vec![Launch { args, shape: grid }]
}

fn m_load(k: &Ds41DaMerge, _: usize) -> Option<Load> {
    let bytes = (k.lists.most() * k.splits * STRIDE * 4) as f64;
    Some(Load {
        threads: k.lists.most().max(1) * MERGE_THREADS,
        group: MERGE_THREADS,
        trips: k.splits as f64,
        trip: Ops::default(),
        reads: vec![bytes],
        written: (k.lists.most() * WIDTH * 2) as f64,
        ..Default::default()
    })
}

struct DaRopePlan {
    q_read: Option<(T, bool)>,
    cos: T,
    sin: T,
    rows: Extent,
    heads: usize,
    flags: u8,
    cos_off: usize,
    out_bf16: bool,
}

fn check_dual_attend(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    build_da(tree, at, None, false)
}

fn match_da_rope(tree: &Tree, at: T) -> Option<(T, DaRopePlan)> {
    let om = crate::rope_tail::match_rope_tail(tree, at)?;
    if !om.inv || om.nope != 448 || om.half != 32 || !om.base_unshared {
        return None;
    }
    let da_node = tree.node(om.x_t);
    if !matches!(da_node.term, Term::Op(Op::DualAttend(_))) {
        return None;
    }
    let tune = Ds41DaTune::at(&tree.knobs, plan_target(tree, om.rows.most().max(1)));
    if tune.fuse_rope() == 0 {
        return None;
    }
    let q_t = da_node.args[0];
    let is_out = |t: T| tree.outputs.iter().any(|&(o, _)| o == t);
    let q_m = (!is_out(q_t) && tree.readers_of(q_t).len() == 1)
        .then(|| crate::rope_tail::match_rope_tail(tree, q_t))
        .flatten()
        .filter(|qm| {
            !qm.inv
                && qm.nope == 448
                && qm.half == 32
                && qm.cos == om.cos
                && qm.sin == om.sin
                && qm.cos_off == om.cos_off
                && qm.c_bf16 == om.c_bf16
                && qm.s_bf16 == om.s_bf16
                && qm.rows == om.rows
                && qm.heads == om.heads
        });
    let flags =
        2u8 | u8::from(q_m.is_some()) | (u8::from(om.c_bf16) << 2) | (u8::from(om.s_bf16) << 3);
    Some((
        om.x_t,
        DaRopePlan {
            q_read: q_m.map(|qm| (qm.x_t, qm.x_bf16)),
            cos: om.cos,
            sin: om.sin,
            rows: om.rows,
            heads: om.heads,
            flags,
            cos_off: om.cos_off,
            out_bf16: om.out_bf16,
        },
    ))
}

fn check_da_rope(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let (da_t, plan) = match_da_rope(tree, at)?;
    build_da(tree, da_t, Some(plan), false)
}

/// Lowers unshared DualAttend directly to planar MXFP8.
pub(crate) fn da_mx8_draft(tree: &Tree, at: T, rows: usize, total_k: usize) -> Option<Draft> {
    if tree.outputs.iter().any(|&(o, _)| o == at) || tree.readers_of(at).len() != 1 {
        return None;
    }
    let (da_t, rope) = match match_da_rope(tree, at) {
        Some((t, p)) => (t, Some(p)),
        None => (at, None),
    };
    let drafts = build_da(tree, da_t, rope, true)?.ok()?;
    let draft = drafts.into_iter().next()?;
    let sz = draft.kernel.sizes();
    if sz[1] != rows || sz[2].checked_mul(sz[3]) != Some(total_k) || sz[3] != WIDTH || sz[4] != 1 {
        return None;
    }
    Some(draft)
}

fn build_da(
    tree: &Tree,
    at: T,
    rope: Option<DaRopePlan>,
    out_mx8: bool,
) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Op(Op::DualAttend(cfg)) = &node.term else {
        return None;
    };
    let [q, swa, comp, ids, sinks] = [
        node.args[0],
        node.args[1],
        node.args[2],
        node.args[3],
        node.args[4],
    ];
    let (q_read_t, q_bf16) = match rope.as_ref().and_then(|r| r.q_read) {
        Some((qt, bf)) => (qt, bf),
        None => {
            if !plain_io(tree.node(q).form) {
                return Some(Err("ds41 dual_attend q form unsupported".into()));
            }
            (q, tree.node(q).form.name() == "bf16")
        }
    };
    let out_bf16 = match &rope {
        Some(r) => r.out_bf16,
        None => {
            if !plain_io(node.form) {
                return Some(Err("ds41 dual_attend out form unsupported".into()));
            }
            node.form.name() == "bf16"
        }
    };
    let id_stride = *tree.node(ids).shape.last()?;
    let topk = if cfg.topk > 0 {
        (cfg.topk as usize).min(id_stride)
    } else {
        id_stride
    };
    let (
        seqs,
        total_rows,
        live_ctx,
        heads,
        dim,
        cd,
        swa_mode,
        swa_stride,
        swa_kept,
        swa_sparse,
        swa_fmt,
        comp_ctx,
        comp_kept,
        comp_sparse,
        comp_read,
        dep,
        comp_fmt,
    ) = if cfg.ragged {
        let &[_, heads, dim] = &tree.node(q).shape[..] else {
            return None;
        };
        let sn = tree.node(swa);
        let &[seqs, _, _, _] = &sn.shape[..] else {
            return None;
        };
        let Term::Op(Op::Append(swa_i)) = sn.term else {
            return None;
        };
        let (_, swa_l, swa_ctx) = tree.kept_layout(swa_i)?;
        let Some(swa_fmt) = fmt_code(kv_read(sn.form).name()) else {
            return Some(Err("ds41 dual_attend swa form unsupported".into()));
        };
        let cn = tree.node(comp);
        let &[_, _, cd] = &cn.shape[..] else {
            return None;
        };
        let cc = resolve_cache(tree, comp)?;
        if !matches!(cc.layout.name(), "dense" | "paged" | "paged16") {
            return Some(Err(format!(
                "ds41 dual_attend comp layout {}",
                cc.layout.name()
            )));
        }
        let Some(comp_fmt) = fmt_code(cc.form.name()) else {
            return Some(Err("ds41 dual_attend comp form unsupported".into()));
        };
        let swa_mode = match swa_l.name() {
            "ring" | "dense" => 0,
            "interleaved" => 1,
            "paged" | "paged16" => 2,
            other => return Some(Err(format!("ds41 dual_attend swa layout {other}"))),
        };
        (
            seqs,
            tree.node(q).extents[0],
            sn.extents[1],
            heads,
            dim,
            cd,
            swa_mode,
            swa_ctx,
            swa_l,
            tree.is_sparse_kept(swa_i),
            swa_fmt,
            cc.context,
            cc.layout,
            cc.sparse,
            cc.read,
            cc.dep,
            comp_fmt,
        )
    } else {
        let qn = tree.node(q);
        if qn.extents[0].runtime() {
            return None;
        }
        let &[seqs, ctx, heads, dim] = &qn.shape[..] else {
            return None;
        };
        let Some(swa_fmt) = fmt_code(tree.node(swa).form.name()) else {
            return Some(Err("ds41 dual_attend swa form unsupported".into()));
        };
        let Some(comp_fmt) = fmt_code(tree.node(comp).form.name()) else {
            return Some(Err("ds41 dual_attend comp form unsupported".into()));
        };
        (
            seqs,
            Extent::Fixed(seqs * qn.extents[1].most()),
            qn.extents[1],
            heads,
            dim,
            dim,
            0,
            ctx,
            kept::DENSE,
            false,
            swa_fmt,
            ctx,
            kept::DENSE,
            false,
            Read::Node(comp),
            None,
            comp_fmt,
        )
    };
    if dim > WIDTH {
        return Some(Err("ds41 dual_attend dim exceeds 512".into()));
    }
    let rows = total_rows.most().max(1);
    let tune = Ds41DaTune::at(&tree.knobs, plan_target(tree, rows));
    let seen = (cfg.window as usize + topk).max(1);
    let sm120 = tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120);
    let mode: u8 = if dim == WIDTH {
        if heads.is_multiple_of(16) && rows >= tune.tc_min_rows() {
            if sm120 && tune.mx8() != 0 && swa_fmt == 4 && comp_fmt == 4 {
                if tune.hg64() >= 2 && heads.is_multiple_of(64) {
                    6
                } else if tune.hg64() != 0 && heads.is_multiple_of(64) {
                    5
                } else {
                    3
                }
            } else if sm120 && tune.mx8() != 0 && swa_fmt == 2 && comp_fmt == 2 {
                4
            } else {
                1
            }
        } else {
            0
        }
    } else {
        2
    };
    let groups = match mode {
        0 => rows,
        1 | 3 | 4 => rows * (heads / 16),
        5 | 6 => rows * (heads / 64),
        _ => rows * heads,
    };
    let wave = if matches!(mode, 5 | 6) {
        tune.hg64_split_wave()
            .or_else(|| tune.split_wave())
            .unwrap_or(192)
    } else {
        tune.split_wave().unwrap_or(192)
    };
    let splits = if mode == 2 {
        1
    } else if let Some(s) = tune.splits() {
        s.max(1)
    } else {
        wave_splits(groups, seen, wave, tune.split_cap(), tune.split_min_keys())
    };
    if let Some(r) = &rope
        && (!matches!(mode, 5 | 6) || splits != 1 || r.rows != total_rows || r.heads != heads)
    {
        return None;
    }
    if out_mx8 && (!matches!(mode, 5 | 6) || splits != 1) {
        return None;
    }
    let mut reads = vec![
        Read::Node(q_read_t),
        Read::Node(swa),
        comp_read,
        Read::Node(ids),
        Read::Node(sinks),
    ];
    if cfg.ragged {
        reads.push(Read::Node(node.args[5]));
        reads.push(Read::Node(node.args[6]));
    }
    if let Some(d) = dep {
        reads.push(d);
    }
    let (rope_flags, rope_cos_off) = match &rope {
        Some(r) => {
            reads.push(Read::Node(r.cos));
            reads.push(Read::Node(r.sin));
            (r.flags, r.cos_off)
        }
        None => (0, 0),
    };
    let packed_ids = is_sparse_index(tree, ids);
    let step = Ds41DaStep {
        mode,
        ragged: cfg.ragged,
        packed_ids,
        has_dep: dep.is_some(),
        swa_mode,
        seqs,
        total_rows,
        live_ctx,
        heads,
        splits,
        window: cfg.window as usize,
        ratio: cfg.ratio as usize,
        id_stride,
        topk,
        dim,
        cd,
        scale: cfg.scale,
        swa_stride,
        swa_kept,
        swa_sparse,
        comp_ctx,
        comp_kept,
        comp_sparse,
        q_bf16,
        swa_fmt,
        comp_fmt,
        out_bf16,
        out_mx8,
        rope_flags,
        rope_cos_off,
    };
    let lists = total_rows.most() * heads;
    if splits == 1 {
        let len = if out_mx8 { lists * 132 } else { lists * dim };
        return Some(Ok(vec![Draft::new(step, reads, len)]));
    }
    let merge = Ds41DaMerge {
        lists: total_rows.times(heads),
        heads,
        splits,
        out_bf16,
    };
    Some(Ok(vec![
        Draft::new(step, reads, lists * splits * STRIDE),
        Draft::new(
            merge,
            vec![Read::Draft(0), Read::Node(sinks)],
            lists * WIDTH,
        ),
    ]))
}

fn is_sparse_index(tree: &Tree, mut t: T) -> bool {
    loop {
        match &tree.node(t).term {
            Term::Op(Op::SparseIndex(_)) => return true,
            Term::Stage(Stage::GatherRows) => t = tree.node(t).args[0],
            Term::Op(Op::View(View::Slice { axis, start, .. }))
                if *axis == 0 || *start == DimExpr::Const(0) =>
            {
                t = tree.node(t).args[0];
            }
            _ => return false,
        }
    }
}

cuda_rule!("fast_ds41_dual_attend", check = check_dual_attend);
cuda_rule!("fast_ds41_dual_attend_rope", check = check_da_rope);
