//! Portable CPU and GPU rules for `Op::DualAttend`.

use crate::attend::{ATTN_THREADS, head_group};
use crate::pool::step_name;
use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;
use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term, Tree,
    ZoneKind,
};

const ATTN_STEPS: u32 = 8;
const ATTN_HALF: u32 = 128;

/// Shared-softmax MQA over SWA keys, picked compressed keys, sinks.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn ds_dual_attend<const RAGGED: bool, const SWA_MODE: u32>(
    #[form(q_form)] q: Buf<Dyn>,
    #[form(swa_form)] swa: Buf<Dyn>,
    #[form(comp_form)] comp: Buf<Dyn>,
    ids: Buf<U32>,
    sinks: Buf<F32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    seqs: u32,
    total_rows: u32,
    ctx: u32,
    swa_stride: u32,
    heads: u32,
    head_groups: u32,
    #[build] ratio: u32,
    #[build] window: u32,
    #[build] id_stride: u32,
    #[build] topk: u32,
    #[build] dim: u32,
    #[build] cd: u32,
    #[build] hg: usize,
    scale: f32,
    #[build] q_form: &'static dyn Stored,
    #[build] swa_form: &'static dyn Stored,
    #[build] comp_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let group = gid() / ATTN_THREADS;
    let limit = if RAGGED { total_rows } else { seqs * ctx };
    let row = group / head_groups;
    if row >= limit {
        return;
    }
    let h0 = (group % head_groups) * hg as u32;
    let d0 = lid();
    let d1 = d0 + ATTN_THREADS;
    let s = if RAGGED { slots[row as u64] } else { row / ctx };
    let p = if RAGGED {
        positions[row as u64]
    } else {
        row % ctx
    };
    let in_bounds = !RAGGED || (s < seqs && p < ctx);
    let mut q_lo = local::<f32>(hg);
    let mut q_hi = local::<f32>(hg);
    let mut o_lo = local::<f32>(hg);
    let mut o_hi = local::<f32>(hg);
    let mut best = local::<f32>(hg);
    let mut denom = local::<f32>(hg);
    for h in (0..hg as u32).unroll(hg as u32) {
        let qh = h0 + h;
        let hi = h as usize;
        o_lo[hi] = 0.0f32;
        o_hi[hi] = 0.0f32;
        denom[hi] = 1.0f32;
        if in_bounds && qh < heads {
            let base = (row as u64 * heads as u64 + qh as u64) * dim as u64;
            q_lo[hi] = if d0 < dim {
                q[base + d0 as u64]
            } else {
                0.0f32
            };
            q_hi[hi] = if d1 < dim {
                q[base + d1 as u64]
            } else {
                0.0f32
            };
            best[hi] = sinks[qh as u64];
        } else {
            q_lo[hi] = 0.0f32;
            q_hi[hi] = 0.0f32;
            best[hi] = 0.0f32;
        }
    }

    let mut red = shared::<f32>(hg as u32 * ATTN_THREADS);
    if in_bounds {
        let lo = if p + 1 > window { p + 1 - window } else { 0 };
        let n_swa = p + 1 - lo;
        let klen = (p + 1) / ratio;
        let id_base = row as u64 * id_stride as u64;
        for idx in 0..(n_swa + topk) {
            let is_swa = idx < n_swa;
            let mut valid = true;
            let mut kv0 = 0.0f32;
            let mut kv1 = 0.0f32;
            if is_swa {
                let t = lo + idx;
                let sr = if !RAGGED {
                    s as u64 * ctx as u64 + t as u64
                } else if SWA_MODE == 0 {
                    s as u64 * swa_stride as u64 + (t % swa_stride) as u64
                } else if SWA_MODE == 1 {
                    t as u64 * seqs as u64 + s as u64
                } else {
                    kept_row(s, t) as u64
                };
                let off = sr * dim as u64;
                if d0 < dim {
                    kv0 = swa[off + d0 as u64];
                }
                if d1 < dim {
                    kv1 = swa[off + d1 as u64];
                }
            } else {
                let j = ids[id_base + (idx - n_swa) as u64];
                if j >= klen {
                    valid = false;
                } else {
                    let off = if RAGGED {
                        kept_row(s, j * ratio) as u64 * cd as u64
                    } else {
                        (s as u64 * ctx as u64 + (j * ratio + ratio - 1) as u64) * dim as u64
                    };
                    if d0 < dim {
                        kv0 = comp[off + d0 as u64];
                    }
                    if d1 < dim {
                        kv1 = comp[off + d1 as u64];
                    }
                }
            }
            if valid {
                for h in (0..hg as u32).unroll(hg as u32) {
                    let hi = h as usize;
                    red[h * ATTN_THREADS + d0] = q_lo[hi] * kv0 + q_hi[hi] * kv1;
                }
                barrier();
                let mut span = ATTN_HALF;
                for step in 0..ATTN_STEPS {
                    if d0 < span {
                        for h in (0..hg as u32).unroll(hg as u32) {
                            let b = h * ATTN_THREADS + d0;
                            red[b] += red[b + span];
                        }
                    }
                    span = span >> 1;
                    barrier();
                }
                for h in (0..hg as u32).unroll(hg as u32) {
                    let hi = h as usize;
                    let logit = red[h * ATTN_THREADS] * scale;
                    let next_m = max(best[hi], logit);
                    let w_old = exp(best[hi] - next_m);
                    let w_new = exp(logit - next_m);
                    best[hi] = next_m;
                    denom[hi] = denom[hi] * w_old + w_new;
                    o_lo[hi] = o_lo[hi] * w_old + w_new * kv0;
                    o_hi[hi] = o_hi[hi] * w_old + w_new * kv1;
                }
                barrier();
            }
        }
    }

    for h in (0..hg as u32).unroll(hg as u32) {
        let qh = h0 + h;
        if qh < heads {
            let hi = h as usize;
            let inv = if in_bounds && denom[hi] > 0.0 {
                1.0 / denom[hi]
            } else {
                0.0
            };
            let base = (row as u64 * heads as u64 + qh as u64) * dim as u64;
            if d0 < dim {
                out[base + d0 as u64] = o_lo[hi] * inv;
            }
            if d1 < dim {
                out[base + d1 as u64] = o_hi[hi] * inv;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = [self.seqs, self.total_rows.most(), self.heads, self.dim],
    work = self.total_rows.most() * self.heads * self.dim,
    runs_on = self.zone,
    accepts = da_accepts,
    emits = da_emits,
    source = da_source(self),
    launches = da_launches,
    shape = Shape::grid((self.groups().max(1), 1), ATTN_THREADS as usize),
    load = da_load,
    load_key = tessera_lower::load_key(((self.seqs, self.total_rows, self.context, self.swa_stride, self.swa_mode, self.heads, self.hg), (self.ratio, self.window, self.id_stride, self.topk, self.dim, self.cd, self.ragged, self.comp_sparse, self.has_dep), (self.comp_kept.name(), self.q_form.name(), self.swa_form.name(), self.comp_form.name(), self.out_form.name()))),
    unproven,
)]
struct DualAttendStep {
    zone: ZoneKind,
    ragged: bool,
    has_dep: bool,
    swa_mode: u32,
    seqs: usize,
    total_rows: Extent,
    live_ctx: Extent,
    context: usize,
    swa_stride: usize,
    heads: usize,
    hg: usize,
    ratio: usize,
    window: usize,
    id_stride: usize,
    topk: usize,
    dim: usize,
    cd: usize,
    scale: f32,
    comp_kept: &'static dyn Layout,
    comp_sparse: bool,
    q_form: &'static dyn Stored,
    swa_form: &'static dyn Stored,
    comp_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

impl DualAttendStep {
    fn name(&self) -> &'static str {
        step_name(
            self.zone,
            self.ragged,
            [
                "ds_dual_attn",
                "ds_dual_attn_rows",
                "cpu_ds_dual_attn",
                "cpu_ds_dual_attn_rows",
            ],
        )
    }

    fn head_groups(&self) -> usize {
        self.heads.div_ceil(self.hg)
    }

    fn groups(&self) -> usize {
        self.total_rows.most() * self.head_groups()
    }
}

fn da_emits(k: &DualAttendStep, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn da_accepts(k: &DualAttendStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.q_form.name(),
        1 => form.name() == k.swa_form.name(),
        2 => form.name() == k.comp_form.name(),
        3 => form.name() == "u32",
        4 => form.name() == "f32",
        5 | 6 => k.ragged && form.name() == "u32",
        7 => k.has_dep && form.name() == "f32",
        _ => false,
    }
}

fn da_source(k: &DualAttendStep) -> Source {
    let [r, w, is, tk, d, cd] = [
        k.ratio as u32,
        k.window as u32,
        k.id_stride as u32,
        k.topk as u32,
        k.dim as u32,
        k.cd as u32,
    ];
    let raw = match (k.ragged, k.swa_mode) {
        (false, _) => ds_dual_attend_ir::<false, 0>(
            r,
            w,
            is,
            tk,
            d,
            cd,
            k.hg,
            k.q_form,
            k.swa_form,
            k.comp_form,
            k.out_form,
        ),
        (true, 0) => ds_dual_attend_ir::<true, 0>(
            r,
            w,
            is,
            tk,
            d,
            cd,
            k.hg,
            k.q_form,
            k.swa_form,
            k.comp_form,
            k.out_form,
        ),
        (true, 1) => ds_dual_attend_ir::<true, 1>(
            r,
            w,
            is,
            tk,
            d,
            cd,
            k.hg,
            k.q_form,
            k.swa_form,
            k.comp_form,
            k.out_form,
        ),
        (true, _) => ds_dual_attend_ir::<true, 2>(
            r,
            w,
            is,
            tk,
            d,
            cd,
            k.hg,
            k.q_form,
            k.swa_form,
            k.comp_form,
            k.out_form,
        ),
    };
    let layout = if k.ragged { k.comp_kept } else { kept::DENSE };
    let body = kept::attach(raw, layout);
    let entry = format!(
        "plan_ds_da_{}_{}_g{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}",
        usize::from(k.ragged),
        k.swa_mode,
        k.hg,
        layout.name(),
        k.q_form.name(),
        k.swa_form.name(),
        k.comp_form.name(),
        k.out_form.name(),
        r,
        w,
        is,
        tk,
        d
    );
    Source::named(body, entry)
}

fn da_launches(k: &DualAttendStep, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        if k.ragged { step.read(5) } else { step.read(3) },
        if k.ragged { step.read(6) } else { step.read(3) },
        step.out(),
    ];
    if k.ragged {
        args.extend(step.kept_for(k.comp_kept, !k.comp_sparse));
    }
    args.extend([
        Arg::count(k.seqs),
        Arg::size(k.total_rows),
        Arg::size(k.live_ctx),
        Arg::count(k.swa_stride),
        Arg::count(k.heads),
        Arg::count(k.head_groups()),
        Arg::value(&k.scale),
    ]);
    let layout = if k.ragged { k.comp_kept } else { kept::DENSE };
    args.extend(
        layout
            .values(k.seqs, k.context)
            .into_iter()
            .map(|v| Arg::count(v as usize)),
    );
    vec![Launch {
        args,
        shape: Shape::grid((k.groups().max(1), 1), ATTN_THREADS as usize),
    }]
}

fn da_load(k: &DualAttendStep, _: usize) -> Option<Load> {
    let keys = (k.window + k.topk) as f64;
    let rows = k.total_rows.most() as f64;
    let hpg = (k.heads as f64 / k.head_groups().max(1) as f64).max(1.0);
    let bytes = rows * k.head_groups() as f64 * keys * k.dim as f64 * 4.0;
    Some(Load {
        threads: k.groups().max(1) * ATTN_THREADS as usize,
        group: ATTN_THREADS as usize,
        trips: keys,
        trip: Ops {
            float: hpg * 4.0 * (k.dim as f64 / ATTN_THREADS as f64),
            loads: hpg * (k.dim as f64 / ATTN_THREADS as f64),
            width: 4.0,
            ..Ops::default()
        },
        reads: vec![bytes],
        written: rows * k.heads as f64 * k.dim as f64 * 4.0,
        ..Default::default()
    })
}

fn propose(zone: ZoneKind, tree: &Tree, at: T) -> Option<Vec<Draft>> {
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
    let id_stride = *tree.node(ids).shape.last()?;
    let topk = if cfg.topk > 0 {
        (cfg.topk as usize).min(id_stride)
    } else {
        id_stride
    };
    let (
        seqs,
        total_rows,
        context,
        live_ctx,
        heads,
        dim,
        cd,
        swa_mode,
        swa_stride,
        comp_kept,
        comp_sparse,
        comp_read,
        dep,
        comp_form,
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
        let cn = tree.node(comp);
        let &[_, _, cd] = &cn.shape[..] else {
            return None;
        };
        let (ci, comp_read, dep, cf) = crate::kept_comp(tree, comp)?;
        let (_, comp_l, ctx) = tree.kept_layout(ci)?;
        let swa_mode = match swa_l.name() {
            "ring" | "dense" => 0,
            "interleaved" => 1,
            _ if swa_l.name() == comp_l.name()
                && tree.is_sparse_kept(swa_i) == tree.is_sparse_kept(ci) =>
            {
                2
            }
            _ => return None,
        };
        (
            seqs,
            tree.node(q).extents[0],
            ctx,
            sn.extents[1],
            heads,
            dim,
            cd,
            swa_mode,
            swa_ctx,
            comp_l,
            tree.is_sparse_kept(ci),
            comp_read,
            dep,
            cf,
        )
    } else {
        let qn = tree.node(q);
        if qn.extents[0].runtime() {
            return None;
        }
        let &[seqs, ctx, heads, dim] = &qn.shape[..] else {
            return None;
        };
        (
            seqs,
            Extent::Fixed(seqs * qn.extents[1].most()),
            ctx,
            qn.extents[1],
            heads,
            dim,
            dim,
            0,
            ctx,
            kept::DENSE,
            false,
            Read::Node(comp),
            None,
            plain(tree.node(comp).form),
        )
    };
    if dim > 2 * ATTN_THREADS as usize {
        return None;
    }
    let mut reads = vec![
        Read::Node(q),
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
    let step = DualAttendStep {
        zone,
        ragged: cfg.ragged,
        has_dep: dep.is_some(),
        swa_mode,
        seqs,
        total_rows,
        live_ctx,
        context,
        swa_stride,
        heads,
        hg: head_group(heads, total_rows.most()),
        ratio: cfg.ratio as usize,
        window: cfg.window as usize,
        id_stride,
        topk,
        dim,
        cd,
        scale: cfg.scale,
        comp_kept,
        comp_sparse,
        q_form: plain(tree.node(q).form),
        swa_form: plain(tree.node(swa).form),
        comp_form,
        out_form: writable(node.form),
    };
    let out_len = total_rows.most() * heads * dim;
    Some(vec![Draft::new(step, reads, out_len)])
}

fn on_cpu(t: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Cpu, t, at)
}
fn on_gpu(t: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Gpu, t, at)
}

tessera_lower::rule!("cpu_dual_attend", on_cpu);
tessera_lower::rule!("dual_attend", on_gpu);
