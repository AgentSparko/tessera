//! Portable CPU and GPU rules for `Op::DualAttend`.

use crate::attend::{ATTN_THREADS, AttendSpec, head_group, mqa_attend_kernel};
use crate::kept_source;
use tessera_codegen::kept;
use tessera_codegen::prelude::*;
use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Draft, Extent, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term, Tree, ZoneKind,
};

mqa_attend_kernel! {
    fn ds_dual_attend<const RAGGED: bool, const SWA_MODE: u32>,
    mid_bufs: [#[form(comp_form)] comp: Buf<Dyn>, ids: Buf<U32>],
    mid_u32: [swa_stride],
    extra_build: [id_stride, topk, cd],
    extra_forms: [comp_form],
    vars: (swa, seqs, ctx, ratio, window, dim, row, s, p, d0, d1, idx, valid, kv0, kv1),
    setup: {
        let lo = if p + 1 > window { p + 1 - window } else { 0 };
        let n_swa = p + 1 - lo;
        let klen = (p + 1) / ratio;
        let id_base = row as u64 * id_stride as u64;
    },
    count: { n_swa + topk },
    fetch: {
        if idx < n_swa {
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
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.spec.name(["ds_dual_attn", "ds_dual_attn_rows", "cpu_ds_dual_attn", "cpu_ds_dual_attn_rows"]),
    sizes = [self.spec.seqs, self.spec.total_rows.most(), self.spec.heads, self.spec.dim],
    work = self.spec.total_rows.most() * self.spec.heads * self.spec.dim,
    runs_on = self.spec.zone,
    accepts = da_accepts,
    emits = da_emits,
    source = da_source(self),
    launches = da_launches,
    shape = Shape::grid((self.spec.groups().max(1), 1), ATTN_THREADS as usize),
    load = da_load,
    load_key = tessera_lower::load_key((self.spec.key(), self.swa_stride, self.swa_mode, self.ratio, self.window, self.id_stride, self.topk, self.cd, self.has_dep, self.comp_form.name())),
    unproven,
)]
struct DualAttendStep {
    spec: AttendSpec,
    has_dep: bool,
    swa_mode: u32,
    swa_stride: usize,
    ratio: usize,
    window: usize,
    id_stride: usize,
    topk: usize,
    cd: usize,
    comp_form: &'static dyn Stored,
}

fn da_emits(k: &DualAttendStep, form: &dyn Stored) -> bool {
    k.spec.emits(form)
}

fn da_accepts(k: &DualAttendStep, input: usize, form: &dyn Stored) -> bool {
    k.spec.accepts(
        input,
        form,
        &[k.comp_form.name(), "u32", "f32"],
        true,
        k.has_dep,
    )
}

fn da_source(k: &DualAttendStep) -> Source {
    let s = &k.spec;
    let [r, w, is, tk, d, cd] = [
        k.ratio as u32,
        k.window as u32,
        k.id_stride as u32,
        k.topk as u32,
        s.dim as u32,
        k.cd as u32,
    ];
    let raw = match (s.ragged, k.swa_mode) {
        (false, _) => ds_dual_attend_ir::<false, 0>(
            r,
            w,
            is,
            tk,
            cd,
            d,
            s.hg,
            s.q_form,
            s.swa_form,
            k.comp_form,
            s.out_form,
        ),
        (true, 0) => ds_dual_attend_ir::<true, 0>(
            r,
            w,
            is,
            tk,
            cd,
            d,
            s.hg,
            s.q_form,
            s.swa_form,
            k.comp_form,
            s.out_form,
        ),
        (true, 1) => ds_dual_attend_ir::<true, 1>(
            r,
            w,
            is,
            tk,
            cd,
            d,
            s.hg,
            s.q_form,
            s.swa_form,
            k.comp_form,
            s.out_form,
        ),
        (true, _) => ds_dual_attend_ir::<true, 2>(
            r,
            w,
            is,
            tk,
            cd,
            d,
            s.hg,
            s.q_form,
            s.swa_form,
            k.comp_form,
            s.out_form,
        ),
    };
    kept_source(
        raw,
        s.ragged,
        s.kept,
        format!(
            "plan_ds_da_{}_{}_g{}",
            usize::from(s.ragged),
            k.swa_mode,
            s.hg
        ),
        &[s.q_form, s.swa_form, k.comp_form, s.out_form],
        &[r, w, is, tk, d],
    )
}

fn da_launches(k: &DualAttendStep, step: &Step) -> Vec<Launch> {
    k.spec.launch(step, 5, 3, &[k.swa_stride])
}

fn da_load(k: &DualAttendStep, _: usize) -> Option<Load> {
    let hpg = (k.spec.heads as f64 / k.spec.head_groups().max(1) as f64).max(1.0);
    let trip = Ops {
        float: hpg * 4.0 * (k.spec.dim as f64 / ATTN_THREADS as f64),
        loads: hpg * (k.spec.dim as f64 / ATTN_THREADS as f64),
        width: 4.0,
        ..Ops::default()
    };
    k.spec.load((k.window + k.topk) as f64, trip)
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
        spec: AttendSpec {
            zone,
            ragged: cfg.ragged,
            kept: comp_kept,
            sparse: comp_sparse,
            seqs,
            total_rows,
            live_ctx,
            context,
            heads,
            hg: head_group(heads, total_rows.most()),
            dim,
            scale: cfg.scale,
            q_form: plain(tree.node(q).form),
            swa_form: plain(tree.node(swa).form),
            out_form: writable(node.form),
        },
        has_dep: dep.is_some(),
        swa_mode,
        swa_stride,
        ratio: cfg.ratio as usize,
        window: cfg.window as usize,
        id_stride,
        topk,
        cd,
        comp_form,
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
