//! Portable hierarchical compressed attention (HCA) rules for CPU and GPU.

mod attend;
mod ds_attend;
mod ds_index;
mod ds_pool;
mod pool;

use attend::{ATTN_THREADS, HcaAttendStep, head_group};
use pool::{HcaPoolBlocksStep, HcaPoolStep};
use tessera_codegen::kept::{self, Layout};
use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{Draft, Extent, Keeping, Read, T, Term, Tree, ZoneKind};

#[derive(Clone, Copy, Debug)]
struct HcaSite {
    cfg: tessera_graph::Hca,
    reads: [T; 9],
    state: Option<(u32, [T; 2])>,
    seqs: usize,
    rows: Extent,
    context: usize,
    live_ctx: Extent,
    max_blocks: usize,
    heads: usize,
    dim: usize,
    swa_kept: &'static dyn Layout,
    swa_sparse: bool,
    swa_form: &'static dyn Stored,
    q_form: &'static dyn Stored,
}

impl HcaSite {
    fn find(tree: &Tree, at: T) -> Option<Self> {
        let node = tree.node(at);
        let Term::Op(Op::Hca(cfg)) = &node.term else {
            return None;
        };
        let (
            reads,
            state,
            seqs,
            rows,
            context,
            live_ctx,
            max_blocks,
            heads,
            dim,
            swa_kept,
            swa_sparse,
        ) = if let Some(st_idx) = cfg.state {
            let [
                q_t,
                swa_t,
                c_kv,
                c_sc,
                ape,
                norm,
                cos,
                sin,
                sinks,
                slots,
                positions,
            ] = node.args[..]
            else {
                return None;
            };
            let &[_, heads, dim] = &tree.node(q_t).shape[..] else {
                return None;
            };
            let swa = tree.node(swa_t);
            let &[seqs, _, _, _] = &swa.shape[..] else {
                return None;
            };
            let Term::Op(Op::Append(swa_idx)) = swa.term else {
                return None;
            };
            let (_, swa_kept, context) = tree.kept_layout(swa_idx)?;
            let swa_sparse = tree.is_sparse_kept(swa_idx);
            let max_blocks = tree.fixed_kept(st_idx)?[1].saturating_sub(2 * cfg.ratio as usize);
            (
                [q_t, swa_t, c_kv, c_sc, ape, norm, cos, sin, sinks],
                Some((st_idx, [slots, positions])),
                seqs,
                tree.node(q_t).extents[0],
                context,
                swa.extents[1],
                max_blocks,
                heads,
                dim,
                swa_kept,
                swa_sparse,
            )
        } else {
            let [q_t, swa_t, c_kv, c_sc, ape, norm, cos, sin, sinks] = node.args[..] else {
                return None;
            };
            let q = tree.node(q_t);
            if q.extents[0].runtime() {
                return None;
            }
            let &[seqs, ctx, heads, dim] = &q.shape[..] else {
                return None;
            };
            (
                [q_t, swa_t, c_kv, c_sc, ape, norm, cos, sin, sinks],
                None,
                seqs,
                q.extents[1],
                ctx,
                q.extents[1],
                ctx / cfg.ratio as usize,
                heads,
                dim,
                kept::DENSE,
                false,
            )
        };
        Some(Self {
            cfg: *cfg,
            reads,
            state,
            seqs,
            rows,
            context,
            live_ctx,
            max_blocks,
            heads,
            dim,
            swa_kept,
            swa_sparse,
            swa_form: plain(tree.node(reads[1]).form),
            q_form: plain(tree.node(reads[0]).form),
        })
    }
}

fn propose(zone: ZoneKind, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = HcaSite::find(tree, at)?;
    if site.dim > 2 * ATTN_THREADS as usize {
        return None;
    }
    let ratio = site.cfg.ratio as usize;
    let window = site.cfg.window as usize;
    let rope = site.cfg.rope as usize;
    let [q, swa, c_kv, c_sc, ape, norm, cos, sin, sinks] = site.reads;
    let out_form = writable(tree.node(at).form);
    let (ragged, keeping, total_rows) = match site.state {
        Some(_) => (true, tree.keeping(), site.rows),
        None => (
            false,
            Keeping::Stores,
            Extent::Fixed(site.seqs * site.rows.most()),
        ),
    };
    let direct_state = ragged && keeping != Keeping::Peeks;
    let parallel_blocks = direct_state && site.max_blocks > 0 && site.rows.most() >= ratio;
    let comp_len = if direct_state {
        1
    } else {
        (site.seqs * site.max_blocks * site.dim).max(1)
    };
    let comp_stride = if direct_state {
        site.max_blocks + 2 * ratio
    } else {
        site.max_blocks
    };
    let out_len = total_rows.most() * site.heads * site.dim;
    let hg = head_group(site.heads, total_rows.most());
    let pool = HcaPoolStep {
        zone,
        ragged,
        keeping,
        skip_full: parallel_blocks,
        seqs: site.seqs,
        rows: site.rows,
        live_ctx: site.live_ctx,
        max_blocks: site.max_blocks,
        ratio,
        dim: site.dim,
        rope,
        eps: site.cfg.eps,
    };
    let attend = HcaAttendStep {
        spec: attend::AttendSpec {
            zone,
            ragged,
            kept: site.swa_kept,
            sparse: site.swa_sparse,
            seqs: site.seqs,
            total_rows,
            live_ctx: site.live_ctx,
            context: site.context,
            heads: site.heads,
            hg,
            dim: site.dim,
            scale: site.cfg.scale,
            q_form: site.q_form,
            swa_form: site.swa_form,
            out_form,
        },
        max_blocks: site.max_blocks,
        comp_stride,
        ratio,
        window,
    };
    match site.state {
        Some((st_idx, [slots, positions])) => {
            let mut drafts = Vec::with_capacity(3);
            let mut pool_reads = vec![
                Read::Node(c_kv),
                Read::Node(c_sc),
                Read::Node(ape),
                Read::Node(norm),
                Read::Node(cos),
                Read::Node(sin),
                Read::Node(slots),
                Read::Node(positions),
            ];
            if parallel_blocks {
                let mut blk_reads = pool_reads.clone();
                blk_reads.push(Read::Kept(st_idx));
                let blocks = HcaPoolBlocksStep(pool);
                drafts.push(Draft::new(blocks, blk_reads, 1));
                pool_reads.push(Read::Draft(0));
            }
            pool_reads.push(Read::Kept(st_idx));
            let pool_idx = drafts.len();
            drafts.push(Draft::new(pool, pool_reads, comp_len));
            let attend_reads = if direct_state {
                vec![
                    Read::Node(q),
                    Read::Node(swa),
                    Read::Kept(st_idx),
                    Read::Node(sinks),
                    Read::Node(slots),
                    Read::Node(positions),
                    Read::Draft(pool_idx),
                ]
            } else {
                vec![
                    Read::Node(q),
                    Read::Node(swa),
                    Read::Draft(pool_idx),
                    Read::Node(sinks),
                    Read::Node(slots),
                    Read::Node(positions),
                ]
            };
            drafts.push(Draft::new(attend, attend_reads, out_len));
            Some(drafts)
        }
        None => {
            let d0 = Draft::new(
                pool,
                vec![
                    Read::Node(c_kv),
                    Read::Node(c_sc),
                    Read::Node(ape),
                    Read::Node(norm),
                    Read::Node(cos),
                    Read::Node(sin),
                ],
                comp_len,
            );
            let d1 = Draft::new(
                attend,
                vec![
                    Read::Node(q),
                    Read::Node(swa),
                    Read::Draft(0),
                    Read::Node(sinks),
                ],
                out_len,
            );
            Some(vec![d0, d1])
        }
    }
}

fn on_cpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Cpu, tree, at)
}

fn on_gpu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Gpu, tree, at)
}

pub(crate) fn kept_source(
    raw: tessera_codegen::ir::Body,
    ragged: bool,
    kept_layout: &'static dyn Layout,
    head: String,
    forms: &[&'static dyn Stored],
    nums: &[u32],
) -> tessera_lower::Source {
    use std::fmt::Write;
    let layout = if ragged { kept_layout } else { kept::DENSE };
    let body = kept::attach(raw, layout);
    let mut entry = format!("{head}_{}", layout.name());
    for f in forms {
        entry.push('_');
        entry.push_str(f.name());
    }
    for n in nums {
        let _ = write!(entry, "_{n}");
    }
    tessera_lower::Source::named(body, entry)
}

pub(crate) fn push_kept_vals(
    dst: &mut Vec<tessera_lower::Arg>,
    ragged: bool,
    kept_layout: &'static dyn Layout,
    seqs: usize,
    context: usize,
) {
    let layout = if ragged { kept_layout } else { kept::DENSE };
    dst.extend(
        layout
            .values(seqs, context)
            .into_iter()
            .map(|v| tessera_lower::Arg::count(v as usize)),
    );
}

pub(crate) fn kept_comp(
    tree: &Tree,
    id: T,
) -> Option<(u32, Read, Option<Read>, &'static dyn Stored)> {
    let node = tree.node(id);
    match node.term {
        Term::Op(Op::Append(ki)) => Some((ki, Read::Node(id), None, plain(node.form))),
        Term::Op(Op::CacheComp(c)) => Some((
            c.kept,
            Read::Kept(c.kept),
            Some(Read::Node(id)),
            plain(tree.kept_row_form(c.kept)),
        )),
        _ => None,
    }
}

tessera_lower::rule!("cpu_hca", on_cpu);
tessera_lower::rule!("hca", on_gpu);
