//! Portable CPU and GPU rules for `Op::PoolKv` and `Op::CacheComp`.

use crate::pool::step_name;
use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;
use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Extent, Keeping, Kernel, KernelRef, Launch, Load, Ops, Read, Shape, Source, Step,
    T, Term, Tree, ZoneKind,
};

const THREADS: u32 = 128;

/// Softmax-gated pooling of `ratio` rows followed by RMSNorm.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn ds_pool_kv<const RAGGED: bool>(
    #[form(val_form)] kv: Buf<Dyn>,
    #[form(val_form)] gate: Buf<Dyn>,
    #[form(norm_form)] norm: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    state_in: Buf<F32>,
    mut state_out: BufMut<F32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    seqs: u32,
    rows: u32,
    copy_state: u32,
    #[build] ratio: u32,
    #[build] dim: u32,
    eps: f32,
    #[build] val_form: &'static dyn Stored,
    #[build] norm_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let group = gid() / THREADS;
    let total = if RAGGED { seqs } else { seqs * rows };
    if group >= total {
        return;
    }
    let mut red = shared::<f32>(THREADS);
    let mut buf = shared::<f32>(dim);
    let st_rows = 2 * ratio;
    let st_base = group as u64 * st_rows as u64 * dim as u64;
    if RAGGED && copy_state != 0 {
        for sr in 0..st_rows {
            for d in (lid()..dim).by(THREADS) {
                let i = st_base + sr as u64 * dim as u64 + d as u64;
                state_out[i] = state_in[i];
            }
        }
    }
    let iters = if RAGGED { rows } else { 1u32 };
    for r in 0..iters {
        let mut fire = false;
        let mut out_row = group as u64;
        let mut zero_row = false;
        let mut seq_p0 = 0u64;
        if RAGGED {
            let slot = slots[r as u64];
            if slot >= seqs {
                if group == 0 {
                    out_row = r as u64;
                    zero_row = true;
                }
            } else if slot == group {
                let p = positions[r as u64];
                let sub = p % ratio;
                let k_dst = st_base + sub as u64 * dim as u64;
                let g_dst = st_base + (ratio + sub) as u64 * dim as u64;
                let src = r as u64 * dim as u64;
                for d in (lid()..dim).by(THREADS) {
                    state_out[k_dst + d as u64] = kv[src + d as u64];
                    state_out[g_dst + d as u64] = gate[src + d as u64];
                }
                barrier();
                out_row = r as u64;
                if (p + 1) % ratio == 0 {
                    fire = true;
                } else {
                    zero_row = true;
                }
            }
        } else {
            let s = group / rows;
            let p = group % rows;
            if (p + 1) % ratio == 0 {
                seq_p0 = (s as u64 * rows as u64 + (p + 1 - ratio) as u64) * dim as u64;
                fire = true;
            } else {
                zero_row = true;
            }
        }
        if zero_row {
            for d in (lid()..dim).by(THREADS) {
                out[out_row * dim as u64 + d as u64] = 0.0f32;
            }
        }
        if fire {
            let mut sum_sq = 0.0f32;
            for d in (lid()..dim).by(THREADS) {
                let mut mg = f32::NEG_INFINITY;
                let mut sw = 0.0f32;
                let mut acc = 0.0f32;
                for k in 0..ratio {
                    let g_v = if RAGGED {
                        state_out[st_base + (ratio + k) as u64 * dim as u64 + d as u64]
                    } else {
                        gate[seq_p0 + k as u64 * dim as u64 + d as u64]
                    };
                    let k_v = if RAGGED {
                        state_out[st_base + k as u64 * dim as u64 + d as u64]
                    } else {
                        kv[seq_p0 + k as u64 * dim as u64 + d as u64]
                    };
                    let m_new = max(mg, g_v);
                    let corr = exp(mg - m_new);
                    let e = exp(g_v - m_new);
                    sw = sw * corr + e;
                    acc = acc * corr + e * k_v;
                    mg = m_new;
                }
                let pooled = acc / sw;
                buf[d] = pooled;
                sum_sq += pooled * pooled;
            }
            red[lid()] = sum_sq;
            barrier();
            if lid() == 0 {
                let mut tot = 0.0f32;
                for t in 0..THREADS {
                    tot += red[t];
                }
                red[0] = tot;
            }
            barrier();
            let inv = rsqrt(red[0] / dim as f32 + eps);
            for d in (lid()..dim).by(THREADS) {
                out[out_row * dim as u64 + d as u64] = buf[d] * inv * norm[d as u64];
            }
            barrier();
        }
    }
}

/// Conditional scatter of completed compressed rows into paged kept cache.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn ds_cache_comp(
    #[form(src_form)] src: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    #[form(kept_form)] mut cache: BufMut<Dyn>,
    mut token: BufMut<F32>,
    seqs: u32,
    rows: u32,
    logical_ctx: u32,
    #[build] ratio: u32,
    #[build] dim: u32,
    #[build] d_sub: u32,
    #[build] src_form: &'static dyn Stored,
    #[build] kept_form: &'static dyn Stored,
) {
    let row = gid() / THREADS;
    if row >= rows {
        return;
    }
    if row == 0 && lid() == 0 {
        token[0u64] = 0.0f32;
    }
    let s = slots[row as u64];
    let p = positions[row as u64];
    if s >= seqs || p >= logical_ctx || (p + 1) % ratio != 0 {
        return;
    }
    let base_p = p + 1 - ratio;
    let dst = kept_row(s, base_p) as u64 * d_sub as u64;
    let src_off = row as u64 * dim as u64;
    for d in (lid()..dim).by(THREADS) {
        cache[dst + d as u64] = src[src_off + d as u64];
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = [self.seqs, self.rows.most(), self.dim],
    work = self.rows.most() * self.dim,
    runs_on = self.zone,
    accepts = pool_accepts,
    emits = pool_emits,
    source = pool_source(self),
    launches = pool_launches,
    commit = pool_commit,
    shape = Shape::grid((self.groups().max(1), 1), THREADS as usize),
    load = pool_load,
    load_key = tessera_lower::load_key(((self.seqs, self.rows, self.ratio, self.dim, self.ragged, self.keeping as u8), (self.val_form.name(), self.norm_form.name(), self.out_form.name()))),
    unproven,
)]
struct DsPoolStep {
    zone: ZoneKind,
    ragged: bool,
    keeping: Keeping,
    seqs: usize,
    rows: Extent,
    ratio: usize,
    dim: usize,
    eps: f32,
    val_form: &'static dyn Stored,
    norm_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

impl DsPoolStep {
    fn name(&self) -> &'static str {
        step_name(
            self.zone,
            self.ragged,
            ["ds_pool", "ds_pool_rows", "cpu_ds_pool", "cpu_ds_pool_rows"],
        )
    }

    fn groups(&self) -> usize {
        if self.ragged {
            self.seqs
        } else {
            self.seqs * self.rows.most()
        }
    }
}

fn pool_accepts(k: &DsPoolStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => form.name() == k.val_form.name(),
        2 => form.name() == k.norm_form.name(),
        3 | 4 => k.ragged && form.name() == "u32",
        5 => k.ragged && form.name() == "f32",
        _ => false,
    }
}

fn pool_emits(k: &DsPoolStep, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn pool_commit(k: &DsPoolStep) -> Option<KernelRef> {
    k.ragged
        .then(|| k.keeping.twin(|keeping| DsPoolStep { keeping, ..*k }))
        .flatten()
}

fn pool_source(k: &DsPoolStep) -> Source {
    let [r, d] = [k.ratio as u32, k.dim as u32];
    let body = if k.ragged {
        ds_pool_kv_ir::<true>(r, d, k.val_form, k.norm_form, k.out_form)
    } else {
        ds_pool_kv_ir::<false>(r, d, k.val_form, k.norm_form, k.out_form)
    };
    let mode = if k.ragged { "rows" } else { "seq" };
    let entry = format!(
        "plan_ds_pool_{mode}_{}_{}_{}_{}_{}",
        k.val_form.name(),
        k.norm_form.name(),
        k.out_form.name(),
        r,
        d
    );
    Source::named(body, entry)
}

fn pool_launches(k: &DsPoolStep, step: &Step) -> Vec<Launch> {
    let g = k.groups();
    if g == 0 {
        return Vec::new();
    }
    let copy = usize::from(k.ragged && k.keeping == Keeping::Peeks);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        if k.ragged { step.read(3) } else { step.read(0) },
        if k.ragged { step.read(4) } else { step.read(0) },
        if k.ragged { step.read(5) } else { step.read(0) },
        if k.ragged {
            k.keeping.keep(step)
        } else {
            step.out()
        },
        step.out(),
        Arg::count(k.seqs),
        if k.ragged {
            Arg::size(k.keeping.rows(k.rows))
        } else {
            Arg::size(k.rows)
        },
        Arg::count(copy),
        Arg::value(&k.eps),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((g, 1), THREADS as usize),
    }]
}

fn pool_load(k: &DsPoolStep, _: usize) -> Option<Load> {
    let g = k.groups();
    if g == 0 {
        return None;
    }
    let bytes = (k.rows.most() * k.dim * 4 * 2) as f64;
    Some(Load {
        threads: g * THREADS as usize,
        group: THREADS as usize,
        trips: if k.ragged { k.rows.most() } else { 1 } as f64,
        trip: Ops::default(),
        reads: vec![bytes],
        written: bytes,
        ..Default::default()
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = [self.seqs, self.rows.most(), self.dim],
    work = self.rows.most() * self.dim,
    runs_on = self.zone,
    accepts = cc_accepts,
    emits = cc_emits,
    source = cc_source(self),
    launches = cc_launches,
    shape = Shape::grid((self.rows.most().max(1), 1), THREADS as usize),
    load = cc_load,
    load_key = tessera_lower::load_key(((self.seqs, self.rows, self.context, self.ratio, self.dim, self.sparse), (self.kept.name(), self.src_form.name(), self.kept_form.name()))),
    unproven,
)]
struct CacheCompStep {
    zone: ZoneKind,
    seqs: usize,
    rows: Extent,
    live_ctx: Extent,
    context: usize,
    ratio: usize,
    dim: usize,
    kept: &'static dyn Layout,
    sparse: bool,
    src_form: &'static dyn Stored,
    kept_form: &'static dyn Stored,
}

impl CacheCompStep {
    fn name(&self) -> &'static str {
        if self.zone == ZoneKind::Cpu {
            "cpu_cache_comp"
        } else {
            "cache_comp"
        }
    }
}

fn cc_accepts(k: &CacheCompStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.src_form.name(),
        1 | 2 => form.name() == "u32",
        3 => form.name() == k.kept_form.name(),
        _ => false,
    }
}

fn cc_emits(_: &CacheCompStep, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn cc_source(k: &CacheCompStep) -> Source {
    let [r, d, ds] = [k.ratio as u32, k.dim as u32, (k.dim / k.ratio) as u32];
    let body = kept::attach(ds_cache_comp_ir(r, d, ds, k.src_form, k.kept_form), k.kept);
    let entry = format!(
        "plan_cache_comp_{}_{}_{}_{}_{}",
        k.kept.name(),
        k.src_form.name(),
        k.kept_form.name(),
        r,
        d
    );
    Source::named(body, entry)
}

fn cc_launches(k: &CacheCompStep, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.out(),
    ];
    args.extend(step.kept_for(k.kept, !k.sparse));
    args.extend([Arg::count(k.seqs), Arg::size(k.rows), Arg::size(k.live_ctx)]);
    args.extend(
        k.kept
            .values(k.seqs, k.context)
            .into_iter()
            .map(|v| Arg::count(v as usize)),
    );
    vec![Launch {
        args,
        shape: Shape::grid((k.rows.most().max(1), 1), THREADS as usize),
    }]
}

fn cc_load(k: &CacheCompStep, _: usize) -> Option<Load> {
    let bytes = (k.rows.most() * k.dim * 4) as f64;
    Some(Load {
        threads: k.rows.most().max(1) * THREADS as usize,
        group: THREADS as usize,
        trips: 1.0,
        trip: Ops::default(),
        reads: vec![bytes],
        written: bytes,
        ..Default::default()
    })
}

fn propose_pool(zone: ZoneKind, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::PoolKv(cfg)) = &node.term else {
        return None;
    };
    let (kv, gate, norm) = (node.args[0], node.args[1], node.args[2]);
    let val_form = plain(tree.node(kv).form);
    if plain(tree.node(gate).form).name() != val_form.name() {
        return None;
    }
    let norm_form = plain(tree.node(norm).form);
    let out_form = writable(node.form);
    let (seqs, rows, dim, out_len, mut reads) = if let Some(st) = cfg.state {
        let &[r, d] = &tree.node(kv).shape[..] else {
            return None;
        };
        let s = tree.fixed_kept(st)?[0];
        (
            s,
            tree.node(kv).extents[0],
            d,
            r * d,
            vec![
                Read::Node(kv),
                Read::Node(gate),
                Read::Node(norm),
                Read::Node(node.args[3]),
                Read::Node(node.args[4]),
                Read::Kept(st),
            ],
        )
    } else {
        let &[s, c, d] = &tree.node(kv).shape[..] else {
            return None;
        };
        if tree.node(kv).extents[0].runtime() {
            return None;
        }
        (
            s,
            tree.node(kv).extents[1],
            d,
            s * c * d,
            vec![Read::Node(kv), Read::Node(gate), Read::Node(norm)],
        )
    };
    let step = DsPoolStep {
        zone,
        ragged: cfg.state.is_some(),
        keeping: if cfg.state.is_some() {
            tree.keeping()
        } else {
            Keeping::Stores
        },
        seqs,
        rows,
        ratio: cfg.ratio as usize,
        dim,
        eps: cfg.eps,
        val_form,
        norm_form,
        out_form,
    };
    let _ = &mut reads;
    Some(vec![Draft::new(step, reads, out_len)])
}

fn propose_cc(zone: ZoneKind, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::CacheComp(cfg)) = &node.term else {
        return None;
    };
    let [src, slots, pos] = node.args[..] else {
        return None;
    };
    let &[_, dim] = &tree.node(src).shape[..] else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(cfg.kept)?;
    let sh = tree.fixed_kept(cfg.kept)?;
    let kept_form = writable(tree.kept_row_form(cfg.kept));
    let step = CacheCompStep {
        zone,
        seqs: sh[0],
        rows: tree.node(src).extents[0],
        live_ctx: node.extents[1],
        context,
        ratio: cfg.ratio as usize,
        dim,
        kept,
        sparse: tree.is_sparse_kept(cfg.kept),
        src_form: plain(tree.node(src).form),
        kept_form,
    };
    Some(vec![Draft::new(
        step,
        vec![
            Read::Node(src),
            Read::Node(slots),
            Read::Node(pos),
            Read::Kept(cfg.kept),
        ],
        1,
    )])
}

fn cpu_pool(t: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_pool(ZoneKind::Cpu, t, at)
}
fn gpu_pool(t: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_pool(ZoneKind::Gpu, t, at)
}
fn cpu_cc(t: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_cc(ZoneKind::Cpu, t, at)
}
fn gpu_cc(t: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_cc(ZoneKind::Gpu, t, at)
}

tessera_lower::rule!("cpu_pool_kv", cpu_pool);
tessera_lower::rule!("pool_kv", gpu_pool);
tessera_lower::rule!("cpu_cache_comp", cpu_cc);
tessera_lower::rule!("cache_comp", gpu_cc);
