//! CUDA Tensor-Core rule for DeepSeek-V4.1 `Op::SparseIndex`.

use crate::{LOCAL, fmt_code, resolve_cache};
use tessera_cuda_attention::{io_match, kept_stride, page_shift, plain_io};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::{self, Layout};
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Term, Tree, load_key,
};

const IDX_SRC: &str = include_str!("index.cu");
const SCORE_THREADS: usize = 128;
const SEL_THREADS: usize = 256;
const SCRATCH_FLOATS: usize = 16 * 1024 * 1024;
const MAX_PICK: usize = 2048;

tessera_device::device_module!(ds41_idx_mod = Cuda("ds41_index.cu", IDX_SRC, LOCAL));

tessera_registry::knob_table! {
    kernel "fast_ds41_index";
    score_batch, knob 1..=2048, dynamic;
    tile_cols, knob 32..=8192, dynamic;
    mx8 = 1, knob 0..=1;
}

fn idx_source(mx8: bool) -> Source {
    let text = ds41_idx_mod();
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry: if mx8 {
            "tessera_ds41_idx_batch_mx8"
        } else {
            "tessera_ds41_idx_batch"
        },
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_index",
    sizes = [self.seqs, self.total_rows.most(), self.max_cols, self.ih],
    work = self.total_rows.most() * self.max_cols * self.ih,
    accepts = idx_accepts,
    emits = idx_emits,
    needs = idx_needs(self),
    order = Order::PerConfig,
    source = idx_source(self.mx8),
    launches = idx_launches,
    load = idx_load,
    load_key = load_key(((self.seqs, self.total_rows, self.context, self.max_cols, self.batch, self.tile_cols, self.ih, self.id), (self.ratio, self.kd, self.topk, self.ctopk, self.cand_stride, self.cand_off, self.cand_len, self.bs), (self.ragged, self.has_cand, self.k_sparse, self.has_dep, self.tc, self.mx8, self.k_kept.name(), self.q_bf16, self.w_bf16, self.k_fmt))),
    unproven,
)]
struct Ds41IdxStep {
    ragged: bool,
    has_cand: bool,
    has_dep: bool,
    tc: bool,
    mx8: bool,
    seqs: usize,
    total_rows: Extent,
    live_ctx: Extent,
    context: usize,
    max_cols: usize,
    batch: usize,
    tile_cols: usize,
    ih: usize,
    id: usize,
    ratio: usize,
    kd: usize,
    topk: usize,
    ctopk: usize,
    cand_stride: usize,
    cand_off: usize,
    cand_len: usize,
    bs: usize,
    k_kept: &'static dyn Layout,
    k_sparse: bool,
    q_bf16: bool,
    w_bf16: bool,
    k_fmt: u8,
}

fn idx_needs(k: &Ds41IdxStep) -> Needs {
    Needs {
        fp16_tile: k.tc,
        ..needs(Backend::Cuda, 0, SEL_THREADS)
    }
}

fn idx_accepts(k: &Ds41IdxStep, input: usize, form: &dyn Stored) -> bool {
    let cand_i = 3;
    let sl_i = 3 + usize::from(k.has_cand);
    let dep_i = sl_i + 2 * usize::from(k.ragged);
    if input == 0 {
        io_match(k.q_bf16, form)
    } else if input == 1 {
        io_match(k.w_bf16, form)
    } else if input == 2 {
        fmt_code(form.name()) == Some(k.k_fmt)
    } else if (k.has_cand && input == cand_i) || (k.ragged && (input == sl_i || input == sl_i + 1))
    {
        form.name() == "u32"
    } else if k.has_dep && input == dep_i {
        plain_io(form)
    } else {
        false
    }
}

fn idx_emits(_: &Ds41IdxStep, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn idx_launches(k: &Ds41IdxStep, step: &Step) -> Vec<Launch> {
    let cand_arg = if k.has_cand { step.read(3) } else { step.out() };
    let sl_base = 3 + usize::from(k.has_cand);
    let (sl_arg, pos_arg) = if k.ragged {
        (step.read(sl_base), step.read(sl_base + 1))
    } else {
        (step.out(), step.out())
    };
    let table = if k.ragged {
        step.kept_for(k.k_kept, !k.k_sparse)
            .unwrap_or_else(|| step.out())
    } else {
        step.out()
    };
    let pshift = if k.ragged { page_shift(k.k_kept) } else { 0 };
    let ctx_param = if k.ragged {
        kept_stride(k.k_kept, k.context).map_or(k.context, |(s, _)| s)
    } else {
        k.context
    };
    let rows = k.total_rows.most().max(1);
    let score_mode = if k.tc { 0usize } else { 1usize };
    let across = if k.tc {
        k.max_cols.div_ceil(k.tile_cols).max(1)
    } else {
        k.max_cols.div_ceil(SCORE_THREADS).max(1)
    };
    let mut out = Vec::new();
    for m0 in (0..rows).step_by(k.batch) {
        let nm = (rows - m0).min(k.batch);
        let mk = |mode: usize| {
            vec![
                step.read(0),
                step.read(1),
                step.read(2),
                cand_arg.clone(),
                sl_arg.clone(),
                pos_arg.clone(),
                step.out(),
                step.out_at(1),
                table.clone(),
                Arg::count(mode),
                Arg::count(m0),
                Arg::count(nm),
                Arg::size(k.total_rows),
                Arg::count(k.seqs),
                Arg::size(k.live_ctx),
                Arg::count(k.max_cols),
                Arg::count(k.tile_cols),
                Arg::count(k.ih),
                Arg::count(k.id),
                Arg::count(k.ratio),
                Arg::count(k.kd),
                Arg::count(k.topk),
                Arg::count(k.ctopk),
                Arg::count(usize::from(k.has_cand)),
                Arg::count(k.cand_stride),
                Arg::count(k.cand_off),
                Arg::count(k.cand_len),
                Arg::count(k.bs),
                Arg::count(usize::from(k.ragged)),
                Arg::count(ctx_param),
                Arg::count(pshift),
                Arg::count(usize::from(k.q_bf16)),
                Arg::count(usize::from(k.w_bf16)),
                Arg::count(k.k_fmt as usize),
            ]
        };
        let score_y = if k.mx8 { nm.div_ceil(4) } else { nm };
        out.push(Launch {
            args: mk(score_mode),
            shape: Shape::grid((across, score_y), SCORE_THREADS),
        });
        out.push(Launch {
            args: mk(2),
            shape: Shape::grid((nm, 1), SEL_THREADS),
        });
    }
    out
}

fn idx_load(k: &Ds41IdxStep, _: usize) -> Option<Load> {
    let bytes = (k.total_rows.most() * k.max_cols * k.id) as f64;
    Some(Load {
        threads: k.total_rows.most().max(1) * SEL_THREADS,
        group: SEL_THREADS,
        trips: k.ih as f64,
        trip: Ops::default(),
        reads: vec![bytes],
        written: (k.total_rows.most() * (k.topk + k.ctopk) * 4) as f64,
        ..Default::default()
    })
}

fn check_index(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Op(Op::SparseIndex(cfg)) = &node.term else {
        return None;
    };
    if cfg.topk as usize > MAX_PICK || cfg.cand_topk as usize > MAX_PICK {
        return Some(Err("ds41 index topk exceeds 2048".into()));
    }
    let (q, w, k_t) = (node.args[0], node.args[1], node.args[2]);
    if !plain_io(tree.node(q).form) {
        return Some(Err("ds41 index q form unsupported".into()));
    }
    let q_bf16 = tree.node(q).form.name() == "bf16";
    if !plain_io(tree.node(w).form) {
        return Some(Err("ds41 index w form unsupported".into()));
    }
    let w_bf16 = tree.node(w).form.name() == "bf16";
    let (seqs, total_rows, context, live_ctx, ih, id, kd, k_kept, k_sparse, k_read, dep, k_fmt) =
        if cfg.ragged {
            let &[_, ih, id] = &tree.node(q).shape[..] else {
                return None;
            };
            let kn = tree.node(k_t);
            let &[seqs, _, kd] = &kn.shape[..] else {
                return None;
            };
            let kc = resolve_cache(tree, k_t)?;
            if !matches!(kc.layout.name(), "dense" | "paged" | "paged16") {
                return Some(Err(format!("ds41 index layout {}", kc.layout.name())));
            }
            let Some(k_fmt) = fmt_code(kc.form.name()) else {
                return Some(Err(format!("ds41 index k form {}", kc.form.name())));
            };
            (
                seqs,
                tree.node(q).extents[0],
                kc.context,
                kn.extents[1],
                ih,
                id,
                kd,
                kc.layout,
                kc.sparse,
                kc.read,
                kc.dep,
                k_fmt,
            )
        } else {
            let qn = tree.node(q);
            if qn.extents[0].runtime() {
                return None;
            }
            let &[seqs, ctx, ih, id] = &qn.shape[..] else {
                return None;
            };
            let Some(k_fmt) = fmt_code(tree.node(k_t).form.name()) else {
                return Some(Err("ds41 index forward k form unsupported".into()));
            };
            (
                seqs,
                Extent::Fixed(seqs * qn.extents[1].most()),
                ctx,
                qn.extents[1],
                ih,
                id,
                id,
                kept::DENSE,
                false,
                Read::Node(k_t),
                None,
                k_fmt,
            )
        };
    let ratio = cfg.ratio as usize;
    let bs = cfg.block_size.max(1) as usize;
    let cand_stride = if cfg.has_cand {
        *tree.node(node.args[3]).shape.last()?
    } else {
        0
    };
    let cand_off = (cfg.cand_off as usize).min(cand_stride);
    let cand_len = cand_stride.saturating_sub(cand_off);
    let live_cols = (live_ctx.most().min(context) / ratio).max(1);
    let max_cols = if cfg.has_cand {
        (cand_len * bs).max(1)
    } else {
        live_cols
    };
    let rows = total_rows.most().max(1);
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    let auto_batch = (SCRATCH_FLOATS / max_cols).clamp(1, rows);
    let batch = rows.clamp(1, tune.score_batch(|| auto_batch));
    let tc = id == 128 && ih >= 16 && ih.is_multiple_of(16);
    let mx8 = tc
        && !cfg.has_cand
        && cfg.ragged
        && batch >= 2
        && matches!(k_fmt, 2 | 4)
        && tune.mx8() != 0
        && tree.chip.starts_with("sm_12");
    let score_y = if mx8 { batch.div_ceil(4) } else { batch };
    let auto_tc = max_cols
        .div_ceil(96usize.div_ceil(score_y).max(1))
        .next_multiple_of(32)
        .clamp(32, 2048);
    let tile_cols = tune.tile_cols(|| auto_tc).next_multiple_of(32).max(32);

    let mut reads = vec![Read::Node(q), Read::Node(w), k_read];
    if cfg.has_cand {
        reads.push(Read::Node(node.args[3]));
    }
    if cfg.ragged {
        let b = 3 + usize::from(cfg.has_cand);
        reads.push(Read::Node(node.args[b]));
        reads.push(Read::Node(node.args[b + 1]));
    }
    if let Some(d) = dep {
        reads.push(d);
    }
    let step = Ds41IdxStep {
        ragged: cfg.ragged,
        has_cand: cfg.has_cand,
        has_dep: dep.is_some(),
        tc,
        mx8,
        seqs,
        total_rows,
        live_ctx,
        context,
        max_cols,
        batch,
        tile_cols,
        ih,
        id,
        ratio,
        kd,
        topk: cfg.topk as usize,
        ctopk: cfg.cand_topk as usize,
        cand_stride,
        cand_off,
        cand_len,
        bs,
        k_kept,
        k_sparse,
        q_bf16,
        w_bf16,
        k_fmt,
    };
    let sc_len = (batch * max_cols).max(1);
    let out_len = total_rows.most() * cfg.out_len() as usize;
    Some(Ok(vec![Draft::new(step, reads, out_len).scratch(sc_len)]))
}

cuda_rule!("fast_ds41_index", check = check_index);
