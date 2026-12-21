//! CUDA Tensor-Core rule for DeepSeek-V4.1 `Op::SparseIndex`.

use crate::{fmt_code, resolve_cache};
use tessera_cuda_attention::{io_match, kept_stride, page_shift, plain_io};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::{self, Layout};
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const IDX_SRC: &str = include_str!("index.cu");
const IDX_MX8_CUH: &str = include_str!("index_mx8.cuh");
const IDX_SEL11_CUH: &str = include_str!("index_sel11.cuh");
const IDX_LOCAL: &[(&str, &str)] = &[
    ("mla_common.cuh", tessera_cuda_attention::MLA_COMMON_CUH),
    ("index_mx8.cuh", IDX_MX8_CUH),
    ("index_sel11.cuh", IDX_SEL11_CUH),
];
const SCORE_THREADS: usize = 128;
const MX8_THREADS: usize = 256;
const SEL_THREADS: usize = 256;
const MAX_PICK: usize = 2048;
const SEL11_SMEM: usize = 24_640;
const NVF4_SMEM: usize = 29_248;

tessera_device::device_module!(
    ds41_idx_mod,
    ds41_idx_with = Cuda("ds41_index.cu", IDX_SRC, IDX_LOCAL)
);

tessera_lower::knob_table! {
    kernel "fast_ds41_index";
    score_batch, knob 1..=2048, dynamic;
    scratch_mb = 64, knob 1..=256;
    radix11 = 0, knob 0..=3;
    tile_cols, knob 32..=65536, dynamic;
    mx8 = 1, knob 0..=2;
    stream_tile = 16384, knob 0..=65536;
    stream_rows = 64, knob 1..=2048;
    l2_mb = 22, knob 1..=256;
    l2_mb = 88, chip "sm_120";
    stream_ctas = 96, knob 16..=512;
    stream_ctas = 192, chip "sm_120";
}

fn idx_entry_source(entry: &'static str, tag: &'static str) -> Source {
    ds41_idx_with(entry, [("DSI_ONLY", 1), (tag, 1)])
}

fn idx_source(mx8: bool, nvf4: bool, has_cand: bool, stream: bool) -> Source {
    let (entry, tag) = match (stream, nvf4, mx8, has_cand) {
        (true, true, _, false) => ("tessera_dsi_tiled_nvf4", "DSI_ONLY_TILED_NVF4"),
        (true, false, true, false) => ("tessera_dsi_tiled_mx8", "DSI_ONLY_TILED_MX8"),
        (true, _, _, _) => ("tessera_dsi_tiled_tc", "DSI_ONLY_TILED_TC"),
        (false, true, _, false) => ("tessera_dsi_batch_nvf4", "DSI_ONLY_BATCH_NVF4"),
        (false, _, true, true) => ("tessera_ds41_idx_batch_cand_mx8", "DSI_ONLY_BATCH_CAND_MX8"),
        (false, _, true, false) => ("tessera_ds41_idx_batch_mx8", "DSI_ONLY_BATCH_MX8"),
        (false, _, false, _) => ("tessera_ds41_idx_batch", "DSI_ONLY_BATCH_TC"),
    };
    idx_entry_source(entry, tag)
}

fn score_source(tc: bool, mx8: bool, has_cand: bool) -> Source {
    let (entry, tag) = if mx8 && has_cand {
        ("tessera_ds41_idx_score_cand_mx8", "DSI_ONLY_SCORE_CAND_MX8")
    } else if mx8 {
        ("tessera_ds41_idx_score_mx8", "DSI_ONLY_SCORE_MX8")
    } else if tc {
        ("tessera_ds41_idx_score_tc", "DSI_ONLY_SCORE_TC")
    } else {
        ("tessera_ds41_idx_score_gen", "DSI_ONLY_SCORE_GEN")
    };
    idx_entry_source(entry, tag)
}

fn score_threads(mx8: bool) -> usize {
    if mx8 { MX8_THREADS } else { SCORE_THREADS }
}

fn score_grid_y(rows: usize, mx8: bool) -> usize {
    if mx8 { rows.div_ceil(8) } else { rows }
}

#[derive(Clone, Copy, Debug)]
struct IdxCore {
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
    tile_cols: usize,
    ih: usize,
    id: usize,
    ratio: usize,
    kd: usize,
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

impl IdxCore {
    fn key(&self) -> impl std::hash::Hash + '_ {
        (
            (
                self.seqs,
                self.total_rows,
                self.context,
                self.max_cols,
                self.tile_cols,
                self.ih,
                self.id,
            ),
            (
                self.ratio,
                self.kd,
                self.cand_stride,
                self.cand_off,
                self.cand_len,
                self.bs,
            ),
            (
                self.ragged,
                self.has_cand,
                self.k_sparse,
                self.has_dep,
                self.tc,
                self.mx8,
                self.k_kept.name(),
                self.q_bf16,
                self.w_bf16,
                self.k_fmt,
            ),
        )
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        let cand_i = 3;
        let sl_i = 3 + usize::from(self.has_cand);
        let dep_i = sl_i + 2 * usize::from(self.ragged);
        if input == 0 {
            io_match(self.q_bf16, form)
        } else if input == 1 {
            io_match(self.w_bf16, form)
        } else if input == 2 {
            fmt_code(form.name()) == Some(self.k_fmt)
        } else if (self.has_cand && input == cand_i)
            || (self.ragged && (input == sl_i || input == sl_i + 1))
        {
            form.name() == "u32"
        } else if self.has_dep && input == dep_i {
            plain_io(form)
        } else {
            false
        }
    }

    fn common_args(&self, step: &Step) -> (Arg, Arg, Arg, Arg, usize, usize, usize) {
        let cand_arg = if self.has_cand {
            step.read(3)
        } else {
            step.out()
        };
        let sl_base = 3 + usize::from(self.has_cand);
        let (sl_arg, pos_arg) = if self.ragged {
            (step.read(sl_base), step.read(sl_base + 1))
        } else {
            (step.out(), step.out())
        };
        let table = if self.ragged {
            step.kept_for(self.k_kept, !self.k_sparse)
                .unwrap_or_else(|| step.out())
        } else {
            step.out()
        };
        let pshift = if self.ragged {
            page_shift(self.k_kept)
        } else {
            0
        };
        let ctx_param = if self.ragged {
            kept_stride(self.k_kept, self.context).map_or(self.context, |(s, _)| s)
        } else {
            self.context
        };
        let across = if self.tc {
            self.max_cols.div_ceil(self.tile_cols).max(1)
        } else {
            self.max_cols.div_ceil(SCORE_THREADS).max(1)
        };
        (cand_arg, sl_arg, pos_arg, table, pshift, ctx_param, across)
    }

    fn push_tail_args(&self, dst: &mut Vec<Arg>, ctx_param: usize, pshift: usize) {
        dst.extend([
            Arg::count(usize::from(self.has_cand)),
            Arg::count(self.cand_stride),
            Arg::count(self.cand_off),
            Arg::count(self.cand_len),
            Arg::count(self.bs),
            Arg::count(usize::from(self.ragged)),
            Arg::count(ctx_param),
            Arg::count(pshift),
            Arg::count(usize::from(self.q_bf16)),
            Arg::count(usize::from(self.w_bf16)),
            Arg::count(self.k_fmt as usize),
        ]);
    }

    fn score_load(&self, group: usize, out_cols: usize) -> Option<Load> {
        let rows = self.total_rows.most();
        Some(Load {
            threads: rows.max(1) * group,
            group,
            trips: self.ih as f64,
            trip: Ops::default(),
            reads: vec![(rows * self.max_cols * self.id) as f64],
            written: (rows * out_cols * 4) as f64,
            ..Default::default()
        })
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_index",
    sizes = [self.c.seqs, self.c.total_rows.most(), self.c.max_cols, self.c.ih],
    work = self.c.total_rows.most() * self.c.max_cols * self.c.ih,
    accepts = idx_accepts,
    emits = idx_emits,
    needs = idx_needs(self),
    order = Order::PerConfig,
    source = idx_source(self.c.mx8, self.nvf4, self.c.has_cand, self.stream_cols > 0),
    launches = idx_launches,
    load = idx_load,
    load_key = load_key((self.c.key(), self.batch, self.topk, self.ctopk, self.radix11, self.nvf4, self.stream_cols)),
    unproven,
)]
struct Ds41IdxStep {
    c: IdxCore,
    batch: usize,
    topk: usize,
    ctopk: usize,
    radix11: u8,
    nvf4: bool,
    stream_cols: usize,
}

fn idx_needs(k: &Ds41IdxStep) -> Needs {
    Needs {
        fp16_tile: k.c.tc,
        dynamic_shared: if k.nvf4 {
            NVF4_SMEM
        } else if k.radix11 > 0 || k.stream_cols > 0 {
            SEL11_SMEM
        } else {
            0
        },
        ..needs(Backend::Cuda, 0, SEL_THREADS)
    }
}

fn idx_accepts(k: &Ds41IdxStep, input: usize, form: &dyn Stored) -> bool {
    k.c.accepts(input, form)
}

fn idx_emits(_: &Ds41IdxStep, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn idx_launches(k: &Ds41IdxStep, step: &Step) -> Vec<Launch> {
    let c = &k.c;
    let (cand_arg, sl_arg, pos_arg, table, pshift, ctx_param, across_all) = c.common_args(step);
    let rows = c.total_rows.most().max(1);
    let score_mode = if k.nvf4 && k.radix11 == 3 {
        4usize
    } else if c.tc {
        0usize
    } else {
        1usize
    };
    let sel_mode = if k.stream_cols > 0 {
        7usize
    } else {
        match k.radix11 {
            1 => 3usize,
            2 => 5usize,
            3 => 6usize,
            _ => 2usize,
        }
    };
    let col_step = if k.stream_cols > 0 {
        k.stream_cols
    } else {
        c.max_cols.max(1)
    };
    let sc_stride = if k.stream_cols > 0 {
        k.stream_cols
    } else {
        c.max_cols
    };
    let mut out = Vec::new();
    for m0 in (0..rows).step_by(k.batch) {
        let nm = (rows - m0).min(k.batch);
        let score_y = score_grid_y(nm, c.mx8);
        let sth = score_threads(c.mx8);
        for col_off in (0..c.max_cols).step_by(col_step) {
            let mk = |mode: usize| {
                let mut args = vec![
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
                    Arg::size(c.total_rows),
                    Arg::count(c.seqs),
                    Arg::size(c.live_ctx),
                    Arg::count(c.max_cols),
                    Arg::count(c.tile_cols),
                    Arg::count(c.ih),
                    Arg::count(c.id),
                    Arg::count(c.ratio),
                    Arg::count(c.kd),
                    Arg::count(k.topk),
                    Arg::count(k.ctopk),
                ];
                c.push_tail_args(&mut args, ctx_param, pshift);
                if k.stream_cols > 0 {
                    args.extend([Arg::count(col_off), Arg::count(sc_stride)]);
                }
                args
            };
            let across = if k.stream_cols > 0 {
                let tw = (c.max_cols - col_off).min(k.stream_cols);
                if c.tc {
                    tw.div_ceil(c.tile_cols).max(1)
                } else {
                    tw.div_ceil(SCORE_THREADS).max(1)
                }
            } else {
                across_all
            };
            let grid = if k.nvf4 {
                (score_y, across)
            } else {
                (across, score_y)
            };
            out.push(Launch {
                args: mk(score_mode),
                shape: Shape::grid(grid, sth),
            });
            out.push(Launch {
                args: mk(sel_mode),
                shape: Shape::grid((nm, 1), SEL_THREADS),
            });
        }
    }
    out
}

fn idx_load(k: &Ds41IdxStep, _: usize) -> Option<Load> {
    k.c.score_load(SEL_THREADS, k.topk + k.ctopk)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_index",
    sizes = [self.c.seqs, self.c.total_rows.most(), self.c.max_cols, self.c.ih],
    work = self.c.total_rows.most() * self.c.max_cols * self.c.ih,
    accepts = sc_accepts,
    emits = sc_emits,
    needs = sc_needs(self),
    order = Order::PerConfig,
    source = score_source(self.c.tc, self.c.mx8, self.c.has_cand),
    launches = sc_launches,
    load = sc_load,
    load_key = load_key(self.c.key()),
    unproven,
)]
struct Ds41IdxScore {
    c: IdxCore,
}

fn sc_needs(k: &Ds41IdxScore) -> Needs {
    let smem = if k.c.mx8 && k.c.has_cand {
        18 * 1024
    } else if k.c.mx8 {
        9 * 1024
    } else if k.c.tc {
        18 * 1024
    } else {
        0
    };
    Needs {
        fp16_tile: k.c.tc,
        ..needs(Backend::Cuda, smem, score_threads(k.c.mx8))
    }
}

fn sc_accepts(k: &Ds41IdxScore, input: usize, form: &dyn Stored) -> bool {
    k.c.accepts(input, form)
}

fn sc_emits(_: &Ds41IdxScore, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn sc_launches(k: &Ds41IdxScore, step: &Step) -> Vec<Launch> {
    let c = &k.c;
    let (cand_arg, sl_arg, pos_arg, table, pshift, ctx_param, across) = c.common_args(step);
    let rows = c.total_rows.most().max(1);
    let score_y = score_grid_y(rows, c.mx8);
    let sth = score_threads(c.mx8);
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        cand_arg,
        sl_arg,
        pos_arg,
        step.out(),
        table,
        Arg::count(rows),
        Arg::size(c.total_rows),
        Arg::count(c.seqs),
        Arg::size(c.live_ctx),
        Arg::count(c.max_cols),
        Arg::count(c.tile_cols),
        Arg::count(c.ih),
        Arg::count(c.id),
        Arg::count(c.ratio),
        Arg::count(c.kd),
    ];
    c.push_tail_args(&mut args, ctx_param, pshift);
    vec![Launch {
        args,
        shape: Shape::grid((across, score_y), sth),
    }]
}

fn sc_load(k: &Ds41IdxScore, _: usize) -> Option<Load> {
    k.c.score_load(SCORE_THREADS, k.c.max_cols)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_index_select",
    sizes = [self.seqs, self.total_rows.most(), self.max_cols, self.topk],
    work = self.total_rows.most() * self.max_cols,
    accepts = sel_accepts,
    emits = sel_emits,
    needs = needs(Backend::Cuda, 10 * 1024, SEL_THREADS),
    order = Order::PerConfig,
    source = idx_entry_source("tessera_ds41_idx_select", "DSI_ONLY_SELECT"),
    launches = sel_launches,
    load = sel_load,
    load_key = load_key((self.seqs, self.total_rows, self.max_cols, self.ratio, self.topk, self.ctopk, self.has_cand, self.cand_stride, self.cand_off, self.bs, self.ragged)),
    unproven,
)]
struct Ds41IdxSelect {
    ragged: bool,
    has_cand: bool,
    seqs: usize,
    total_rows: Extent,
    live_ctx: Extent,
    max_cols: usize,
    ratio: usize,
    topk: usize,
    ctopk: usize,
    cand_stride: usize,
    cand_off: usize,
    bs: usize,
}

fn sel_accepts(k: &Ds41IdxSelect, input: usize, form: &dyn Stored) -> bool {
    let n_u32 = usize::from(k.has_cand) + 2 * usize::from(k.ragged);
    if input == 0 {
        form.name() == "f32"
    } else if input <= n_u32 {
        form.name() == "u32"
    } else {
        false
    }
}

fn sel_emits(_: &Ds41IdxSelect, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn sel_launches(k: &Ds41IdxSelect, step: &Step) -> Vec<Launch> {
    let cand_arg = if k.has_cand { step.read(1) } else { step.out() };
    let sl_base = 1 + usize::from(k.has_cand);
    let (sl_arg, pos_arg) = if k.ragged {
        (step.read(sl_base), step.read(sl_base + 1))
    } else {
        (step.out(), step.out())
    };
    let rows = k.total_rows.most().max(1);
    vec![Launch {
        args: vec![
            step.read(0),
            cand_arg,
            sl_arg,
            pos_arg,
            step.out(),
            Arg::count(rows),
            Arg::size(k.total_rows),
            Arg::count(k.seqs),
            Arg::size(k.live_ctx),
            Arg::count(k.max_cols),
            Arg::count(k.ratio),
            Arg::count(k.topk),
            Arg::count(k.ctopk),
            Arg::count(usize::from(k.has_cand)),
            Arg::count(k.cand_stride),
            Arg::count(k.cand_off),
            Arg::count(k.bs),
            Arg::count(usize::from(k.ragged)),
        ],
        shape: Shape::grid((rows, 1), SEL_THREADS),
    }]
}

fn sel_load(k: &Ds41IdxSelect, _: usize) -> Option<Load> {
    let bytes = (k.total_rows.most() * k.max_cols * 4) as f64;
    Some(Load {
        threads: k.total_rows.most().max(1) * SEL_THREADS,
        group: SEL_THREADS,
        trips: 4.0,
        trip: Ops::default(),
        reads: vec![bytes],
        written: (k.total_rows.most() * (k.topk + k.ctopk) * 4) as f64,
        ..Default::default()
    })
}

struct IndexInputs {
    seqs: usize,
    total_rows: Extent,
    context: usize,
    live_ctx: Extent,
    ih: usize,
    id: usize,
    kd: usize,
    k_kept: &'static dyn Layout,
    k_sparse: bool,
    k_read: Read,
    dep: Option<Read>,
    k_fmt: u8,
}

fn index_inputs(tree: &Tree, q: T, k_t: T, ragged: bool) -> Option<Result<IndexInputs, String>> {
    let qn = tree.node(q);
    if ragged {
        let &[_, ih, id] = &qn.shape[..] else {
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
        return Some(Ok(IndexInputs {
            seqs,
            total_rows: qn.extents[0],
            context: kc.context,
            live_ctx: kn.extents[1],
            ih,
            id,
            kd,
            k_kept: kc.layout,
            k_sparse: kc.sparse,
            k_read: kc.read,
            dep: kc.dep,
            k_fmt,
        }));
    }
    if qn.extents[0].runtime() {
        return None;
    }
    let &[seqs, context, ih, id] = &qn.shape[..] else {
        return None;
    };
    let Some(k_fmt) = fmt_code(tree.node(k_t).form.name()) else {
        return Some(Err("ds41 index forward k form unsupported".into()));
    };
    let live_ctx = qn.extents[1];
    Some(Ok(IndexInputs {
        seqs,
        total_rows: Extent::Fixed(seqs * live_ctx.most()),
        context,
        live_ctx,
        ih,
        id,
        kd: id,
        k_kept: kept::DENSE,
        k_sparse: false,
        k_read: Read::Node(k_t),
        dep: None,
        k_fmt,
    }))
}

fn push_opt_reads(dst: &mut Vec<Read>, args: &[T], has_cand: bool, ragged: bool) {
    if has_cand {
        dst.push(Read::Node(args[3]));
    }
    if ragged {
        let base = 3 + usize::from(has_cand);
        dst.push(Read::Node(args[base]));
        dst.push(Read::Node(args[base + 1]));
    }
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
    let Some(q_bf16) = tessera_device::form_bf16(tree.node(q).form) else {
        return Some(Err("ds41 index q form unsupported".into()));
    };
    let Some(w_bf16) = tessera_device::form_bf16(tree.node(w).form) else {
        return Some(Err("ds41 index w form unsupported".into()));
    };
    let inp = match index_inputs(tree, q, k_t, cfg.ragged)? {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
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
    let live_cols = (inp.live_ctx.most().min(inp.context) / ratio).max(1);
    let max_cols = if cfg.has_cand {
        (cand_len * bs).max(1)
    } else {
        live_cols
    };
    let rows = inp.total_rows.most().max(1);
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    let tc = inp.id == 128 && inp.ih >= 16 && inp.ih.is_multiple_of(16);
    let topk = cfg.topk as usize;
    let ctopk = cfg.cand_topk as usize;
    let raw_st = tune.stream_tile();
    let cand_mx8 = tc
        && cfg.ragged
        && matches!(inp.k_fmt, 2 | 4)
        && tune.mx8() != 0
        && tree.chip.starts_with("sm_12");
    let raw_nvf4 = cand_mx8 && !cfg.has_cand && inp.ih == 32 && inp.k_fmt == 4 && tune.mx8() == 2;
    let radix11 =
        if cand_mx8 && !cfg.has_cand && (ctopk == 0 || bs == 8) && max_cols.is_multiple_of(4) {
            let r = tune.radix11() as u8;
            if r == 3 && !raw_nvf4 { 2 } else { r }
        } else {
            0
        };
    let tc_step = if raw_nvf4 { 64 } else { 32 };
    let st_align = if ctopk > 0 { tc_step.max(bs) } else { tc_step };
    let stream_cols = if raw_st > 0
        && !cfg.has_cand
        && rows >= tune.stream_rows()
        && topk > 0
        && radix11 != 3
    {
        let aligned = raw_st.next_multiple_of(st_align);
        if max_cols > aligned && (ctopk == 0 || aligned.is_multiple_of(bs)) {
            aligned
        } else {
            0
        }
    } else {
        0
    };
    let state_words = 2 * ((topk + 1) + if ctopk > 0 { ctopk + 1 } else { 0 });
    let auto_batch = if stream_cols > 0 {
        // Keep per-tile scores and state inside chip L2 cache.
        let total_words = tune.l2_mb() * 256 * 1024;
        let score_words = total_words * 8 / 11;
        let row_words = stream_cols + state_words;
        let b = (score_words / stream_cols)
            .min(total_words / row_words)
            .clamp(1, rows);
        if cand_mx8 && b >= 64 {
            (b / 64) * 64
        } else if cand_mx8 && b >= 8 {
            (b / 8) * 8
        } else {
            b
        }
    } else {
        let scratch_words = tune.scratch_mb() * 256 * 1024;
        (scratch_words / max_cols).clamp(1, rows)
    };
    let batch = rows.clamp(1, tune.score_batch(|| auto_batch));
    let mx8 = cand_mx8 && (cfg.has_cand || batch >= 2);
    let score_y = score_grid_y(batch, mx8);
    let nvf4 = mx8 && !cfg.has_cand && inp.ih == 32 && inp.k_fmt == 4 && tune.mx8() == 2;
    let target_ctas: usize = if nvf4 {
        if stream_cols > 0 {
            tune.stream_ctas()
        } else {
            192
        }
    } else {
        96
    };
    let max_tc: usize = if nvf4 { 16_384 } else { 2048 };
    let span_cols = if stream_cols > 0 {
        stream_cols
    } else {
        max_cols
    };
    let auto_tc = span_cols
        .div_ceil(target_ctas.div_ceil(score_y).max(1))
        .next_multiple_of(tc_step)
        .clamp(tc_step, max_tc);
    let tile_cols = tune
        .tile_cols(|| auto_tc)
        .next_multiple_of(tc_step)
        .max(tc_step);

    let mut reads = vec![Read::Node(q), Read::Node(w), inp.k_read];
    push_opt_reads(&mut reads, &node.args, cfg.has_cand, cfg.ragged);
    if let Some(d) = inp.dep {
        reads.push(d);
    }
    let sc_len = if stream_cols > 0 {
        (batch * stream_cols).next_multiple_of(4) + batch * state_words
    } else {
        (batch * max_cols).max(1)
    };
    let out_len = inp.total_rows.most() * cfg.out_len() as usize;
    let core = IdxCore {
        ragged: cfg.ragged,
        has_cand: cfg.has_cand,
        has_dep: inp.dep.is_some(),
        tc,
        mx8,
        seqs: inp.seqs,
        total_rows: inp.total_rows,
        live_ctx: inp.live_ctx,
        context: inp.context,
        max_cols,
        tile_cols,
        ih: inp.ih,
        id: inp.id,
        ratio,
        kd: inp.kd,
        cand_stride,
        cand_off,
        cand_len,
        bs,
        k_kept: inp.k_kept,
        k_sparse: inp.k_sparse,
        q_bf16,
        w_bf16,
        k_fmt: inp.k_fmt,
    };
    if batch >= rows && !nvf4 && radix11 == 0 && stream_cols == 0 {
        let mut sel_reads = vec![Read::Draft(0)];
        push_opt_reads(&mut sel_reads, &node.args, cfg.has_cand, cfg.ragged);
        let select = Ds41IdxSelect {
            ragged: cfg.ragged,
            has_cand: cfg.has_cand,
            seqs: inp.seqs,
            total_rows: inp.total_rows,
            live_ctx: inp.live_ctx,
            max_cols,
            ratio,
            topk,
            ctopk,
            cand_stride,
            cand_off,
            bs,
        };
        return Some(Ok(vec![
            Draft::new(Ds41IdxScore { c: core }, reads, sc_len),
            Draft::new(select, sel_reads, out_len),
        ]));
    }
    let step = Ds41IdxStep {
        c: core,
        batch,
        topk,
        ctopk,
        radix11,
        nvf4,
        stream_cols,
    };
    Some(Ok(vec![Draft::new(step, reads, out_len).scratch(sc_len)]))
}

cuda_rule!("fast_ds41_index", check = check_index);
