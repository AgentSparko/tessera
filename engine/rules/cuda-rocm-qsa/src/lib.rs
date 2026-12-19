//! QSA top-k, Lightning Indexer and Gated DeltaNet rules.

mod conv;
mod delta;
mod delta_dec;
mod indexer;
#[cfg(test)]
mod indexer_test;

mod qsa_cert;

use tessera_cuda_attention::{
    KeptSpan, MLA_COMMON_CUH, io_match, page_shift, parse_span, plain_io,
};
use tessera_device::{Backend, cuda_rule, needs, rocm_rule};
use tessera_graph::{Op, Order, Qsa, QsaMrope};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Compute, Draft, Extent, Home, Kernel, Launch, Load, Needs, Ops, Read, Shape,
    Source, Step, T, Term, Tree,
};

const KERNEL_QSA: &str = include_str!("qsa.cu");
const SCORE_BATCH: usize = 256;
const QSA_MAX_TOPK: usize = 2048;
const QSA_MAX_ROPE_ANGLE: f64 = 1_048_576.0;
const QSA_KEY_DIM_MAX: usize = 512;
const QSA_KEY_SMEM: usize = QSA_KEY_DIM_MAX * 4 + 32;
const QSA_BATCH_SMEM: usize = 17_600;

tessera_lower::knob_table! {
    kernel "fast_qsa";
    score_batch = SCORE_BATCH, knob 1..=1024;
    score_batch = 512, chip "sm_120";
    score_batch = 512, chip "sm_121";
    keys_min_blocks, knob 1..=12, unset;
    min_blocks, knob 1..=4, unset;
    tc_min_blocks, knob 1..=5, unset;
    tc_min_blocks = 5, chip "sm_121";
    fast_topk = 1, knob 0..=1;
}

tessera_lower::knob_table! {
    kernel "rocm_fast_qsa" as RocmTune;
    score_batch = SCORE_BATCH, knob 1..=1024;
    keys_waves_per_eu, knob 1..=16, unset;
    waves_per_eu, knob 1..=16, unset;
}

const QSA_LOCAL: &[(&str, &str)] = &[
    ("mla_common.cuh", MLA_COMMON_CUH),
    ("qsa_compat.cuh", include_str!("qsa_compat.cuh")),
];

tessera_device::device_module!(qsa_text = Cuda("qsa.cu", KERNEL_QSA, QSA_LOCAL));
tessera_device::device_module!(rocm_qsa_text = Rocm("qsa.kernel", KERNEL_QSA, QSA_LOCAL));

fn qsa_source_defs(
    rocm: bool,
    entry: &'static str,
    defs: impl IntoIterator<Item = (&'static str, usize)>,
) -> Source {
    if rocm {
        let text = tessera_device::cuda_prefixed(rocm_qsa_text(), defs);
        Source::rocm(text, entry)
    } else {
        let text = tessera_device::cuda_prefixed(qsa_text(), defs);
        Source::Fixed {
            text: ByBackend::from_fn(|_| text),
            entry,
        }
    }
}

fn qsa_source(rocm: bool, entry: &'static str, def: Option<(&'static str, usize)>) -> Source {
    qsa_source_defs(rocm, entry, def)
}

fn k_fmt_code(form: &dyn Stored) -> Option<usize> {
    match form.name() {
        "fp8" => Some(0),
        "bf16" => Some(1),
        "f32" => Some(2),
        _ => None,
    }
}

/// Shared QSA block-key configuration for whole and incremental passes.
#[derive(Clone, Copy, Debug)]
struct QsaKeySpec {
    seqs: usize,
    max_blocks: usize,
    context: usize,
    dim: usize,
    compress: usize,
    rotary: usize,
    theta: f32,
    eps: f32,
    kept: &'static dyn Layout,
    k_form: &'static dyn Stored,
    kn_bf16: bool,
    mrope: Option<QsaMrope>,
    axes: usize,
    mrope_stride: usize,
    keys_min_blocks: Option<u32>,
    rocm: bool,
}

impl QsaKeySpec {
    fn key_load(&self, blocks: usize, elem_bytes: usize) -> Option<Load> {
        let blocks = blocks.max(1);
        let read_k = self.k_form.bytes(blocks * self.compress * self.dim) as f64;
        let mut reads = vec![read_k];
        if self.mrope.is_some() {
            reads.push((blocks * self.axes * 4) as f64);
        }
        let out_b = (blocks * self.dim * elem_bytes) as f64;
        Some(Load {
            threads: blocks * 128,
            group: 128,
            trips: self.compress.max(1) as f64,
            trip: Ops {
                loads: 1.0,
                stores: 1.0,
                fresh: 1.0,
                width: elem_bytes as f64,
                ..Ops::default()
            },
            reads,
            written: out_b,
            flight: 256.0,
            ..Load::default()
        })
    }

    fn append_tail(&self, args: &mut Vec<Arg>, live: Extent) {
        args.extend([
            Arg::value(&self.theta),
            Arg::value(&self.eps),
            Arg::count(self.seqs),
            Arg::count(self.max_blocks),
            Arg::size(live),
            Arg::count(self.dim),
            Arg::count(self.compress),
            Arg::count(self.rotary),
            Arg::count(self.context),
            Arg::count(page_shift(self.kept)),
            Arg::count(k_fmt_code(self.k_form).expect("checked k_form")),
            Arg::count(usize::from(self.kn_bf16)),
        ]);
    }

    fn append_mrope(&self, args: &mut Vec<Arg>, step: &Step, mrope_idx: usize) {
        let (mrope, mrope_host, has_mrope, interleaved, sections) = match self.mrope {
            Some(mr) => {
                let buf = step.read(mrope_idx);
                let host = if self.mrope_stride == 0 && self.kept.page().is_some() {
                    Arg::KeptHost(step.reads[mrope_idx])
                } else {
                    buf.clone()
                };
                (buf, host, 1usize, usize::from(mr.interleaved), mr.sections)
            }
            None => (step.read(0), step.read(0), 0usize, 0usize, [0, 0, 0]),
        };
        args.extend([
            mrope,
            mrope_host,
            Arg::count(has_mrope),
            Arg::count(interleaved),
            Arg::count(self.axes),
            Arg::count(sections[0] as usize),
            Arg::count(sections[1] as usize),
            Arg::count(sections[2] as usize),
            Arg::count(self.mrope_stride),
        ]);
    }
}

/// CUDA pooling, RMSNorm, and half-split RoPE for QSA block keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_qsa_keys",
    sizes = [self.spec.seqs, self.spec.max_blocks, self.spec.dim],
    work = self.spec.seqs * self.spec.max_blocks * self.spec.dim * self.spec.compress,
    accepts = qkeys_accepts,
    emits = qkeys_emits,
    needs = qkeys_needs(self.spec.rocm),
    order = Order::PerConfig,
    source = qsa_source(self.spec.rocm, "tessera_qsa_keys", self.spec.keys_min_blocks.map(|v| ("QSA_KEY_MIN_BLOCKS", v as usize))),
    launches = qkeys_launches,
    load = qkeys_load,
    load_key = tessera_lower::load_key(((self.spec.seqs, self.spec.max_blocks, self.keys, self.spec.context, self.spec.dim, self.spec.compress, self.spec.rotary), (self.spec.kept.name(), self.spec.k_form.name(), self.spec.kn_bf16, self.spec.theta.to_bits(), self.spec.eps.to_bits()), (self.spec.mrope.map(|m| (m.sections, m.interleaved)), self.spec.axes, self.spec.mrope_stride, self.spec.keys_min_blocks, self.spec.rocm))),
    unproven,
)]
struct FastQsaKeys {
    spec: QsaKeySpec,
    keys: Extent,
}

fn qkeys_needs(rocm: bool) -> Needs {
    needs(
        if rocm { Backend::Rocm } else { Backend::Cuda },
        QSA_KEY_SMEM,
        128,
    )
}

fn qkeys_emits(_: &FastQsaKeys, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn qkeys_accepts(k: &FastQsaKeys, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.spec.k_form.name(),
        1 => io_match(k.spec.kn_bf16, form),
        2 if k.spec.mrope.is_some() => form.name() == "u32",
        _ => false,
    }
}

fn qkeys_load(k: &FastQsaKeys, _: usize) -> Option<Load> {
    k.spec.key_load(k.spec.seqs * k.spec.max_blocks, 4)
}

fn qkeys_launches(k: &FastQsaKeys, step: &Step) -> Vec<Launch> {
    let table = step
        .kept_for(k.spec.kept, true)
        .unwrap_or_else(|| step.read(0));
    let k_host = if k.spec.kept.page().is_some() {
        Arg::KeptHost(step.reads[0])
    } else {
        step.read(0)
    };
    let mut args = vec![step.read(0), step.read(1), step.out(), table, k_host];
    k.spec.append_tail(&mut args, k.keys);
    k.spec.append_mrope(&mut args, step, 2);
    let shape = Shape::Grid {
        across: k.spec.max_blocks.max(1),
        down: k.spec.seqs.max(1),
        threads: 128,
    };
    vec![Launch { args, shape }]
}

/// CUDA incremental block-key update into persistent `block_cache`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_qsa_keys_inc",
    sizes = [self.rows, self.spec.max_blocks, self.spec.dim],
    work = self.rows * (self.spec.dim * self.spec.compress + self.all_picks),
    accepts = qkeys_inc_accepts,
    emits = qkeys_inc_emits,
    needs = qkeys_needs(self.spec.rocm),
    order = Order::PerConfig,
    source = qsa_source(self.spec.rocm, "tessera_qsa_keys_inc", self.spec.keys_min_blocks.map(|v| ("QSA_KEY_MIN_BLOCKS", v as usize))),
    launches = qkeys_inc_launches,
    load = qkeys_inc_load,
    load_key = tessera_lower::load_key(((self.spec.seqs, self.rows, self.spec.max_blocks, self.spec.context, self.spec.dim, self.spec.compress, self.spec.rotary, self.all_picks, self.q_bf16), (self.spec.kept.name(), self.spec.k_form.name(), self.spec.kn_bf16, self.bk_bf16, self.spec.theta.to_bits(), self.spec.eps.to_bits()), (self.spec.mrope.map(|m| (m.sections, m.interleaved)), self.spec.axes, self.spec.mrope_stride, self.spec.keys_min_blocks, self.spec.rocm))),
    unproven,
)]
struct FastQsaKeysInc {
    spec: QsaKeySpec,
    rows: usize,
    rows_ext: Extent,
    bk_bf16: bool,
    q_bf16: bool,
    all_picks: usize,
}

fn qkeys_inc_emits(k: &FastQsaKeysInc, form: &dyn Stored) -> bool {
    form.name() == if k.all_picks > 0 { "u32" } else { "f32" }
}

fn qkeys_inc_accepts(k: &FastQsaKeysInc, input: usize, form: &dyn Stored) -> bool {
    let q_slot = 5 + usize::from(k.spec.mrope.is_some());
    match input {
        0 => form.name() == k.spec.k_form.name(),
        1 => io_match(k.spec.kn_bf16, form),
        2 | 3 => form.name() == "u32",
        4 => io_match(k.bk_bf16, form),
        5 if k.spec.mrope.is_some() => form.name() == "u32",
        i if k.all_picks > 0 && i == q_slot => io_match(k.q_bf16, form),
        _ => false,
    }
}

fn qkeys_inc_load(k: &FastQsaKeysInc, _: usize) -> Option<Load> {
    let mut load = k.spec.key_load(k.rows, if k.bk_bf16 { 2 } else { 4 })?;
    load.written += (k.rows * k.all_picks * 4) as f64;
    Some(load)
}

fn qkeys_inc_launches(k: &FastQsaKeysInc, step: &Step) -> Vec<Launch> {
    let table = step
        .kept_for(k.spec.kept, true)
        .unwrap_or_else(|| step.read(0));
    let (k_host, bk_host) = if k.spec.kept.page().is_some() {
        (Arg::KeptHost(step.reads[0]), Arg::KeptHost(step.reads[4]))
    } else {
        (step.read(0), step.read(4))
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        table,
        k_host,
        bk_host,
    ];
    k.spec.append_tail(&mut args, k.rows_ext);
    args.push(Arg::count(usize::from(k.bk_bf16)));
    k.spec.append_mrope(&mut args, step, 5);
    args.push(step.out());
    args.push(Arg::count(k.all_picks));
    let shape = Shape::Grid {
        across: k.rows.max(1),
        down: 1,
        threads: 128,
    };
    vec![Launch { args, shape }]
}

/// CUDA tiled QSA scorer, radix top-k, and token expander.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_qsa_batch",
    sizes = [self.rows, self.max_blocks, self.heads, self.dim],
    work = if self.max_blocks <= self.block_topk {
        self.rows * self.picks
    } else {
        self.rows * self.max_blocks * self.heads * self.dim
    },
    accepts = qbatch_accepts,
    emits = qbatch_emits,
    needs = qbatch_needs(self),
    order = Order::PerConfig,
    source = qbatch_source(self),
    launches = qbatch_launches,
    load = qbatch_load,
    load_key = tessera_lower::load_key(((self.seqs, self.rows, self.queries, self.max_blocks, self.heads, self.dim, self.context, self.rocm), (self.picks, self.block_topk, self.compress, self.batch, self.ragged, self.q_bf16, self.bk_bf16, self.tc_bf16), (self.min_blocks, self.fast_topk, self.cached, self.kept.name(), self.score_off))),
    unproven,
)]
struct FastQsaBatch {
    batch: usize,
    min_blocks: Option<usize>,
    fast_topk: bool,
    seqs: usize,
    rows: usize,
    rows_ext: Extent,
    queries: usize,
    max_blocks: usize,
    heads: usize,
    dim: usize,
    picks: usize,
    block_topk: usize,
    compress: usize,
    context: usize,
    kept: &'static dyn Layout,
    ragged: bool,
    q_bf16: bool,
    bk_bf16: bool,
    tc_bf16: bool,
    cached: bool,
    score_off: usize,
    rocm: bool,
}

fn qbatch_source(k: &FastQsaBatch) -> Source {
    let (entry, key) = if k.tc_bf16 {
        ("tessera_qsa_batch_tc_v2", "QSA_TC_MIN_BLOCKS")
    } else {
        ("tessera_qsa_batch_v2", "QSA_BATCH_MIN_BLOCKS")
    };
    let mut defs: Vec<(&'static str, usize)> = Vec::new();
    if let Some(v) = k.min_blocks {
        defs.push((key, v));
    }
    if !k.fast_topk {
        defs.push(("QSA_FAST_TOPK", 0));
    }
    qsa_source_defs(k.rocm, entry, defs)
}

fn qbatch_needs(k: &FastQsaBatch) -> Needs {
    Needs {
        fp16_tile: k.tc_bf16,
        ..needs(
            if k.rocm { Backend::Rocm } else { Backend::Cuda },
            QSA_BATCH_SMEM,
            256,
        )
    }
}

fn qbatch_emits(_: &FastQsaBatch, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn qbatch_accepts(k: &FastQsaBatch, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.q_bf16, form),
        1 => io_match(k.bk_bf16, form),
        2 | 3 if !k.ragged => true,
        2 | 3 => form.name() == "u32",
        4 | 5 if k.cached => form.name() == "f32",
        _ => false,
    }
}

fn qbatch_load(k: &FastQsaBatch, _: usize) -> Option<Load> {
    if k.max_blocks <= k.block_topk {
        let pos_bytes = if k.ragged { (k.rows * 4) as f64 } else { 0.0 };
        return Some(Load {
            threads: k.rows.max(1) * 256,
            group: 256,
            trips: k.picks.div_ceil(256).max(1) as f64,
            reads: vec![pos_bytes],
            written: (k.rows * k.picks * 4) as f64,
            flight: 256.0,
            ..Load::default()
        });
    }
    let bx = k.max_blocks.div_ceil(64).max(1);
    let row_tile = if k.tc_bf16 { 16 } else { 32 };
    let by = k.rows.div_ceil(row_tile).max(1);
    let q_elem = if k.q_bf16 { 2 } else { 4 };
    let bk_elem = if k.bk_bf16 { 2 } else { 4 };
    let q_bytes = (k.rows * k.heads * k.dim * q_elem) as f64;
    let bk_bytes = (k.max_blocks * k.dim * bk_elem) as f64;
    let k_step = if k.tc_bf16 { 32 } else { 16 };
    let threads = bx * by * 256;
    let trips = (k.dim.div_ceil(k_step) * k.heads.div_ceil(4)).max(1) as f64;
    let ops = (k.rows * k.max_blocks * k.heads * k.dim * 2) as f64 / (threads as f64 * trips);
    let mut load = Load {
        threads,
        group: 256,
        trips,
        reads: vec![q_bytes, bk_bytes],
        written: (k.rows * k.picks * 4) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    if k.tc_bf16 {
        load.trip.bf16_flops = ops;
        load.trip.fresh = 1.0;
    } else {
        load.trip.float = ops * 0.5;
    }
    Some(load)
}

fn qbatch_launches(k: &FastQsaBatch, step: &Step) -> Vec<Launch> {
    let score_bx = k.max_blocks.div_ceil(64).max(1);
    let row_tile = if k.tc_bf16 { 16 } else { 32 };
    let scores = if k.cached { step.read(4) } else { step.read(1) };
    let table = if k.cached {
        step.kept_for(k.kept, true).unwrap_or_else(|| step.read(1))
    } else {
        step.read(1)
    };
    let bk_host = if k.cached && k.kept.page().is_some() {
        Arg::KeptHost(step.reads[1])
    } else {
        step.read(1)
    };
    let mk_args = |mode: usize, m0: usize, nm: usize| {
        let mut args = vec![
            step.read(0),
            step.read(1),
            scores.clone(),
            step.read(2),
            step.read(3),
            step.out(),
            table.clone(),
            bk_host.clone(),
            Arg::count(mode),
            Arg::count(m0),
            Arg::count(nm),
            Arg::size(k.rows_ext),
        ];
        let counts = [
            k.seqs,
            k.queries,
            k.max_blocks,
            k.heads,
            k.dim,
            k.picks,
            k.block_topk,
            k.compress,
            usize::from(k.ragged),
            usize::from(k.q_bf16),
            usize::from(k.bk_bf16),
            usize::from(k.cached),
            k.context,
            page_shift(k.kept),
        ];
        args.extend(counts.into_iter().map(Arg::count));
        args.push(Arg::value(&(k.score_off as u64)));
        args
    };
    if k.max_blocks <= k.block_topk {
        return vec![Launch {
            args: mk_args(1, 0, k.rows),
            shape: Shape::Grid {
                across: k.rows.max(1),
                down: 1,
                threads: 256,
            },
        }];
    }
    let mut out = Vec::new();
    let mut m0 = 0usize;
    while m0 < k.rows {
        let nm = (k.rows - m0).min(k.batch);
        out.push(Launch {
            args: mk_args(0, m0, nm),
            shape: Shape::Grid {
                across: score_bx,
                down: nm.div_ceil(row_tile).max(1),
                threads: 256,
            },
        });
        out.push(Launch {
            args: mk_args(1, m0, nm),
            shape: Shape::Grid {
                across: nm,
                down: 1,
                threads: 256,
            },
        });
        m0 += nm;
    }
    out
}

struct MropeSpec {
    node: T,
    axes: usize,
    stride: usize,
}

fn parse_mrope(
    tree: &Tree,
    op: Qsa,
    args: &[T],
    seqs: usize,
    most: usize,
    span: &KeptSpan,
) -> Option<Result<Option<MropeSpec>, String>> {
    let Some(mr) = op.mrope else {
        return Some(Ok(None));
    };
    let idx = op.mrope_arg()?;
    let mr_node = *args.get(idx)?;
    let sec_sum = (mr.sections[0] as usize)
        .checked_add(mr.sections[1] as usize)?
        .checked_add(mr.sections[2] as usize)?;
    if sec_sum.checked_mul(2)? != op.rotary as usize {
        return Some(Err(format!(
            "qsa mrope sections {:?} do not match rotary {}",
            mr.sections, op.rotary
        )));
    }
    let mr_info = tree.node(mr_node);
    if mr_info.form.name() != "u32" {
        return Some(Err(format!(
            "qsa mrope form {} (requires u32)",
            mr_info.form.name()
        )));
    }
    let &[m_seqs, m_most, axes] = &mr_info.shape[..] else {
        return None;
    };
    let need_axes = if mr.sections[2] > 0 {
        3
    } else if mr.sections[1] > 0 {
        2
    } else {
        1
    };
    if m_seqs != seqs || m_most < span.keys.most() || axes < need_axes {
        return None;
    }
    let k_raw_ctx = if op.ragged
        && let Term::Op(Op::Append(ki)) = &tree.node(args[1]).term
    {
        tree.kept_layout(*ki)?.2
    } else {
        most
    };
    let stride = match &mr_info.term {
        Term::Op(Op::Append(mi)) => {
            let (_, ml, mc) = tree.kept_layout(*mi)?;
            if ml.name() != span.kept.name() || mc != k_raw_ctx || tree.is_sparse_kept(*mi) {
                return Some(Err("qsa mrope kept layout does not match keys".into()));
            }
            0
        }
        _ => m_most,
    };
    Some(Ok(Some(MropeSpec {
        node: mr_node,
        axes,
        stride,
    })))
}

fn fits_u32(v: usize) -> bool {
    u32::try_from(v).is_ok()
}

/// Lowers `Op::Qsa` to CUDA key, score, and top-k kernels.
pub(crate) fn qsa_mode_drafts(
    tree: &Tree,
    at: T,
    tc_bf16: bool,
) -> Option<Result<Vec<Draft>, String>> {
    check_qsa_mode(tree, at, false, tc_bf16)
}

/// Lowers `Op::Qsa` to CUDA or ROCm kernels.
fn check_qsa_mode(
    tree: &Tree,
    at: T,
    rocm: bool,
    tc_bf16: bool,
) -> Option<Result<Vec<Draft>, String>> {
    if tc_bf16 && tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    let (q, k, kn) = (node.args[0], node.args[1], node.args[2]);
    let &[seqs, most, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let span = parse_span(tree, op.ragged, &node.args, seqs, most, None, false)?;
    let compress = op.compress as usize;
    let budget = op.budget as usize;
    let rotary = op.rotary as usize;
    if compress == 0 || dim == 0 || span.heads == 0 || rotary > dim || !rotary.is_multiple_of(2) {
        return None;
    }
    let block_topk = budget / compress;
    let max_blocks = span.keys.most() / compress;
    if span.rows == 0 || block_topk == 0 {
        return None;
    }
    let all_blocks = max_blocks <= block_topk;
    let direct_k = matches!(&tree.node(k).term, Term::Op(Op::Append(_)))
        && tree.node(k).args[1] == span.slots
        && tree.node(k).args[2] == span.positions
        && matches!(&tree.node(kn).term, Term::Leaf(Home::Weight(_)));
    let raw_context = if op.ragged
        && let Term::Op(Op::Append(ki)) = &tree.node(k).term
    {
        tree.kept_layout(*ki)?.2
    } else {
        most
    };
    let can_cache = op.block_cache.filter(|&bk| {
        direct_k
            && dim.is_multiple_of(compress)
            && tree
                .kept_layout(bk)
                .is_some_and(|(_, l, c)| l.name() == span.kept.name() && c == raw_context)
            && span
                .kept
                .page()
                .is_none_or(|p| p >= compress && p.is_multiple_of(compress))
    });
    let cached_bk =
        can_cache.filter(|_| dim <= QSA_KEY_DIM_MAX && span.kept.run(raw_context) >= compress);
    if cached_bk.is_none() && (can_cache.is_some() || all_blocks) {
        return None;
    }
    if !all_blocks && block_topk > QSA_MAX_TOPK {
        return Some(Err(format!(
            "qsa block_topk {block_topk} exceeds CUDA limit {QSA_MAX_TOPK}"
        )));
    }
    if op.mrope.is_none() && rotary > 0 && max_blocks > 0 {
        if op.theta <= 0.0 || !op.theta.is_finite() {
            return Some(Err(format!(
                "qsa theta {} must be positive finite",
                op.theta
            )));
        }
        let max_pos = ((max_blocks - 1) * compress) as f64;
        let max_freq = if op.theta < 1.0 {
            (op.theta as f64).powf(-((rotary - 2) as f64) / (rotary as f64))
        } else {
            1.0
        };
        let max_ang = max_pos * max_freq;
        if !max_ang.is_finite() || max_ang > QSA_MAX_ROPE_ANGLE {
            return Some(Err(format!(
                "qsa rope angle {max_ang:.3e} exceeds max {QSA_MAX_ROPE_ANGLE:.0}"
            )));
        }
    }
    let mrope = match parse_mrope(tree, op, &node.args, seqs, most, &span)? {
        Ok(m) => m,
        Err(e) => return Some(Err(e)),
    };
    if !plain_io(tree.node(q).form) || !plain_io(tree.node(kn).form) {
        return Some(Err("qsa query and norm require f32 or bf16".into()));
    }
    let k_form = tree.node(k).form;
    if k_fmt_code(k_form).is_none() {
        return Some(Err(format!(
            "qsa key form {} (supports fp8, bf16, f32)",
            k_form.name()
        )));
    }
    let picks = budget.checked_add(compress)?.checked_sub(1)?;
    let target = tessera_lower::plan_target(tree, span.rows);
    let (score_batch, keys_min_blocks, min_blocks, fast_topk) = if rocm {
        let rt = RocmTune::at(&tree.knobs, target);
        (
            rt.score_batch(),
            rt.keys_waves_per_eu().map(|v| v as u32),
            rt.waves_per_eu(),
            true,
        )
    } else {
        let tune = Tune::at(&tree.knobs, target);
        let mb = if tc_bf16 {
            tune.tc_min_blocks()
        } else {
            tune.min_blocks()
        };
        (
            tune.score_batch(),
            tune.keys_min_blocks().map(|v| v as u32),
            mb,
            tune.fast_topk() != 0,
        )
    };
    let batch = span.rows.clamp(1, score_batch);
    if ![
        seqs,
        span.rows,
        span.queries,
        max_blocks,
        span.heads,
        dim,
        compress,
        rotary,
        span.context,
        picks,
        block_topk,
        batch,
    ]
    .into_iter()
    .all(fits_u32)
        || !max_blocks.checked_mul(compress).is_some_and(fits_u32)
    {
        return None;
    }
    let scores_len = if all_blocks {
        1
    } else {
        batch.checked_mul(max_blocks)?
    };
    let out_len = span.rows.checked_mul(picks)?;
    let q_bf16 = tree.node(q).form.name() == "bf16";
    let kn_bf16 = tree.node(kn).form.name() == "bf16";
    let (axes, mrope_stride) = match mrope {
        Some(ref mr) => (mr.axes, mr.stride),
        None => (0, 0),
    };
    let rows_ext = if op.ragged {
        tree.node(q).extents[0]
    } else {
        Extent::Fixed(span.rows)
    };
    let mk_batch = |bk_bf16, cached, score_off| FastQsaBatch {
        batch,
        min_blocks,
        fast_topk,
        seqs,
        rows: span.rows,
        rows_ext,
        queries: span.queries,
        max_blocks,
        heads: span.heads,
        dim,
        picks,
        block_topk,
        compress,
        context: span.context,
        kept: span.kept,
        ragged: op.ragged,
        q_bf16,
        bk_bf16,
        tc_bf16,
        cached,
        score_off,
        rocm,
    };
    let spec = QsaKeySpec {
        seqs,
        max_blocks,
        context: span.context,
        dim,
        compress,
        rotary,
        theta: op.theta,
        eps: op.eps,
        kept: span.kept,
        k_form,
        kn_bf16,
        mrope: op.mrope,
        axes,
        mrope_stride,
        keys_min_blocks,
        rocm,
    };
    if let Some(bk) = cached_bk {
        let bk_bf16 = k_form.name() != "f32";
        let mut inc_reads = vec![
            Read::Node(k),
            Read::Node(kn),
            Read::Node(span.slots),
            Read::Node(span.positions),
            Read::Kept(bk),
        ];
        if let Some(mr) = mrope {
            inc_reads.push(Read::Node(mr.node));
        }
        if all_blocks {
            inc_reads.push(Read::Node(q));
            let d0 = Draft::new(
                FastQsaKeysInc {
                    spec,
                    rows: span.rows,
                    rows_ext,
                    bk_bf16,
                    q_bf16,
                    all_picks: picks,
                },
                inc_reads,
                out_len,
            );
            return Some(Ok(vec![d0]));
        }
        let d0 = Draft::new(
            FastQsaKeysInc {
                spec,
                rows: span.rows,
                rows_ext,
                bk_bf16,
                q_bf16,
                all_picks: 0,
            },
            inc_reads,
            scores_len,
        );
        let d1 = Draft::new(
            mk_batch(bk_bf16, true, 0),
            [
                Read::Node(q),
                Read::Kept(bk),
                Read::Node(span.slots),
                Read::Node(span.positions),
                Read::Draft(0),
            ],
            out_len,
        );
        return Some(Ok(vec![d0, d1]));
    }
    let bk_len = seqs.checked_mul(max_blocks)?.checked_mul(dim)?;
    let scratch_len = bk_len.checked_add(scores_len)?;
    let mut key_reads = vec![Read::Node(k), Read::Node(kn)];
    if let Some(mr) = mrope {
        key_reads.push(Read::Node(mr.node));
    }
    let d0 = Draft::new(
        FastQsaKeys {
            spec,
            keys: span.keys,
        },
        key_reads,
        scratch_len,
    );
    let d1 = Draft::new(
        mk_batch(false, false, bk_len),
        [
            Read::Node(q),
            Read::Draft(0),
            Read::Node(span.slots),
            Read::Node(span.positions),
        ],
        out_len,
    );
    Some(Ok(vec![d0, d1]))
}

fn check_qsa(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    if tree.qsa_cert_active(at) {
        return None;
    }
    let mut out = match qsa_mode_drafts(tree, at, false)? {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
    };
    if let Some(Ok(tc)) = qsa_mode_drafts(tree, at, true) {
        let mut both: Vec<Draft> = tc.into_iter().map(|d| d.choice(0)).collect();
        both.extend(out.into_iter().map(|d| d.choice(1)));
        out = both;
    }
    Some(Ok(out))
}

fn check_qsa_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_qsa_mode(tree, at, true, false)
}

cuda_rule!("fast_qsa", check = check_qsa);
rocm_rule!("rocm_fast_qsa", check = check_qsa_rocm);
