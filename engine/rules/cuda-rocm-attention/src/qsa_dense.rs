//! Dense causal D=256 FlashAttention for QSA `ctx <= picks`.

use crate::decode::{kept_mode, kv_kept_layout};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{DimName, Mask, Op, Order};
use tessera_lower::form::{F32_FORM, Load as Stored, kv_read};
use tessera_lower::kept::{self, Layout};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, ByBackend, Compute, Draft, Extent, GUESS, Keeping, Kernel, Launch, Load, Needs, Read,
    Shape, Source, Step, T, Term, Tree, load_key,
};

const QSA_DENSE_WIDTH: usize = 256;
const QSA_DENSE_QBLK: usize = 128;
const QSA_DENSE_BK: usize = 32;
const QSA_DENSE_THREADS: usize = 256;
const QSA_DENSE_SMEM: usize = 67_744;
const QSA_DENSE_MX8_SMEM: usize = 34_976;

tessera_device::device_module!(pub cuda_qsa_dense_source = Cuda("qsa_dense.cu", include_str!("qsa_dense.cu")));

tessera_kernel_registry::knob_table! {
    kernel "fast_qsa_dense_attend";
    min_rows = 16, knob 1..=256;
    min_slot_rows = 2, knob 0..=64;
    g_pack, knob 1..=16, unset;
    mx8 = 1, knob 0..=1;
    tight_mx8_smem = 1, knob 0..=1;
}

fn qsa_dense_entry(kv: &str, x_bf16: bool, y_bf16: bool) -> Option<&'static str> {
    match kv {
        "fp8" => xy_entry!(prefix "tessera_qsa_dense_256_fp8", x_bf16, y_bf16),
        "bf16" => xy_entry!(prefix "tessera_qsa_dense_256_bf16", x_bf16, y_bf16),
        "f32" => xy_entry!(prefix "tessera_qsa_dense_256_f32", x_bf16, y_bf16),
        "nvfp4_g16" => xy_entry!(prefix "tessera_qsa_dense_256_nvfp4", x_bf16, y_bf16),
        _ => None,
    }
}

fn plain_io(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "bf16")
}

fn pick_g_pack(g: usize, rows: usize, override_pack: Option<usize>) -> usize {
    if let Some(p) = override_pack
        && p > 0
        && g.is_multiple_of(p)
        && QSA_DENSE_QBLK.is_multiple_of(p)
    {
        return p;
    }
    let packs: &[usize] = if rows <= 64 {
        &[16, 8, 4, 2, 1]
    } else {
        &[8, 4, 2, 1]
    };
    packs
        .iter()
        .copied()
        .find(|&p| g.is_multiple_of(p) && QSA_DENSE_QBLK.is_multiple_of(p))
        .unwrap_or(1)
}

/// Dense causal D=256 FlashAttention for QSA `ctx <= picks`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_qsa_dense_attend",
    sizes = [self.rows.most(), self.keys.most(), self.heads, self.kv_heads, self.g_pack],
    work = self.rows.most() * self.heads * self.seen() * QSA_DENSE_WIDTH,
    guess = GUESS * 0.25,
    accepts = qsa_dense_accepts,
    emits = qsa_dense_emits,
    needs = qsa_dense_needs(self),
    order = Order::PerConfig,
    source = qsa_dense_source(self),
    launches = qsa_dense_launches,
    load = qsa_dense_load,
    load_key = load_key((
        (self.rows, self.queries, self.keys, self.heads, self.kv_heads),
        (self.kept.name(), self.kept_mode, self.kept_param, self.page_shift, self.is_index),
        (self.g_pack, self.window, self.ragged, self.sink_mode, self.scale.to_bits()),
        (self.x_bf16, self.y_bf16, self.mx8, self.dyn_smem, self.kv_form.name(), self.entry),
    )),
)]
struct FastQsaDense {
    rows: Extent,
    queries: usize,
    keys: Extent,
    heads: usize,
    kv_heads: usize,
    kept: &'static dyn Layout,
    kept_mode: usize,
    kept_param: usize,
    page_shift: usize,
    is_index: bool,
    g_pack: usize,
    window: usize,
    ragged: bool,
    sink_mode: usize,
    scale: f32,
    x_bf16: bool,
    y_bf16: bool,
    mx8: bool,
    dyn_smem: usize,
    kv_form: &'static dyn Stored,
    entry: &'static str,
}

impl FastQsaDense {
    fn seen(&self) -> usize {
        let most = self.keys.most();
        let eff = if self.window > 0 {
            most.min(self.window)
        } else {
            most
        };
        eff.max(1)
    }

    fn t_blk(&self) -> usize {
        QSA_DENSE_QBLK / self.g_pack
    }

    fn g_groups(&self) -> usize {
        (self.heads / self.kv_heads) / self.g_pack
    }
}

fn qsa_dense_accepts(k: &FastQsaDense, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => crate::io_form(k.x_bf16, form),
        1 | 2 => form.name() == k.kv_form.name(),
        3 | 4 => !k.ragged || form.name() == "u32",
        5 => k.sink_mode == 0 || form.name() == F32_FORM.name(),
        6 | 7 => true,
        _ => false,
    }
}

fn qsa_dense_emits(k: &FastQsaDense, form: &dyn Stored) -> bool {
    crate::io_form(k.y_bf16, form)
}

fn qsa_dense_needs(k: &FastQsaDense) -> Needs {
    Needs {
        dynamic_shared: k.dyn_smem,
        fp16_tile: true,
        ..needs(Backend::Cuda, 0, QSA_DENSE_THREADS)
    }
}

fn qsa_dense_source(k: &FastQsaDense) -> Source {
    let mut defs = io_defs(None, k.x_bf16, k.y_bf16, false);
    defs.push(("QSA_DENSE_MX8", usize::from(k.mx8)));
    let text = tessera_device::cuda_prefixed(cuda_qsa_dense_source(), defs);
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry: k.entry,
    }
}

fn qsa_dense_load(k: &FastQsaDense, len: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let t_blocks = rows.div_ceil(k.t_blk());
    let g_groups = k.g_groups();
    let groups = t_blocks * k.kv_heads * g_groups;
    let avg_keys = if k.window > 0 && k.window < k.keys.most() {
        k.window
    } else {
        k.seen().div_ceil(2)
    };
    let q_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * len) as f64;
    let kv_bytes =
        (k.kv_form.bytes(avg_keys * k.kv_heads * QSA_DENSE_WIDTH) * t_blocks * g_groups) as f64;
    let mut load = Load {
        threads: groups * QSA_DENSE_THREADS,
        group: QSA_DENSE_THREADS,
        trips: avg_keys.div_ceil(QSA_DENSE_BK) as f64,
        reads: vec![q_bytes, kv_bytes, kv_bytes],
        written: (y_elem * len) as f64,
        flight: 1024.0,
        group_bytes: k.dyn_smem as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.bf16_flops =
        (4 * QSA_DENSE_QBLK * QSA_DENSE_BK * QSA_DENSE_WIDTH) as f64 / QSA_DENSE_THREADS as f64;
    if k.kv_form.name() == "fp8" {
        load.trip.e4m3 = (2 * QSA_DENSE_BK * QSA_DENSE_WIDTH / QSA_DENSE_THREADS) as f64;
    }
    Some(load)
}

fn qsa_dense_launches(k: &FastQsaDense, step: &Step) -> Vec<Launch> {
    let page_table = step
        .kept_for(k.kept, k.is_index)
        .unwrap_or_else(|| step.read(0));
    let mut args: Vec<Arg> = (0..6).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        page_table,
        Arg::KeptHost(step.reads[1]),
        Arg::KeptHost(step.reads[2]),
        Arg::value(&k.scale),
        Arg::size(k.rows),
        Arg::count(k.queries),
        Arg::size(k.keys),
        Arg::count(k.heads),
        Arg::count(k.kv_heads),
        Arg::count(k.g_pack),
        Arg::count(k.window),
        Arg::count(usize::from(k.ragged)),
        Arg::count(k.sink_mode),
        Arg::count(k.kept_mode),
        Arg::count(k.kept_param),
        Arg::count(k.page_shift),
    ]);
    let shape = Shape::Grid {
        across: k.kv_heads * k.g_groups(),
        down: k.rows.most().div_ceil(k.t_blk()),
        threads: QSA_DENSE_THREADS,
    };
    vec![Launch { args, shape }]
}

/// Lowers QSA `Op::Attend` (`D=256`, `ctx <= picks`) to dense causal FlashAttention.
fn check_qsa_dense(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.picked || a.rel_bias || a.tree || a.slot_bias {
        return None;
    }
    let ids = node.args[a.ids_arg()?];
    let qsa_node = tree.node(ids);
    let Term::Op(Op::Qsa(qsa_op)) = qsa_node.term else {
        return None;
    };
    if a.ragged != qsa_op.ragged {
        return None;
    }
    let window = match a.mask {
        Mask::Causal => 0usize,
        Mask::Back(back) => (back as usize).checked_add(1)?,
        _ => return None,
    };
    let (q, k, v) = (node.args[0], node.args[1], node.args[2]);
    let &[seqs, most, kv_heads, QSA_DENSE_WIDTH] = &tree.node(k).shape[..] else {
        return None;
    };
    if kv_heads == 0 || tree.node(v).shape.last() != Some(&QSA_DENSE_WIDTH) {
        return None;
    }
    let &[qsa_seqs, qsa_most, _] = &tree.node(qsa_node.args[1]).shape[..] else {
        return None;
    };
    let (rows_ext, queries, heads, keys_ext, kept, context, is_index, slots, positions) =
        if a.ragged {
            let &[_, heads, QSA_DENSE_WIDTH] = &tree.node(q).shape[..] else {
                return None;
            };
            let (sl, po) = (node.args[3], node.args[4]);
            if qsa_node.args.len() < 5 || qsa_node.args[3] != sl || qsa_node.args[4] != po {
                return None;
            }
            if qsa_seqs < seqs {
                return None;
            }
            let (kept, context, is_index) = match kv_kept_layout(tree, k, v, most, true) {
                Ok(ok) => ok,
                Err(e) => return Some(Err(e)),
            };
            (
                tree.node(q).extents[0],
                1usize,
                heads,
                tree.node(k).extents[1],
                kept,
                context,
                is_index,
                sl,
                po,
            )
        } else {
            let &[q_seqs, queries, heads, QSA_DENSE_WIDTH] = &tree.node(q).shape[..] else {
                return None;
            };
            // Non-ragged QSA assumes zero past, so queries equal keys.
            if q_seqs != seqs || queries != most || qsa_seqs != seqs || qsa_most != most {
                return None;
            }
            let keys_ext = tree.node(k).extents[1];
            if keys_ext.runtime()
                || tree.node(q).extents[1].runtime()
                || tree.kept.run(keys_ext.most()) < keys_ext.most()
            {
                return None;
            }
            let rows_n = seqs.checked_mul(queries)?;
            (
                Extent::Fixed(rows_n),
                queries,
                heads,
                Extent::Fixed(most),
                kept::DENSE,
                most,
                true,
                q,
                q,
            )
        };
    if heads == 0 || !heads.is_multiple_of(kv_heads) {
        return None;
    }
    let compress = qsa_op.compress as usize;
    let budget = qsa_op.budget as usize;
    let picks = *qsa_node.shape.last()?;
    if compress == 0 || picks == 0 {
        return None;
    }
    let block_topk = budget / compress;
    let att_keys_most = keys_ext.most();
    if block_topk == 0
        || att_keys_most == 0
        || att_keys_most > qsa_most
        || att_keys_most > picks
        || att_keys_most / compress > block_topk
        || qsa_most / compress > block_topk
    {
        return None;
    }
    if tree.compute_at(at) != Compute::Bf16 {
        return Some(Err("cuda qsa dense requires bf16 compute".into()));
    }
    let rows_n = rows_ext.most();
    if rows_n == 0 {
        return None;
    }
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(rows_n as u64),
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    let min_rows = tune.min_rows();
    if rows_n < min_rows {
        return Some(Err(format!("rows {rows_n} below min_rows {min_rows}")));
    }
    let min_slot_rows = tune.min_slot_rows();
    if a.ragged
        && tree.keeping() != Keeping::Peeks
        && seqs > 1
        && rows_n < seqs.saturating_mul(min_slot_rows)
    {
        return Some(Err(format!(
            "ragged rows {rows_n} below seqs {seqs} * min_slot_rows {min_slot_rows}"
        )));
    }
    let (q_form, y_form) = (tree.node(q).form, node.form);
    if !plain_io(q_form) || !plain_io(y_form) {
        return Some(Err("qsa dense query and output require f32 or bf16".into()));
    }
    let kv_form = kv_read(tree.node(k).form);
    let vf = kv_read(tree.node(v).form).name();
    if vf != kv_form.name() {
        return Some(Err(format!(
            "key form {} and value form {vf} differ",
            kv_form.name()
        )));
    }
    let (x_bf16, y_bf16) = (q_form.name() == "bf16", y_form.name() == "bf16");
    let Some(entry) = qsa_dense_entry(kv_form.name(), x_bf16, y_bf16) else {
        return Some(Err(format!(
            "qsa dense kv form {} (supports fp8, bf16, f32)",
            kv_form.name()
        )));
    };
    let Some((mode, kept_param, page_shift, _)) = kept_mode(kept, context) else {
        return Some(Err(format!("unsupported kept layout {}", kept.name())));
    };
    if mode == 2 && kept.page().is_some_and(|p| p < 16) {
        return Some(Err(format!("unsupported page size {}", kept.name())));
    }
    let (sinks, sink_mode) = match a.sinks_arg() {
        Some(si) => {
            let s = node.args[si];
            if tree.node(s).form.name() != F32_FORM.name() {
                return Some(Err("qsa dense sinks require f32".into()));
            }
            let mode = 1 + usize::from(tree.node(s).shape.len() > 1);
            (s, mode)
        }
        None => (q, 0usize),
    };
    let g = heads / kv_heads;
    let g_pack = pick_g_pack(g, rows_n, tune.g_pack());
    let t_blk = QSA_DENSE_QBLK / g_pack;
    let g_groups = g / g_pack;
    let t_blocks = rows_n.div_ceil(t_blk);
    let Some(grid_y) = kv_heads.checked_mul(g_groups) else {
        return Some(Err("qsa dense grid y overflow".into()));
    };
    let Some(out_len) = rows_n
        .checked_mul(heads)
        .and_then(|n| n.checked_mul(QSA_DENSE_WIDTH))
    else {
        return Some(Err("qsa dense output length overflow".into()));
    };
    let u32_max = u32::MAX as usize;
    let fits_u32 = rows_n <= u32_max
        && queries <= u32_max
        && att_keys_most <= u32_max
        && heads <= u32_max
        && kv_heads <= u32_max
        && window <= u32_max
        && kept_param <= u32_max
        && t_blocks <= 65_535
        && grid_y <= u32_max;
    if !fits_u32 {
        return Some(Err("qsa dense geometry exceeds u32 launch bounds".into()));
    }
    let mx8 = tune.mx8() != 0;
    let use_mx8_smem = tune.tight_mx8_smem() != 0
        && mx8
        && kv_form.name() == "fp8"
        && crate::sm_number(&tree.chip).is_some_and(|v| v >= 120);
    let dyn_smem = if use_mx8_smem {
        QSA_DENSE_MX8_SMEM
    } else {
        QSA_DENSE_SMEM
    };
    let kernel = FastQsaDense {
        rows: rows_ext,
        queries,
        keys: keys_ext,
        heads,
        kv_heads,
        kept,
        kept_mode: mode,
        kept_param,
        page_shift,
        is_index,
        g_pack,
        window,
        ragged: a.ragged,
        sink_mode,
        scale: a.scale,
        x_bf16,
        y_bf16,
        mx8,
        dyn_smem,
        kv_form,
        entry,
    };
    // Absorb private uncached QSA while keeping appends live.
    let mut reads = vec![
        Read::Node(q),
        Read::Node(k),
        Read::Node(v),
        Read::Node(slots),
        Read::Node(positions),
        Read::Node(sinks),
    ];
    if qsa_op.block_cache.is_none()
        && !tree.root(ids)
        && tree.leaf(qsa_node.args[2])
        && qsa_op.mrope.is_none()
    {
        reads.push(Read::Node(qsa_node.args[0]));
        reads.push(Read::Node(qsa_node.args[1]));
    } else {
        reads.push(Read::Node(ids));
    }
    Some(Ok(vec![Draft::new(kernel, reads, out_len)]))
}

cuda_rule!("fast_qsa_dense_attend", check = check_qsa_dense);
