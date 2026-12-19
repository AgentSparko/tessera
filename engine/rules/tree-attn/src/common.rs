//! Shared pattern matchers and kept-layout helpers for tree-attention rules.

use tessera_graph::{DType, Mask, Op, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::kept::{DENSE, Layout};
use tessera_lower::module::Target;
use tessera_lower::{Arg, Draft, Extent, Kernel, Load, Ops, Read, Step, T, Term, Tree};

tessera_lower::knob_table! {
    kernel "cuda_tree_attn" as TreeAttnTune;
    mla_split_wave = 0, knob 0..=512;
    mla_split_wave = 192, chip "sm_121";
    mla16_split_wave = 0, knob 0..=256;
    mla16_split_wave = 96, chip "sm_121";
    mla32_split_wave = 0, knob 0..=256;
    mla32_split_wave = 48, chip "sm_121";
    mla64_split_wave = 0, knob 0..=256;
    mla64_split_wave = 48, chip "sm_121";
    gqa_split_wave = 0, knob 0..=1024;
    gqa_split_wave = 576, chip "sm_121";
    split_cap = 32, knob 1..=64;
    split_min_keys = 128, knob 16..=512;
    split_min_keys = 64, chip "sm_121";
    mla64_min_keys = 128, knob 16..=512;
    mla64_min_keys = 256, chip "sm_121";
    mla_min_blocks, knob 1..=6, unset;
    mla_min_blocks = 4, chip "sm_121";
    mla16_min_blocks, knob 1..=2, unset;
    mla16_min_blocks = 2, chip "sm_121";
    mla_mx8 = 1, knob 0..=1;
    gqa_min_blocks, knob 1..=12, unset;
    gqa_min_blocks = 12, chip "sm_121";
    gqa_tc = 1, knob 0..=1;
    gqa_mx8 = 1, knob 0..=1;
    gqa_tc_split_wave = 0, knob 0..=512;
    gqa_tc_split_wave = 96, chip "sm_121";
    gqa_tc_min_keys = 128, knob 16..=512;
    gqa_tc_min_keys = 256, chip "sm_121";
    gqa_tc_min_blocks, knob 1..=6, unset;
    gqa_tc_min_blocks = 2, chip "sm_121";
    fast_exp2 = 1, knob 0..=1;
    mla_bf16_kv_l1 = 0, knob 0..=1;
    mla_bf16_kv_l1 = 1, chip "sm_121";
}

pub(crate) fn tree_tune<'a>(tree: &'a Tree<'_>, rows: usize) -> TreeAttnTune<'a> {
    TreeAttnTune::at(
        &tree.knobs,
        Target {
            rows: rows as u64,
            chip: &tree.chip,
        },
    )
}

/// Largest split count staying within the same wave count.
pub(crate) fn wave_splits(
    groups: usize,
    keys_hint: usize,
    wave: usize,
    cap: usize,
    min_keys: usize,
) -> usize {
    if keys_hint <= min_keys {
        return 1;
    }
    let max_splits = (keys_hint / min_keys.max(1)).clamp(1, cap);
    let g = groups.max(1);
    let best_waves = g.div_ceil(wave);
    let mut best = 1usize;
    for s in 2..=max_splits {
        let total = g * s;
        if total > wave * best_waves {
            break;
        }
        if total.div_ceil(wave) == best_waves {
            best = s;
        }
    }
    best
}

pub(crate) const LOCAL: &[(&str, &str)] = &[("tree_common.cuh", include_str!("tree_common.cuh"))];
pub(crate) const RING_SHIFT: usize = 32;
pub(crate) const MAX_COMPACT_ROWS: usize = 64;

/// Shared descriptor for KV compaction kernels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompactSpec {
    pub rows: usize,
    pub seqs: usize,
    pub context: usize,
    pub row_bytes: usize,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub kept_form: &'static dyn Stored,
}

/// Matched KV compaction op and its input nodes.
pub(crate) struct CompactMatch {
    pub spec: CompactSpec,
    pub slots: T,
    pub src_pos: T,
    pub dst_pos: T,
    pub kept_idx: u32,
}

/// Shared descriptor for CUDA tree-attention kernels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttendSpec {
    pub rows: usize,
    pub heads: usize,
    pub k_dim: usize,
    pub out_dim: usize,
    pub keys: Extent,
    pub context: usize,
    pub picks: usize,
    pub from_list: bool,
    pub back_win: u32,
    pub splits: usize,
    pub scale: f32,
    pub sink_mode: usize,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub kv_form: &'static dyn Stored,
    pub q_bf16: bool,
    pub sink_bf16: bool,
    pub y_bf16: bool,
    pub entry: &'static str,
    pub min_blocks: Option<usize>,
}

impl AttendSpec {
    pub(crate) fn from_site(
        s: &TreeAttendSite,
        out_dim: usize,
        splits: usize,
        entry: &'static str,
        min_blocks: Option<usize>,
    ) -> Option<Self> {
        let (context, kept) = kept_stride(s.kept, s.context)?;
        Some(Self {
            rows: s.rows,
            heads: s.heads,
            k_dim: s.k_dim,
            out_dim,
            keys: s.keys,
            context,
            picks: s.picks,
            from_list: s.ids.is_some(),
            back_win: s.back_win,
            splits,
            scale: s.scale,
            sink_mode: s.sink_mode,
            kept,
            sparse: s.sparse,
            kv_form: s.k_form,
            q_bf16: form_bf16(s.q_form)?,
            sink_bf16: form_bf16(s.sink_form)?,
            y_bf16: form_bf16(s.out_form)?,
            entry,
            min_blocks,
        })
    }

    pub(crate) fn emits(&self, form: &dyn Stored) -> bool {
        if self.splits > 1 {
            form.name() == F32_FORM.name()
        } else {
            io_match(self.y_bf16, form)
        }
    }

    pub(crate) fn kv_rows(&self) -> usize {
        if self.from_list {
            self.picks
        } else {
            self.keys.most()
        }
    }

    pub(crate) fn out_bytes(&self) -> f64 {
        (if self.splits > 1 {
            4 * self.rows * self.heads * self.splits * (self.out_dim + 2)
        } else {
            (if self.y_bf16 { 2 } else { 4 }) * self.rows * self.heads * self.out_dim
        }) as f64
    }

    pub(crate) fn load(
        &self,
        groups: usize,
        group: usize,
        trips: f64,
        trip: Ops,
        kv_bytes: f64,
    ) -> Load {
        Load {
            threads: groups * self.splits * group,
            group,
            trips,
            trip,
            reads: vec![kv_bytes],
            written: self.out_bytes(),
            flight: 512.0,
            ..Load::default()
        }
    }

    pub(crate) fn load_key(&self, tag: usize) -> u64 {
        tessera_lower::load_key((
            (
                tag,
                self.rows,
                self.heads,
                self.k_dim,
                self.out_dim,
                self.keys,
            ),
            (
                self.context,
                self.picks,
                self.from_list,
                self.splits,
                self.kept.name(),
            ),
            (
                self.kv_form.name(),
                self.q_bf16,
                self.sink_bf16,
                self.y_bf16,
                self.min_blocks,
            ),
        ))
    }

    pub(crate) fn push_tail_args(&self, args: &mut Vec<Arg>, table: Arg) {
        args.extend([
            Arg::count(self.picks),
            Arg::count(usize::from(self.from_list)),
            Arg::count(self.back_win as usize),
            Arg::count(self.splits),
            table,
            Arg::count(page_shift(self.kept)),
            Arg::count(self.sink_mode),
            Arg::count(usize::from(self.q_bf16)),
            Arg::count(usize::from(self.sink_bf16)),
            Arg::count(usize::from(self.y_bf16)),
        ]);
    }
}

/// Shared input-form check for GPU KV compaction kernels.
pub(crate) fn compact_accepts(s: &CompactSpec, stage: u8, input: usize, form: &dyn Stored) -> bool {
    match (stage, input) {
        (0, 3) | (1, 2) | (2, 3) => form.name() == s.kept_form.name(),
        (2, 2) => form.name() == F32_FORM.name(),
        _ => !form.narrow(),
    }
}

/// Shared output-form check for GPU KV compaction kernels.
pub(crate) fn compact_emits(stage: u8, form: &dyn Stored) -> bool {
    if stage == 1 {
        form.name() == F32_FORM.name()
    } else {
        !form.narrow()
    }
}

/// Shared launch argument builder for GPU KV compaction kernels.
pub(crate) fn compact_args(s: &CompactSpec, step: &Step, stage: u8, with_host: bool) -> Vec<Arg> {
    let table = step
        .kept_for(s.kept, !s.sparse)
        .unwrap_or_else(|| step.read(0));
    let kept_slot = if stage == 1 { 2 } else { 3 };
    let mut args: Vec<Arg> = (0..=kept_slot).map(|i| step.read(i)).collect();
    if with_host {
        args.push(Arg::KeptHost(step.reads[kept_slot]));
    }
    args.extend([
        step.out(),
        Arg::count(s.rows),
        Arg::count(s.context),
        Arg::count(s.row_bytes),
        table,
        Arg::count(page_shift(s.kept)),
    ]);
    args
}

/// Matches a KV compaction node and extracts its descriptor.
pub(crate) fn match_compact(tree: &Tree, at: T, use_stride: bool) -> Option<CompactMatch> {
    let node = tree.node(at);
    let Term::Op(Op::Compact(idx)) = node.term else {
        return None;
    };
    let [slots, src_pos, dst_pos] = node.args[..] else {
        return None;
    };
    let rows = tree.elements(slots);
    if rows == 0 {
        return None;
    }
    let (_, raw_layout, raw_ctx) = tree.kept_layout(idx)?;
    let (context, kept) = if use_stride {
        kept_stride(raw_layout, raw_ctx)?
    } else {
        (raw_ctx, raw_layout)
    };
    let shape = tree.fixed_kept(idx)?;
    let seqs = *shape.first()?;
    let width: usize = shape[2..].iter().product();
    let kept_form = tree.kept_row_form(idx);
    let row_bytes = kept_form.bytes(width);
    if row_bytes == 0 {
        return None;
    }
    Some(CompactMatch {
        spec: CompactSpec {
            rows,
            seqs,
            context,
            row_bytes,
            kept,
            sparse: tree.is_sparse_kept(idx),
            kept_form,
        },
        slots,
        src_pos,
        dst_pos,
        kept_idx: idx,
    })
}

/// Builds 1-stage or 2-stage KV compaction drafts.
pub(crate) fn compact_drafts<K: Kernel + 'static>(
    m: CompactMatch,
    make: impl Fn(CompactSpec, u8) -> K,
) -> Vec<Draft> {
    let s = m.spec;
    if s.rows <= MAX_COMPACT_ROWS {
        let reads = [
            Read::Node(m.slots),
            Read::Node(m.src_pos),
            Read::Node(m.dst_pos),
            Read::Kept(m.kept_idx),
        ];
        return vec![Draft::new(make(s, 0), reads, s.rows)];
    }
    let scratch_f32 = (s.rows * s.row_bytes).div_ceil(4);
    vec![
        Draft::new(
            make(s, 1),
            [
                Read::Node(m.slots),
                Read::Node(m.src_pos),
                Read::Kept(m.kept_idx),
            ],
            scratch_f32,
        ),
        Draft::new(
            make(s, 2),
            [
                Read::Node(m.slots),
                Read::Node(m.dst_pos),
                Read::Draft(0),
                Read::Kept(m.kept_idx),
            ],
            s.rows,
        ),
    ]
}

/// Extracted ragged tree-attention site (with optional trailing MLA slice).
pub(crate) struct TreeAttendSite {
    pub q: T,
    pub k: T,
    pub v: T,
    pub slots: T,
    pub positions: T,
    pub ids: Option<T>,
    pub sinks: Option<T>,
    pub tree_meta: T,
    pub scale: f32,
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub out_dim: usize,
    pub seqs: usize,
    pub keys: Extent,
    pub picks: usize,
    pub back_win: u32,
    pub sink_mode: usize,
    pub context: usize,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub k_form: &'static dyn Stored,
    pub v_form: &'static dyn Stored,
    pub q_form: &'static dyn Stored,
    pub sink_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

/// Maps `f32`/`bf16` form to `Some(is_bf16)`.
pub(crate) fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

/// Checks if `form` matches the chosen `f32`/`bf16` mode.
pub(crate) fn io_match(is_bf16: bool, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(is_bf16)
}

/// Returns `(stride_context, layout)` for dense, ring, or paged kept caches.
pub(crate) fn kept_stride(
    layout: &'static dyn Layout,
    context: usize,
) -> Option<(usize, &'static dyn Layout)> {
    match layout.page() {
        Some(page) if page.is_power_of_two() && page >= 2 => Some((context.div_ceil(page), layout)),
        None if layout.name() == "dense" || layout.name() == "ring" => Some((context, layout)),
        _ => None,
    }
}

/// Encodes layout shift: `0` dense, `32` ring, else `log2(page)`.
pub(crate) fn page_shift(layout: &'static dyn Layout) -> usize {
    match layout.page() {
        Some(page) => page.trailing_zeros() as usize,
        None if layout.name() == "ring" => RING_SHIFT,
        None => 0,
    }
}

/// Heuristic split-K count balancing parallelism and reduction overhead.
pub(crate) fn split_count(rows: usize, heads: usize, keys_hint: usize, head_tile: usize) -> usize {
    if keys_hint <= 128 {
        return 1;
    }
    let blocks = rows * heads.div_ceil(head_tile);
    let target = 64usize;
    let raw = target.div_ceil(blocks.max(1));
    let max_splits = (keys_hint / 128).clamp(1, 32);
    raw.clamp(1, max_splits)
}

/// Grid x-blocks for grouped-query tiled tree attention.
pub(crate) fn gqa_tile_across(
    rows: usize,
    heads: usize,
    kv_heads: usize,
    from_list: bool,
    bm: usize,
) -> usize {
    let group = heads / kv_heads;
    if from_list {
        rows * kv_heads * group.div_ceil(bm)
    } else {
        kv_heads * (rows * group).div_ceil(bm)
    }
}

/// Estimated load for split-K attention partial reduction.
pub(crate) fn reduce_load(
    total_heads: usize,
    splits: usize,
    v_dim: usize,
    y_bf16: bool,
    threads: usize,
    flight: f64,
) -> Load {
    let elem = if y_bf16 { 2 } else { 4 };
    Load {
        threads: total_heads * threads,
        group: threads,
        trips: splits as f64,
        reads: vec![(4 * total_heads * splits * (v_dim + 2)) as f64],
        written: (elem * total_heads * v_dim) as f64,
        flight,
        ..Load::default()
    }
}

/// Matches tree `Op::Attend`, optionally fused with MLA slice.
pub(crate) fn match_tree_attend(tree: &Tree, at: T, allow_slice: bool) -> Option<TreeAttendSite> {
    let outer = tree.node(at);
    let (attend_t, out_dim_opt) = match (&outer.term, allow_slice) {
        (Term::Op(Op::View(View::Slice { axis: 2, start, .. })), true)
            if !tree.root(outer.args[0])
                && matches!(start, tessera_graph::DimExpr::Const(0))
                && matches!(tree.node(outer.args[0]).term, Term::Op(Op::Attend(_))) =>
        {
            let inner = outer.args[0];
            let sliced = *outer.shape.last()?;
            (inner, Some(sliced))
        }
        _ => (at, None),
    };
    let node = tree.node(attend_t);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.tree || !a.ragged || !a.mask.causal() || a.rel_bias || a.slot_bias {
        return None;
    }
    let (q, k, v, slots, positions) = (
        node.args[0],
        node.args[1],
        node.args[2],
        node.args[3],
        node.args[4],
    );
    let ids = a.ids_arg().map(|i| node.args[i]);
    let sinks = a.sinks_arg().map(|i| node.args[i]);
    let tree_meta = node.args[a.tree_meta_arg()?];

    let &[rows, heads, k_dim] = &tree.node(q).shape[..] else {
        return None;
    };
    let &[seqs, _most, kv_heads, kw] = &tree.node(k).shape[..] else {
        return None;
    };
    let &[v_seqs, _, v_kv_heads, v_dim] = &tree.node(v).shape[..] else {
        return None;
    };
    if rows == 0
        || heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || kw != k_dim
        || v_seqs != seqs
        || v_kv_heads != kv_heads
    {
        return None;
    }
    let out_dim = out_dim_opt.unwrap_or(v_dim);
    if out_dim == 0 || out_dim > v_dim {
        return None;
    }
    let (layout, context, sparse) = match (&tree.node(k).term, &tree.node(v).term) {
        (Term::Op(Op::Append(ki)), Term::Op(Op::Append(vi))) => {
            let (_, layout, context) = tree.kept_layout(*ki)?;
            let (_, vlayout, vctx) = tree.kept_layout(*vi)?;
            if layout.name() != vlayout.name() || context != vctx {
                return None;
            }
            let sparse = tree.is_sparse_kept(*ki);
            if sparse != tree.is_sparse_kept(*vi) {
                return None;
            }
            (layout, context, sparse)
        }
        (Term::Op(Op::Append(_)), _) | (_, Term::Op(Op::Append(_))) => return None,
        _ => (DENSE, _most, false),
    };
    let picks = ids.map_or(0, |id| tree.elements(id) / rows.max(1));
    let back_win = match a.mask {
        Mask::Back(w) => w.min(u32::MAX as u64 - 1) as u32,
        _ => u32::MAX,
    };
    let sink_mode = match sinks {
        None => 0,
        Some(s) if tree.node(s).shape.len() > 1 => 2,
        Some(_) => 1,
    };
    let sink_form = sinks.map_or(tree.node(q).form, |s| tree.node(s).form);
    if tree.node(slots).form.dtype() != DType::U32
        || tree.node(positions).form.dtype() != DType::U32
        || tree.node(tree_meta).form.dtype() != DType::U32
    {
        return None;
    }
    Some(TreeAttendSite {
        q,
        k,
        v,
        slots,
        positions,
        ids,
        sinks,
        tree_meta,
        scale: a.scale,
        rows,
        heads,
        kv_heads,
        k_dim,
        v_dim,
        out_dim,
        seqs,
        keys: tree.node(k).extents[1],
        picks,
        back_win,
        sink_mode,
        context,
        kept: layout,
        sparse,
        k_form: tree.node(k).form,
        v_form: tree.node(v).form,
        q_form: tree.node(q).form,
        sink_form,
        out_form: outer.form,
    })
}
