//! GQA-shared split-K decode attention with sinks and bias.

use crate::{GateSpec, peel_gate_arm, unwrap_gated};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, f32_only, needs, rocm_rule};
use tessera_graph::{DimName, Op, Order};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, kv_read};
use tessera_lower::kept::{Dense, Layout};
use tessera_lower::{
    Arg, Compute, Draft, Extent, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T,
    Term, Tree, load_key, sites,
};

const KERNEL: &str = include_str!("decode.cu");
const WARPS: usize = 4;
const THREADS: usize = WARPS * 32;
const REL_DIM: usize = 16;
const GRP_THREADS: usize = 128;
const GRP_BQ: usize = 64;
const GRP_BR: usize = 8;
const LONG_VERIFY_SEEN: usize = 512;
const TC_BK: usize = 32;
const TC_VERIFY_SMEM: usize = 24_704;

fn tc_verify_ok(m: &RaggedMeta) -> bool {
    m.width == 128 && m.kv_form.name() == "fp8" && m.heads / m.kv_heads <= 32
}

fn tc_row_step(gqa: usize) -> usize {
    (32 / gqa.next_power_of_two()).clamp(1, 8)
}

/// Key rows per ROCm WMMA tile at head `width`.
pub(crate) fn rocm_bk(width: usize, rdna4: bool) -> usize {
    if !rdna4 && width >= 256 { 16 } else { 32 }
}

/// Plan-scoped knob lookup target for ragged attention rules.
pub(crate) use tessera_lower::plan_target as decode_target;

/// First row count that leaves decode for ragged prefill.
pub(crate) fn decode_row_cap(tree: &Tree, m: &RaggedMeta, cuda: bool, bf16: bool) -> usize {
    let target = decode_target(tree, m.rows.most());
    let (long_keys, grp_max_rows, max_rows, long_verify_seen) = if cuda {
        let t = CudaTune::at(&tree.knobs, target);
        (
            t.long_keys(),
            t.grp_max_rows(),
            t.max_rows(),
            t.long_verify_seen(),
        )
    } else {
        let t = RocmTune::at(&tree.knobs, target);
        (0, t.grp_max_rows(), t.max_rows(), t.long_verify_seen())
    };
    if cuda && (m.keys.most() <= long_keys || slot_decode(tree, m)) {
        65
    } else if ((cuda && bf16 && tc_verify_ok(m)) || (!cuda && grp_entry(m).is_some()))
        && m.seen() > long_verify_seen
    {
        grp_max_rows
    } else {
        max_rows
    }
}

/// Whether scalar decode keeps long launches with few slot rows.
fn slot_decode(tree: &Tree, m: &RaggedMeta) -> bool {
    let tune = CudaTune::at(&tree.knobs, decode_target(tree, m.rows.most()));
    // Only where scalar decode alone can take the launch.
    let decodes = !m.x_bf16 && !m.y_bf16 && !uses_fast_gqa(m) && !tc_verify_ok(m);
    let entry = decode_entry(m.width, m.kv_form.name(), true).is_some();
    let dense = m.kept.page().is_none();
    // Wider heads keep the flash or listed route.
    let narrow = m.width <= 128;
    // At most 32 splits of `split_keys` keys each.
    let short = m.seen() <= 32 * tune.split_keys();
    let few = m.slot_rows() <= tune.slot_rows();
    decodes && entry && dense && narrow && short && few
}

/// WMMA verify entry for f32, bf16, fp8, or int4_g32 KV.
fn grp_entry(m: &RaggedMeta) -> Option<&'static str> {
    dec_table!("rocm_dec_grp_v2", "", m.width, m.kv_form.name())
}

tessera_kernel_registry::knob_table! {
    kernel "cuda_decode_sunk" as CudaTune;
    splits, knob 1..=64, dynamic;
    split_wave = 0, knob 0..=1024;
    split_wave = 192, chip "sm_121";
    tc_split_wave = 0, knob 0..=1024;
    tc_split_wave = 96, chip "sm_121";
    split_cap = 32, knob 1..=64;
    split_cap = 48, chip "sm_121";
    split_min_keys = 64, knob 16..=256;
    split_min_keys = 40, chip "sm_121";
    slot_rows = 1, knob 0..=64;
    max_rows = 16, knob 1..=65;
    grp_max_rows = 33, knob 1..=65;
    long_keys = 4096, knob 0..=65536;
    split_keys = 1024, knob 64..=8192;
    long_verify_seen = LONG_VERIFY_SEEN, knob 64..=8192;
    min_blocks, knob 1..=4, unset;
    tc_min_blocks, knob 1..=4, unset;
    tc_min_blocks = 2, chip "sm_121";
    tc_kv_l1 = 0, knob 0..=1;
    tc_kv_l1 = 1, chip "sm_121";
    fast_exp2 = 1, knob 0..=1;
}

fn rocm_waves_cap(chip: &str) -> usize {
    if matches!(chip, "gfx1100" | "gfx1151") {
        3
    } else {
        2
    }
}

tessera_kernel_registry::knob_table! {
    kernel "rocm_decode_sunk" as RocmTune;
    splits, knob 1..=64, dynamic;
    max_rows = 16, knob 1..=65;
    grp_max_rows = 33, knob 1..=65;
    long_verify_seen = LONG_VERIFY_SEEN, knob 64..=8192;
    waves_per_eu, knob 1..=3, unset;
    sunk_gc, knob 2..=8, unset;
    sunk_gc = 8, chip "gfx1151";
}

tessera_device::device_module!(
    pub cuda_decode_source,
    cuda_decode_source_with = Cuda("decode.kernel", KERNEL, crate::LOCAL)
);
tessera_device::device_module!(pub rocm_decode_source = Rocm("decode.kernel", KERNEL, crate::LOCAL));

fn decode_entry(width: usize, kv_form: &str, verify: bool) -> Option<&'static str> {
    if verify {
        dec_table!("rocm_dec_verify_v2", "", width, kv_form)
    } else {
        dec_table!("rocm_dec_sunk_v2", "", width, kv_form)
    }
}

pub(crate) fn kept_mode(
    layout: &'static dyn Layout,
    context: usize,
) -> Option<(usize, usize, usize, usize)> {
    if let Some(page) = layout.page() {
        if !page.is_power_of_two() {
            return None;
        }
        Some((
            2,
            context.div_ceil(page),
            page.trailing_zeros() as usize,
            page - 1,
        ))
    } else if layout.name() == "dense" {
        Some((0, context, 0, 0))
    } else if layout.name() == "ring" {
        Some((1, context, 0, 0))
    } else {
        None
    }
}

fn pick_splits(
    rows: usize,
    kv_heads: usize,
    seen: usize,
    cuda: bool,
    rdna4: bool,
    compact: bool,
    path: Path,
) -> usize {
    if seen < 256 {
        return 1;
    }
    let (goal, max_cap) = match (cuda, rdna4, path == Path::Single, seen >= 2048) {
        (true, _, _, true) => (192usize, 32usize),
        (true, _, _, false) => (128, 32),
        (false, true, true, _) if seen >= 8192 => (256, 64),
        (false, _, true, true) if compact => (64, 32),
        (false, _, true, true) => (128, 32),
        (false, _, _, true) => (128, 16),
        (false, _, _, false) => (80, 16),
    };
    goal.div_ceil((rows * kv_heads).max(1))
        .clamp(1, (seen / 64).clamp(1, max_cap))
}

/// Shared ragged attention metadata for ROCm decode and prefill.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RaggedMeta {
    pub rows: Extent,
    pub keys: Extent,
    /// Slots the rows span, at most `rows`.
    pub segments: usize,
    pub context: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub scale: f32,
    pub window: (usize, usize),
    pub sink_mode: usize,
    pub rel_win: usize,
    pub rel_mode: u32,
    pub bias_stride: Option<Extent>,
    pub kept: &'static dyn Layout,
    pub kv_form: &'static dyn Stored,
    pub x_bf16: bool,
    pub y_bf16: bool,
    pub picks: usize,
    pub is_index: bool,
    pub rdna4: bool,
}

impl RaggedMeta {
    /// Rows per slot, rounded up.
    pub(crate) fn slot_rows(&self) -> usize {
        self.rows.most().div_ceil(self.segments)
    }

    pub fn seen(&self) -> usize {
        let span = self
            .window
            .0
            .saturating_add(self.window.1)
            .saturating_add(1);
        let base = self.keys.most().min(span);
        let capped = if self.picks > 0 {
            base.min(self.picks)
        } else {
            base
        };
        capped.max(1)
    }

    pub fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match input {
            0 => crate::io_form(self.x_bf16, form),
            1 | 2 => form.name() == self.kv_form.name(),
            3 | 4 => form.name() == "u32",
            5 => self.sink_mode == 0 || form.name() == F32_FORM.name(),
            6 => {
                if self.picks > 0 {
                    form.name() == "u32"
                } else {
                    self.rel_win == 0 || form.name() == F32_FORM.name()
                }
            }
            7 => match self.rel_mode {
                1 => form.name() == BF16_FORM.name(),
                2 => form.name() == F32_FORM.name(),
                _ => true,
            },
            8 => self.bias_stride.is_none() || form.name() == F32_FORM.name(),
            _ => false,
        }
    }

    /// Buffer arguments `0..12` including page table, output, and host KV.
    pub(crate) fn buffer_args(&self, step: &Step) -> Vec<Arg> {
        let page_table = step
            .kept_for(self.kept, self.is_index)
            .unwrap_or_else(|| step.read(3));
        let mut args: Vec<Arg> = (0..8).map(|i| step.read(i)).collect();
        let (kh, vh) = (Arg::KeptHost(step.reads[1]), Arg::KeptHost(step.reads[2]));
        args.extend([page_table, step.out(), kh, vh]);
        args
    }
}

/// Peels unshared `rel = r @ rel_proj` into attention.
fn peel_rel(tree: &Tree, lists: usize, rel_win: usize, rel: T) -> Option<(T, T, u32)> {
    if rel_win == 0 || tree.root(rel) {
        return None;
    }
    let m = tree.site::<sites::Matmul>(rel)?;
    if m.picked.is_some()
        || m.k != REL_DIM
        || m.n != rel_win
        || m.m != lists
        || tree.node(m.x).form.name() != F32_FORM.name()
    {
        return None;
    }
    let mode = match m.form.name() {
        "bf16" => 1,
        "f32" => 2,
        _ => return None,
    };
    Some((m.x, m.w, mode))
}

/// Resolves kept KV layout, context capacity, and index-pool flag.
pub(crate) fn kv_kept_layout(
    tree: &Tree,
    k: T,
    v: T,
    most: usize,
    plain_is_index: bool,
) -> Result<(&'static dyn Layout, usize, bool), String> {
    match (&tree.node(k).term, &tree.node(v).term) {
        (Term::Op(Op::Append(ki)), Term::Op(Op::Append(vi))) => {
            let Some((_, layout, ctx)) = tree.kept_layout(*ki) else {
                return Err("missing k kept layout".into());
            };
            let Some((_, vlayout, vctx)) = tree.kept_layout(*vi) else {
                return Err("missing v kept layout".into());
            };
            if vlayout != layout || vctx != ctx {
                return Err("mismatched k/v kept layout".into());
            }
            let k_sparse = tree.is_sparse_kept(*ki);
            let v_sparse = tree.is_sparse_kept(*vi);
            if k_sparse != v_sparse {
                return Err("mixed sparse/index k/v page pool".into());
            }
            Ok((layout, ctx, !k_sparse))
        }
        (Term::Op(Op::Append(_)), _) | (_, Term::Op(Op::Append(_))) => {
            Err("mixed kept and plain k/v".into())
        }
        _ => Ok((&Dense, most, plain_is_index)),
    }
}

pub(crate) fn parse_ragged_all(
    tree: &Tree,
    at: T,
    allow_bf16: bool,
    allow_picked: bool,
    allow_slot_bias: bool,
) -> Option<Result<(RaggedMeta, [T; 9]), String>> {
    let node = tree.node(at);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.ragged
        || a.tree
        || (a.slot_bias && !allow_slot_bias)
        || (a.picked && (!allow_picked || a.rel_bias || a.slot_bias))
    {
        return None;
    }
    let [q, k, v, slots, positions] = node.args[..5] else {
        return None;
    };
    let &[rows_n, heads, width] = &tree.node(q).shape[..] else {
        return None;
    };
    let &[_, most, kv_heads, kw] = &tree.node(k).shape[..] else {
        return None;
    };
    if kw != width || tree.node(v).shape.last() != Some(&width) {
        return Some(Err("mismatched q/k/v head width".into()));
    }
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Some(Err("invalid gqa head counts".into()));
    }
    let qf = tree.node(q).form.name();
    let yf = node.form.name();
    let io_ok = |f: &str| f == "f32" || (allow_bf16 && f == "bf16");
    if !io_ok(qf) || !io_ok(yf) {
        return Some(Err("rocm attention requires f32 q and output".into()));
    }
    let x_bf16 = qf == "bf16";
    let y_bf16 = yf == "bf16";
    let k_form = kv_read(tree.node(k).form);
    let v_form = kv_read(tree.node(v).form);
    if k_form.name() != v_form.name() {
        return Some(Err("mismatched k/v forms".into()));
    }
    let (kept, context, is_index) = match kv_kept_layout(tree, k, v, most, false) {
        Ok(ok) => ok,
        Err(e) => return Some(Err(e)),
    };
    if kept_mode(kept, context).is_none() {
        return Some(Err(format!("unsupported kept layout {}", kept.name())));
    }
    let sinks = a.sinks_arg().map_or(q, |i| node.args[i]);
    let sink_mode = match a.sinks {
        false => 0,
        true => 1 + usize::from(tree.node(sinks).shape.len() > 1),
    };
    let (rel_a, rel_b, rel_win, rel_mode, picks) = if a.picked {
        let ids = node.args[a.ids_arg()?];
        let id_node = tree.node(ids);
        if id_node.form.name() != "u32" {
            return Some(Err("picked ids require u32".into()));
        }
        let &[id_rows, picks] = &id_node.shape[..] else {
            return None;
        };
        if id_rows != rows_n || picks == 0 {
            return None;
        }
        (ids, ids, 0, 0, picks)
    } else {
        let rel = a.rel_bias_arg().map_or(q, |i| node.args[i]);
        let rel_win = match a.rel_bias {
            false => 0,
            true => *tree.node(rel).shape.last()?,
        };
        let (ra, rb, rm) = match peel_rel(tree, rows_n * heads, rel_win, rel) {
            Some((ra, rb, mode)) => (ra, rb, mode),
            None => (rel, rel, 0),
        };
        (ra, rb, rel_win, rm, 0)
    };
    let (slot_bias, bias_stride) = match a.slot_bias_arg() {
        Some(i) => {
            let sb = node.args[i];
            if tree.node(sb).form.name() != F32_FORM.name() {
                return Some(Err("slot_bias requires f32".into()));
            }
            (sb, Some(tree.node(sb).extents[1]))
        }
        None => (q, None),
    };
    let rows = tree.node(q).extents[0];
    // Slots the rows span: one if the launch names none.
    let segments = tree
        .size(DimName::Segments)
        .map_or(1, |n| n as usize)
        .clamp(1, rows.most().max(1));
    let meta = RaggedMeta {
        rows,
        keys: tree.node(k).extents[1],
        segments,
        context,
        heads,
        kv_heads,
        width,
        scale: a.scale,
        window: a.mask.window(most),
        sink_mode,
        rel_win,
        rel_mode,
        bias_stride,
        kept,
        kv_form: k_form,
        x_bf16,
        y_bf16,
        picks,
        is_index,
        rdna4: tree.chip.starts_with("gfx12"),
    };
    Some(Ok((
        meta,
        [q, k, v, slots, positions, sinks, rel_a, rel_b, slot_bias],
    )))
}

pub(crate) fn parse_ragged_with(
    tree: &Tree,
    at: T,
    allow_bf16: bool,
    allow_picked: bool,
) -> Option<Result<(RaggedMeta, [T; 8]), String>> {
    parse_ragged_all(tree, at, allow_bf16, allow_picked, false)
        .map(|r| r.map(|(m, [a, b, c, d, e, f, g, h, _])| (m, [a, b, c, d, e, f, g, h])))
}

#[derive(Clone, Copy, Debug)]
struct DecodeSpec {
    m: RaggedMeta,
    splits: usize,
    entry: &'static str,
    cuda: bool,
    path: Path,
    bound: Option<usize>,
    sunk_gc: Option<usize>,
    tc_kv_l1: bool,
    fast_exp2: bool,
    gate: GateSpec,
}

/// Rows per block: one, four, or matrix-unit tiles.
#[derive(Clone, Copy, Debug, Hash, PartialEq)]
enum Path {
    Single,
    Verify,
    Grouped,
    VerifyTc,
}

impl DecodeSpec {
    fn row_groups(&self, rows: usize) -> usize {
        match self.path {
            Path::Single => rows,
            Path::Verify => rows.div_ceil(WARPS),
            Path::Grouped => rows.div_ceil(GRP_BR),
            Path::VerifyTc => rows.div_ceil(tc_row_step(self.m.heads / self.m.kv_heads)),
        }
    }

    fn threads(&self) -> usize {
        [THREADS, GRP_THREADS][usize::from(self.path == Path::Grouped)]
    }

    fn smem(&self) -> usize {
        let w = self.m.width;
        match self.path {
            Path::Single => 4 * (WARPS * w + 2 * WARPS),
            Path::Verify => 4 * (2 * WARPS * w + 2 * WARPS),
            Path::Grouped => {
                let bk = rocm_bk(w, self.m.rdna4);
                let stage = (2 * bk * (w + 8)).max(2 * w * bk).max(4 * 16 * bk * 4);
                2 * GRP_BQ * (w + 8) + stage
            }
            Path::VerifyTc => TC_VERIFY_SMEM,
        }
    }

    fn backend(&self) -> Backend {
        [Backend::Rocm, Backend::Cuda][usize::from(self.cuda)]
    }

    fn decode_source(&self) -> Source {
        if self.cuda {
            let name = if self.path == Path::VerifyTc {
                "DEC_TC_MIN_BLOCKS"
            } else {
                "DEC_CUDA_MIN_BLOCKS"
            };
            let defs = [
                self.bound.map(|v| (name, v)),
                (self.path == Path::VerifyTc && self.tc_kv_l1).then_some(("DEC_TC_KV_L1", 1)),
                (!self.fast_exp2).then_some(("DEC_FAST_EXP2", 0)),
            ];
            cuda_decode_source_with(self.entry, defs.into_iter().flatten())
        } else {
            let defs = [
                self.bound.map(|v| ("DEC_ROCM_WAVES", v)),
                self.sunk_gc.map(|v| ("DEC_SUNK_GC", v)),
                self.m
                    .bias_stride
                    .is_some()
                    .then_some(("ROCM_SLOT_BIAS", 1)),
            ];
            Source::rocm(
                cuda_prefixed(rocm_decode_source(), defs.into_iter().flatten()),
                self.entry,
            )
        }
    }

    fn merge_source(&self) -> Source {
        if self.cuda {
            Source::cuda(cuda_decode_source(), "rocm_dec_merge")
        } else {
            Source::rocm(rocm_decode_source(), "rocm_dec_merge")
        }
    }

    fn decode_name(&self) -> &'static str {
        match (self.cuda, self.splits == 1) {
            (true, true) => "cuda_decode_sunk",
            (true, false) => "cuda_decode_split",
            (false, true) => "rocm_decode_sunk",
            (false, false) => "rocm_decode_split",
        }
    }

    fn merge_name(&self) -> &'static str {
        ["rocm_decode_merge", "cuda_decode_merge"][usize::from(self.cuda)]
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.decode_name(),
    sizes = [self.0.m.rows.most(), self.0.m.keys.most(), self.0.m.heads, self.0.m.width, self.0.splits],
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.seen() * self.0.m.width,
    guess = GUESS * 0.5,
    accepts = self.0.m.accepts(input, form),
    emits = f32_only,
    needs = sunk_needs(&self.0),
    order = Order::PerConfig,
    source = self.0.decode_source(),
    launches = sunk_launches,
    load = sunk_load,
    load_key = load_key((
        self.0.m.rows,
        self.0.m.keys,
        self.0.m.heads,
        self.0.m.kv_heads,
        self.0.m.width,
        self.0.m.window,
        self.0.m.picks,
        self.0.splits,
        self.0.m.kv_form.name(),
        self.0.cuda,
        self.0.m.rdna4,
        (
            self.0.path,
            self.0.bound,
            self.0.sunk_gc,
            self.0.tc_kv_l1,
            self.0.fast_exp2,
            self.0.m.bias_stride.is_some(),
        ),
    )),
)]
struct DecodeSunk(DecodeSpec);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.merge_name(),
    sizes = [self.0.m.rows.most() * self.0.m.heads, self.0.m.width, self.0.splits],
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.width * self.0.splits,
    guess = GUESS * 0.5,
    accepts = merge_accepts,
    emits = f32_only,
    needs = merge_needs(&self.0),
    order = Order::PerConfig,
    source = self.0.merge_source(),
    launches = merge_launches,
    load = merge_load,
    load_key = load_key((
        self.0.m.rows,
        self.0.m.heads,
        self.0.m.width,
        self.0.splits,
        self.0.cuda,
        self.0.gate.mode,
        self.0.gate.bf16,
    )),
)]
struct DecodeMerge(DecodeSpec);

fn merge_accepts(k: &DecodeMerge, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if k.0.m.sink_mode == 0 => true,
        2 if k.0.gate.mode > 0 => crate::io_form(k.0.gate.bf16, form),
        _ => form.name() == F32_FORM.name(),
    }
}

fn sunk_needs(s: &DecodeSpec) -> Needs {
    Needs {
        tile: s.path == Path::Grouped,
        fp16_tile: s.path == Path::VerifyTc,
        ..needs(s.backend(), s.smem(), s.threads())
    }
}

fn merge_needs(s: &DecodeSpec) -> Needs {
    needs(s.backend(), 0, s.m.width)
}

fn sunk_load(k: &DecodeSunk, _: usize) -> Option<Load> {
    let s = &k.0;
    let m = &s.m;
    let rows = m.rows.most().max(1);
    let rblocks = s.row_groups(rows);
    let seen = m.seen();
    let groups = rblocks * m.kv_heads * s.splits;
    let span = match s.path {
        Path::Grouped => rocm_bk(m.width, m.rdna4),
        Path::VerifyTc => TC_BK,
        Path::Single | Path::Verify => WARPS,
    };
    let q_bytes = (4 * rows * m.heads * m.width) as f64;
    let kv_bytes = (2 * m.kv_form.bytes(rblocks * seen * m.kv_heads * m.width)) as f64;
    let out_stride = if s.splits == 1 {
        m.width
    } else {
        s.splits * (m.width + 2)
    };
    let gqa = m.heads / m.kv_heads;
    let per_group_rows = rows.div_ceil(rblocks);
    let qk_pv_ops = (4 * per_group_rows * gqa * m.width * span) as f64 / s.threads() as f64;
    let mut load = Load {
        threads: groups * s.threads(),
        group: s.threads(),
        trips: seen.div_ceil(span * s.splits).max(1) as f64,
        reads: vec![kv_bytes, q_bytes],
        written: (4 * rows * m.heads * out_stride) as f64,
        flight: 1024.0,
        group_bytes: s.smem() as f64,
        ..Load::default()
    };
    match s.path {
        Path::Grouped | Path::VerifyTc => load.trip.bf16_flops = qk_pv_ops,
        Path::Single | Path::Verify => load.trip.float = qk_pv_ops * 0.5,
    }
    Some(load)
}

fn merge_load(k: &DecodeMerge, _: usize) -> Option<Load> {
    let s = &k.0;
    let m = &s.m;
    let lists = m.rows.most().max(1) * m.heads;
    let mut reads = vec![(4 * lists * s.splits * (m.width + 2)) as f64];
    if s.gate.mode > 0 {
        reads.push((if s.gate.bf16 { 2 } else { 4 } * lists * m.width) as f64);
    }
    Some(Load {
        threads: lists * m.width,
        group: m.width,
        trips: s.splits as f64,
        reads,
        written: (4 * lists * m.width) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

/// Launch args of the sunk decode and prefill kernels.
pub(crate) fn sunk_args(
    m: &RaggedMeta,
    step: &Step,
    splits: Option<usize>,
    sink_mode: usize,
) -> Vec<Arg> {
    let (kmode, kparam, pshift, pmask) = kept_mode(m.kept, m.context).expect("checked kept");
    let mut args = m.buffer_args(step);
    args.extend([
        Arg::value(&m.scale),
        Arg::size(m.rows),
        Arg::size(m.keys),
        Arg::count(m.heads),
        Arg::count(m.kv_heads),
    ]);
    args.extend(splits.map(Arg::count));
    args.extend([
        Arg::count(m.window.0.min(u32::MAX as usize)),
        Arg::count(m.window.1.min(u32::MAX as usize)),
        Arg::count(sink_mode),
        Arg::count(m.rel_win),
        Arg::count(m.rel_mode as usize),
        Arg::count(kmode),
        Arg::count(kparam),
        Arg::count(pshift),
        Arg::count(pmask),
    ]);
    args
}

fn sunk_launches(k: &DecodeSunk, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let m = &s.m;
    let sink = if s.splits > 1 { 0 } else { m.sink_mode };
    let mut args = sunk_args(m, step, Some(s.splits), sink);
    args.extend([
        Arg::count(m.picks),
        step.read(8),
        m.bias_stride.map_or(Arg::count(0), Arg::size),
    ]);
    let shape = Shape::Grid {
        across: s.row_groups(m.rows.most()) * m.kv_heads * s.splits,
        down: 1,
        threads: s.threads(),
    };
    vec![Launch { args, shape }]
}

fn merge_launches(k: &DecodeMerge, step: &Step) -> Vec<Launch> {
    let (m, g) = (&k.0.m, k.0.gate);
    let lists = m.rows.times(m.heads);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(if g.mode > 0 { 2 } else { 0 }),
        step.out(),
        Arg::size(lists),
        Arg::count(m.heads),
        Arg::count(m.width),
        Arg::count(k.0.splits),
        Arg::count(m.sink_mode),
        Arg::value(&g.mode),
        Arg::count(g.stride),
        Arg::count(g.off),
        Arg::count(usize::from(g.bf16)),
    ];
    let shape = Shape::Grid {
        across: lists.most(),
        down: 1,
        threads: m.width,
    };
    vec![Launch { args, shape }]
}

fn build_decode_drafts(
    tree: &Tree,
    m: RaggedMeta,
    reads: [T; 9],
    entry: &'static str,
    cuda: bool,
    path: Path,
    gate: Option<(T, GateSpec)>,
) -> Option<Vec<Draft>> {
    let rows_n = m.rows.most();
    let mut spec = DecodeSpec {
        m,
        splits: 1,
        entry,
        cuda,
        path,
        bound: None,
        sunk_gc: None,
        tc_kv_l1: false,
        fast_exp2: false,
        gate: gate.map_or(GateSpec::NONE, |(_, g)| g),
    };
    let rblocks = spec.row_groups(rows_n);
    let target = decode_target(tree, rows_n);
    if cuda {
        let tune = CudaTune::at(&tree.knobs, target);
        spec.tc_kv_l1 = tune.tc_kv_l1() != 0;
        spec.fast_exp2 = tune.fast_exp2() != 0;
        spec.bound = if path == Path::VerifyTc {
            tune.tc_min_blocks()
        } else {
            tune.min_blocks()
        };
        let wide =
            path != Path::VerifyTc && rows_n >= tune.max_rows() && m.keys.most() > tune.long_keys();
        let least = match wide {
            true => m.seen().div_ceil(tune.split_keys()).min(32),
            false => 1,
        };
        let tc = path == Path::VerifyTc;
        let wave = [tune.split_wave(), tune.tc_split_wave()][usize::from(tc)];
        let min_k = tune.split_min_keys().max(usize::from(tc) * 2 * TC_BK);
        spec.splits = tune.splits(|| {
            let sp = if wave > 0 {
                crate::wave_splits(
                    rblocks * m.kv_heads,
                    m.seen(),
                    wave,
                    min_k,
                    tune.split_cap(),
                )
            } else {
                pick_splits(rblocks, m.kv_heads, m.seen(), true, false, false, path)
            };
            sp.max(least)
        });
    } else {
        let tune = RocmTune::at(&tree.knobs, target);
        spec.bound = tune
            .waves_per_eu()
            .map(|v| v.min(rocm_waves_cap(&tree.chip)));
        spec.sunk_gc = tune.sunk_gc();
        spec.splits = tune.splits(|| {
            pick_splits(
                rblocks,
                m.kv_heads,
                m.seen(),
                false,
                m.rdna4,
                tree.chip == "gfx1151",
                path,
            )
        });
    }
    let splits = spec.splits;
    let lists = rows_n * m.heads;
    let out_len = lists * m.width;
    if splits == 1 {
        gate.is_none()
            .then(|| vec![Draft::new(DecodeSunk(spec), reads, out_len)])
    } else {
        let parts = lists * splits * (m.width + 2);
        let mut merge = vec![Read::Draft(0), Read::Node(reads[5])];
        if let Some((g_t, _)) = gate {
            merge.push(Read::Node(g_t));
        }
        Some(vec![
            Draft::new(DecodeSunk(spec), reads, parts),
            Draft::new(DecodeMerge(spec), merge, out_len),
        ])
    }
}

fn uses_fast_gqa(m: &RaggedMeta) -> bool {
    let gqa = m.heads / m.kv_heads;
    m.picks == 0
        && m.rel_win == 0
        && m.bias_stride.is_none()
        && m.sink_mode <= 1
        && m.width == 128
        && gqa >= 4
        && (gqa <= 16 || gqa.is_multiple_of(16))
}

fn check_decode_for(tree: &Tree, at: T, cuda: bool) -> Option<Result<Vec<Draft>, String>> {
    let (att_at, gate_arm) = match unwrap_gated(tree, at) {
        Some((a, g)) => (a, Some(g)),
        None => (at, None),
    };
    let decline = |msg: String| gate_arm.is_none().then_some(Err(msg));
    let (m, reads) = match parse_ragged_all(tree, att_at, false, true, true)? {
        Ok(ok) => ok,
        Err(e) => return decline(e),
    };
    let gate = match gate_arm {
        Some(arm) => Some(peel_gate_arm(tree, arm, m.rows.most() * m.heads, m.width)?),
        None => None,
    };
    let rows_n = m.rows.most();
    let max_rows = if m.picks > 0 {
        let target = decode_target(tree, rows_n);
        if cuda {
            CudaTune::at(&tree.knobs, target).max_rows()
        } else {
            RocmTune::at(&tree.knobs, target).max_rows()
        }
    } else {
        decode_row_cap(tree, &m, cuda, false)
    };
    if rows_n == 0 || rows_n >= max_rows {
        return decline(format!("rows {rows_n} outside 1..{max_rows}"));
    }
    if cuda && uses_fast_gqa(&m) {
        return decline("handled by fast_gqa_attend".into());
    }
    let shared = m.picks == 0 && rows_n > WARPS && m.slot_rows() > 1;
    let grp = grp_entry(&m).filter(|_| !cuda && shared);
    let path = match (grp, shared) {
        (Some(_), _) => Path::Grouped,
        (None, true) => Path::Verify,
        (None, false) => Path::Single,
    };
    let Some(entry) = grp.or_else(|| decode_entry(m.width, m.kv_form.name(), path == Path::Verify))
    else {
        return decline(format!(
            "unsupported width {} or kv form {}",
            m.width,
            m.kv_form.name()
        ));
    };
    Some(Ok(build_decode_drafts(
        tree, m, reads, entry, cuda, path, gate,
    )?))
}

fn check_decode_verify_tc(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let (m, reads) = match parse_ragged_all(tree, at, false, false, true)? {
        Ok(ok) => ok,
        Err(e) => return Some(Err(e)),
    };
    if tree.compute_at(at) != Compute::Bf16 {
        return Some(Err("requires bf16 compute".into()));
    }
    let rows_n = m.rows.most();
    let max_rows = decode_row_cap(tree, &m, true, true);
    if rows_n <= 1 || rows_n >= max_rows {
        return Some(Err(format!("rows {rows_n} outside 2..{max_rows}")));
    }
    if !tc_verify_ok(&m) {
        return Some(Err("requires D=128 fp8 with gqa <= 32".into()));
    }
    if uses_fast_gqa(&m) {
        return Some(Err("handled by fast_gqa_attend".into()));
    }
    Some(Ok(build_decode_drafts(
        tree,
        m,
        reads,
        "cuda_dec_verify_tc_v2_128_fp8",
        true,
        Path::VerifyTc,
        None,
    )?))
}

fn check_decode_cuda(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_decode_for(tree, at, true)
}

fn check_decode_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_decode_for(tree, at, false)
}

cuda_rule!("cuda_decode_sunk", check = check_decode_cuda);
cuda_rule!("cuda_decode_verify_tc", check = check_decode_verify_tc);
rocm_rule!("rocm_decode_sunk", check = check_decode_rocm);
