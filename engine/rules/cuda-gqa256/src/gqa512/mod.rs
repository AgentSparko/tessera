//! CUDA split-K GQA decode and verify attention for D=512.

use super::LOCAL;
use tessera_cuda_attention::{KeptSpan, io_forms, io_match, parse_span, wave_splits};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, io_defs, needs};
use tessera_graph::{Attend, DimName, Op, Order};
use tessera_lower::form::{F32_FORM, Load as Stored, kv_read};
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Compute, Draft, Extent, GUESS, Kernel, Launch, Load, Read, Shape, Source, Step,
    T, Term, Tree, load_key, plan_target,
};

pub(super) const WIDTH: usize = 512;
const STRIDE: usize = WIDTH + 4;
const DEC4_THREADS: usize = 128;
const DEC8_THREADS: usize = 256;
const VER_THREADS: usize = 128;
const DEC16_THREADS: usize = 256;
const MERGE_THREADS: usize = 256;
const DEC4_SMEM: usize = 8_224;
const DEC8_SMEM: usize = 16_928;
const VER_SMEM: usize = 16_416;
const DEC16_SMEM: usize = 16_384;

const DEC_SOURCE: &str = include_str!("decode.cu");

tessera_device::device_module!(gqa512_source = Cuda("gqa512_dec.cu", DEC_SOURCE, LOCAL));

tessera_lower::knob_table! {
    kernel "fast_gqa512_decode" as Gqa512Tune;
    splits, knob 1..=64, unset;
    split_cap = 32, knob 1..=64;
    split_cap = 48, chip "sm_121";
    split_wave, knob 1..=512, unset;
    split_wave = 192, chip "sm_121";
    split_min_keys = 64, knob 16..=256;
    split_min_keys = 40, chip "sm_121";
    max_rows = 16, knob 1..=65;
    min_blocks, knob 1..=4, unset;
    merge_min_blocks, knob 1..=8, unset;
    fast_exp2 = 1, knob 0..=1;
    dec16 = 1, knob 0..=1;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mode {
    Dec4,
    Dec8,
    Verify,
    Dec16,
}

impl Mode {
    fn threads(self) -> usize {
        match self {
            Self::Dec4 => DEC4_THREADS,
            Self::Dec8 => DEC8_THREADS,
            Self::Verify => VER_THREADS,
            Self::Dec16 => DEC16_THREADS,
        }
    }

    fn smem(self) -> usize {
        match self {
            Self::Dec4 => DEC4_SMEM,
            Self::Dec8 => DEC8_SMEM,
            Self::Verify => VER_SMEM,
            Self::Dec16 => DEC16_SMEM,
        }
    }

    fn bound_def(self) -> &'static str {
        match self {
            Self::Dec4 => "G512_DEC4_MIN_BLOCKS",
            Self::Dec8 => "G512_DEC8_MIN_BLOCKS",
            Self::Verify => "G512_VER_MIN_BLOCKS",
            Self::Dec16 => "G512_DEC16_MIN_BLOCKS",
        }
    }

    fn row_groups(self, rows: usize) -> usize {
        match self {
            Self::Verify => rows.div_ceil(4),
            Self::Dec4 | Self::Dec8 | Self::Dec16 => rows,
        }
    }
}

fn g512_entry(mode: Mode, kv: &str, x_bf16: bool, y_bf16: bool) -> Option<&'static str> {
    let base = match (mode, kv) {
        (Mode::Dec4, "f32") => "tessera_gqa512_dec4_f32",
        (Mode::Dec4, "bf16") => "tessera_gqa512_dec4_bf16",
        (Mode::Dec4, "fp8") => "tessera_gqa512_dec4_fp8",
        (Mode::Dec4, "nvfp4_g16") => "tessera_gqa512_dec4_nvfp4",
        (Mode::Dec8, "f32") => "tessera_gqa512_dec8_f32",
        (Mode::Dec8, "bf16") => "tessera_gqa512_dec8_bf16",
        (Mode::Dec8, "fp8") => "tessera_gqa512_dec8_fp8",
        (Mode::Dec8, "nvfp4_g16") => "tessera_gqa512_dec8_nvfp4",
        (Mode::Verify, "f32") => "tessera_gqa512_verify_f32",
        (Mode::Verify, "bf16") => "tessera_gqa512_verify_bf16",
        (Mode::Verify, "fp8") => "tessera_gqa512_verify_fp8",
        (Mode::Verify, "nvfp4_g16") => "tessera_gqa512_verify_nvfp4",
        (Mode::Dec16, "f32") => "tessera_gqa512_dec16_f32",
        (Mode::Dec16, "bf16") => "tessera_gqa512_dec16_bf16",
        (Mode::Dec16, "fp8") => "tessera_gqa512_dec16_fp8",
        (Mode::Dec16, "nvfp4_g16") => "tessera_gqa512_dec16_nvfp4",
        _ => return None,
    };
    let prefix = match (x_bf16, y_bf16) {
        (false, false) => return Some(base),
        (true, false) => "bf16x_",
        (false, true) => "bf16y_",
        (true, true) => "bf16xy_",
    };
    Some(tessera_lower::prefixed(prefix, base))
}

fn g512_fixed(
    entry: &'static str,
    defs: impl IntoIterator<Item = (&'static str, usize)>,
) -> Source {
    let text = cuda_prefixed(gqa512_source(), defs);
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

fn pick_splits(groups: usize, seen: usize, tune: Gqa512Tune<'_>) -> usize {
    if let Some(n) = tune.splits() {
        return n;
    }
    if seen < 256 {
        return 1;
    }
    let cap = tune.split_cap();
    if let Some(wave) = tune.split_wave() {
        return wave_splits(groups, seen, wave, cap, tune.split_min_keys());
    }
    let goal: usize = if seen >= 2048 { 192 } else { 128 };
    goal.div_ceil(groups.max(1))
        .clamp(1, (seen / 64).clamp(1, cap))
}

/// Split-K GQA decode and verify kernel for D=512.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_gqa512_decode",
    sizes = [self.rows.most(), self.keys.most(), self.heads, self.kv_heads, self.splits],
    work = self.rows.most() * self.heads * self.seen() * WIDTH,
    guess = GUESS * 0.5,
    accepts = dec_accepts,
    emits = dec_emits,
    needs = needs(Backend::Cuda, self.mode.smem(), self.mode.threads()),
    order = Order::PerConfig,
    source = dec_source(self),
    launches = dec_launches,
    load = dec_load,
    load_key = load_key(((self.mode, self.rows, self.keys, self.heads, self.kv_heads, self.context), (self.kept.name(), self.is_index, self.sink_mode, self.scale.to_bits(), self.window, self.splits), (self.min_blocks, self.fast_exp2, self.x_bf16, self.y_bf16, self.kv_form.name(), self.entry))),
)]
struct Gqa512Decode {
    mode: Mode,
    rows: Extent,
    keys: Extent,
    context: usize,
    heads: usize,
    kv_heads: usize,
    kept: &'static dyn Layout,
    is_index: bool,
    sink_mode: usize,
    scale: f32,
    window: (usize, usize),
    splits: usize,
    min_blocks: Option<u32>,
    fast_exp2: bool,
    x_bf16: bool,
    y_bf16: bool,
    kv_form: &'static dyn Stored,
    entry: &'static str,
}

impl Gqa512Decode {
    fn seen(&self) -> usize {
        let span = self
            .window
            .0
            .saturating_add(self.window.1)
            .saturating_add(1);
        self.keys.most().min(span).max(1)
    }
}

fn dec_accepts(k: &Gqa512Decode, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.x_bf16, form),
        1 | 2 => form.name() == k.kv_form.name(),
        3 | 4 => form.name() == "u32",
        5 => k.sink_mode == 0 || form.name() == F32_FORM.name(),
        _ => false,
    }
}

fn dec_emits(k: &Gqa512Decode, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn dec_source(k: &Gqa512Decode) -> Source {
    let mut defs: Vec<(&'static str, usize)> = k
        .min_blocks
        .map(|v| (k.mode.bound_def(), v as usize))
        .into_iter()
        .collect();
    if !k.fast_exp2 {
        defs.push(("G512_FAST_EXP2", 0));
    }
    g512_fixed(k.entry, io_defs(defs, k.x_bf16, k.y_bf16, false))
}

fn dec_load(k: &Gqa512Decode, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let rblocks = k.mode.row_groups(rows);
    let seen = k.seen();
    let gqa = k.heads / k.kv_heads;
    let gc = match k.mode {
        Mode::Dec4 => 4,
        Mode::Dec8 => 8,
        Mode::Verify => 2,
        Mode::Dec16 => 16,
    };
    let passes = gqa.div_ceil(gc);
    let groups = rblocks * k.kv_heads * k.splits;
    let q_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * rows * k.heads * WIDTH) as f64;
    let kv_bytes = (2 * passes * k.kv_form.bytes(rblocks * seen * k.kv_heads * WIDTH)) as f64;
    let out_stride = if k.splits == 1 {
        WIDTH
    } else {
        k.splits * STRIDE
    };
    let mut load = Load {
        threads: groups * k.mode.threads(),
        group: k.mode.threads(),
        trips: seen.div_ceil(4 * k.splits).max(1) as f64,
        reads: vec![kv_bytes, q_bytes],
        written: (y_elem * rows * k.heads * out_stride) as f64,
        flight: 1024.0,
        group_bytes: k.mode.smem() as f64,
        ..Load::default()
    };
    let per_row = rows.div_ceil(rblocks);
    load.trip.float = (2 * per_row * gqa * WIDTH * 4) as f64 / k.mode.threads() as f64;
    Some(load)
}

// Decode inserts the split count before the mask.
macro_rules! attention_args {
    ($k:ident, $step:ident, $sink:expr $(, $splits:expr)?) => {{
        use tessera_lower::Arg;
        let table = $step.kept_for($k.kept, $k.is_index).unwrap_or_else(|| $step.read(3));
        vec![
            $step.read(0),
            $step.read(1),
            $step.read(2),
            $step.read(3),
            $step.read(4),
            $step.read(5),
            table,
            $step.out(),
            Arg::KeptHost($step.reads[1]),
            Arg::KeptHost($step.reads[2]),
            Arg::value(&$k.scale),
            Arg::size($k.rows),
            Arg::size($k.keys),
            Arg::count($k.context),
            Arg::count($k.heads),
            Arg::count($k.kv_heads),
            $(Arg::count($splits),)?
            Arg::count($k.window.0),
            Arg::count($k.window.1),
            Arg::count(tessera_cuda_attention::page_shift($k.kept)),
            Arg::count($sink),
        ]
    }};
}
pub(super) use attention_args;

fn dec_launches(k: &Gqa512Decode, step: &Step) -> Vec<Launch> {
    let sink = if k.splits > 1 { 0 } else { k.sink_mode };
    let args = attention_args!(k, step, sink, k.splits);
    let across = k.mode.row_groups(k.rows.most()) * k.kv_heads * k.splits;
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down: 1,
            threads: k.mode.threads(),
        },
    }]
}

/// Reduction of split-K D=512 decode partials.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_gqa512_merge",
    sizes = [self.lists.most(), WIDTH, self.splits],
    work = self.lists.most() * WIDTH * self.splits,
    guess = GUESS * 0.5,
    accepts = merge_accepts,
    emits = io_match(self.y_bf16, form),
    needs = needs(Backend::Cuda, 0, MERGE_THREADS),
    order = Order::PerConfig,
    source = merge_source(self),
    launches = merge_launches,
    load = merge_load,
    load_key = load_key((self.lists, self.heads, self.splits, self.sink_mode, self.min_blocks, self.fast_exp2, self.y_bf16)),
)]
struct Gqa512Merge {
    lists: Extent,
    heads: usize,
    splits: usize,
    sink_mode: usize,
    min_blocks: Option<u32>,
    fast_exp2: bool,
    y_bf16: bool,
}

fn merge_accepts(k: &Gqa512Merge, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == F32_FORM.name(),
        1 => k.sink_mode == 0 || form.name() == F32_FORM.name(),
        _ => false,
    }
}

fn merge_source(k: &Gqa512Merge) -> Source {
    let mut defs: Vec<(&'static str, usize)> = k
        .min_blocks
        .map(|v| ("G512_MERGE_MIN_BLOCKS", v as usize))
        .into_iter()
        .collect();
    if !k.fast_exp2 {
        defs.push(("G512_FAST_EXP2", 0));
    }
    let entry = if k.y_bf16 {
        "bf16_tessera_gqa512_merge"
    } else {
        "tessera_gqa512_merge"
    };
    g512_fixed(entry, io_defs(defs, false, k.y_bf16, false))
}

fn merge_load(k: &Gqa512Merge, _: usize) -> Option<Load> {
    let lists = k.lists.most().max(1);
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    Some(Load {
        threads: lists * MERGE_THREADS,
        group: MERGE_THREADS,
        trips: k.splits as f64,
        reads: vec![(4 * lists * k.splits * STRIDE) as f64],
        written: (y_elem * lists * WIDTH) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn merge_launches(k: &Gqa512Merge, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::size(k.lists),
            Arg::count(k.heads),
            Arg::count(k.splits),
            Arg::count(k.sink_mode),
        ],
        shape: Shape::Grid {
            across: k.lists.most(),
            down: 1,
            threads: MERGE_THREADS,
        },
    }]
}

pub(super) fn geometry<'a>(tree: &'a Tree, at: T) -> Option<(&'a Attend, KeptSpan, usize, usize)> {
    let node = tree.node(at);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.ragged || a.picked || a.tree || a.rel_bias || a.slot_bias {
        return None;
    }
    let (k, v) = (node.args[1], node.args[2]);
    let &[seqs, most, kv_heads, WIDTH] = &tree.node(k).shape[..] else {
        return None;
    };
    if tree.node(v).shape.last() != Some(&WIDTH) {
        return None;
    }
    let span = parse_span(tree, true, &node.args, seqs, most, Some(WIDTH), true)?;
    if span.rows == 0 || kv_heads == 0 || !span.heads.is_multiple_of(kv_heads) {
        return None;
    }
    Some((a, span, most, kv_heads))
}

pub(super) fn page_pool(tree: &Tree, k: T, v: T) -> Result<bool, String> {
    let (Term::Op(Op::Append(ki)), Term::Op(Op::Append(vi))) =
        (&tree.node(k).term, &tree.node(v).term)
    else {
        return Ok(false);
    };
    let sparse = tree.is_sparse_kept(*ki);
    if sparse != tree.is_sparse_kept(*vi) {
        return Err("D=512 key and value use different page pools".into());
    }
    Ok(!sparse)
}

fn g512_check(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let (a, span, most, kv_heads) = geometry(tree, at)?;
    let node = tree.node(at);
    let (q, k, v) = (node.args[0], node.args[1], node.args[2]);
    let tune = Gqa512Tune::at(&tree.knobs, plan_target(tree, span.rows));
    let max_rows = tune.max_rows();
    if span.rows >= max_rows {
        return Some(Err(format!("rows {} outside 1..{max_rows}", span.rows)));
    }
    let (q_form, y_form) = (tree.node(q).form, node.form);
    let (kv_form, v_form) = (kv_read(tree.node(k).form), kv_read(tree.node(v).form));
    if let Err(e) = io_forms("gqa512", [q_form, y_form, kv_form, v_form]) {
        return Some(Err(e));
    }
    let (sinks, sink_mode) = match a.sinks_arg() {
        Some(si) => {
            let s = node.args[si];
            if tree.node(s).form.name() != F32_FORM.name() {
                return Some(Err("gqa512 sinks require f32".into()));
            }
            (s, 1 + usize::from(tree.node(s).shape.len() > 1))
        }
        None => (q, 0),
    };
    let is_index = match page_pool(tree, k, v) {
        Ok(index) => index,
        Err(e) => return Some(Err(e)),
    };
    let segments = tree
        .size(DimName::Segments)
        .map_or(1, |n| n as usize)
        .clamp(1, span.rows);
    let slot_rows = span.rows.div_ceil(segments);
    let gqa = span.heads / kv_heads;
    let mode = if gqa > 8 && tune.dec16() != 0 {
        Mode::Dec16
    } else if span.rows > 1 && slot_rows > 1 {
        Mode::Verify
    } else if gqa > 4 {
        Mode::Dec8
    } else {
        Mode::Dec4
    };
    let (before, after) = a.mask.window(most);
    let window = (before.min(u32::MAX as usize), after.min(u32::MAX as usize));
    let seen = span
        .keys
        .most()
        .min(window.0.saturating_add(window.1).saturating_add(1))
        .max(1);
    let rblocks = mode.row_groups(span.rows);
    let groups = rblocks * kv_heads;
    let splits = pick_splits(groups, seen, tune);
    let Some(lists) = span.rows.checked_mul(span.heads) else {
        return Some(Err("gqa512 output lists overflow".into()));
    };
    let u32_max = u32::MAX as usize;
    if lists > u32_max
        || groups.saturating_mul(splits) > u32_max
        || span.keys.most() > u32_max
        || span.context > u32_max
    {
        return Some(Err("gqa512 geometry exceeds u32 launch bounds".into()));
    }
    let (x_bf16, y_bf16) = (q_form.name() == "bf16", y_form.name() == "bf16");
    let dec_y_bf16 = splits == 1 && y_bf16;
    let Some(entry) = g512_entry(mode, kv_form.name(), x_bf16, dec_y_bf16) else {
        return Some(Err(format!(
            "gqa512 kv form {} (supports f32, bf16, fp8, nvfp4_g16)",
            kv_form.name()
        )));
    };
    let exact = tree.compute_at(at) == Compute::Exact;
    let fast_exp2 = !exact && tune.fast_exp2() != 0;
    let rows_ext = tree.node(q).extents[0];
    let lists_ext = rows_ext.times(span.heads);
    let dec = Gqa512Decode {
        mode,
        rows: rows_ext,
        keys: span.keys,
        context: span.context,
        heads: span.heads,
        kv_heads,
        kept: span.kept,
        is_index,
        sink_mode,
        scale: a.scale,
        window,
        splits,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        fast_exp2,
        x_bf16,
        y_bf16: dec_y_bf16,
        kv_form,
        entry,
    };
    let reads = [
        Read::Node(q),
        Read::Node(k),
        Read::Node(v),
        Read::Node(span.slots),
        Read::Node(span.positions),
        Read::Node(sinks),
    ];
    if splits == 1 {
        return Some(Ok(vec![Draft::new(dec, reads, lists * WIDTH)]));
    }
    let merge = Gqa512Merge {
        lists: lists_ext,
        heads: span.heads,
        splits,
        sink_mode,
        min_blocks: tune.merge_min_blocks().map(|v| v as u32),
        fast_exp2,
        y_bf16,
    };
    Some(Ok(vec![
        Draft::new(dec, reads, lists * splits * STRIDE),
        Draft::new(merge, [Read::Draft(0), Read::Node(sinks)], lists * WIDTH),
    ]))
}

cuda_rule!("fast_gqa512_decode", check = g512_check);
