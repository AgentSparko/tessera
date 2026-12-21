//! CUDA listed GQA-256 rules and D=512 GQA decode and prefill.

mod flash512;
mod gqa512;

use tessera_cuda_attention::{
    MLA_COMMON_CUH, io_forms, io_match, page_shift, parse_span, plain_io,
};

use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Compute, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step,
    T, Term, Tree,
};

const LOCAL: &[(&str, &str)] = &[("mla_common.cuh", MLA_COMMON_CUH)];
const GQA256_WIDTH: usize = 256;
const GQA256_STRIDE: usize = GQA256_WIDTH + 4;
const GQA256_SMEM: usize = 22_016;
const GQA256_FP8_SMEM: usize = 20_016;
const GQA256_FP8_MMA_SMEM: usize = 19_504;
const GQA256_NVFP4_SMEM: usize = 29_232;
const GQA256_F32_FP8_SMEM: usize = 8_208;
const GQA256_F32_SMEM: usize = 16_400;
const GQA256_THREADS: usize = 256;
const GQA256_FP8_TILE: usize = 32;
const GQA256_REDUCE_THREADS: usize = 128;
const GQA256_F32_MIN_GROUPS: usize = 32;

tessera_device::device_module!(gqa256_source = Cuda("gqa256.cu", include_str!("gqa256.cu"), LOCAL));
tessera_device::device_module!(
    gqa256_f32_source = Cuda("gqa256_f32.cu", include_str!("gqa256_f32.cu"), LOCAL)
);

tessera_lower::knob_table! {
    kernel "fast_gqa256_attend" as Bf16Tune;
    splits, knob 1..=32, unset;
    split_goal, knob 1..=2048, unset;
    split_cap = 32, knob 1..=32;
    split_wave, knob 1..=512, unset;
    split_min_keys = 0, knob 0..=4096;
    min_blocks, knob 1..=4, unset;
    bf16_min_blocks, knob 1..=4, unset;
    nvfp4_min_blocks, knob 1..=4, unset;
    reduce_min_blocks, knob 1..=8, unset;
    fp8_mma = 0, knob 0..=1;
    bf16_kv_l1 = 0, knob 0..=1;
    split_wave = 192, chip "sm_121";
    split_cap = 16, chip "sm_121";
    split_min_keys = 128, chip "sm_121";
    bf16_min_blocks = 3, chip "sm_121";
    nvfp4_min_blocks = 2, rows 1..=8, chip "sm_121";
    bf16_kv_l1 = 1, chip "sm_121";
    fp8_mma = 1, rows 64..=u64::MAX, chip "sm_120";
}

tessera_lower::knob_table! {
    kernel "fast_gqa256_f32_attend" as ExactTune;
    min_blocks, knob 1..=4, unset;
    min_groups = GQA256_F32_MIN_GROUPS, knob 1..=2048;
    fp8_predecode = 0, knob 0..=1;
    fp8_predecode = 1, chip "sm_70";
}

#[derive(Clone, Copy)]
struct GqaKnobs {
    splits: Option<usize>,
    split_goal: Option<usize>,
    split_cap: usize,
    split_wave: Option<usize>,
    split_min_keys: usize,
    min_blocks: Option<usize>,
    bf16_min_blocks: Option<usize>,
    nvfp4_min_blocks: Option<usize>,
    min_groups: usize,
    reduce_min_blocks: Option<usize>,
    fp8_mma: bool,
    fp8_predecode: bool,
    bf16_kv_l1: bool,
}

impl GqaKnobs {
    fn at(tree: &Tree, rows: usize, exact: bool) -> Self {
        let target = tessera_lower::plan_target(tree, rows);
        if exact {
            let t = ExactTune::at(&tree.knobs, target);
            Self {
                splits: Some(1),
                split_goal: None,
                split_cap: 1,
                split_wave: None,
                split_min_keys: 0,
                min_blocks: t.min_blocks(),
                bf16_min_blocks: None,
                nvfp4_min_blocks: None,
                min_groups: t.min_groups(),
                reduce_min_blocks: None,
                fp8_mma: false,
                fp8_predecode: t.fp8_predecode() != 0,
                bf16_kv_l1: false,
            }
        } else {
            let t = Bf16Tune::at(&tree.knobs, target);
            Self {
                splits: t.splits(),
                split_goal: t.split_goal(),
                split_cap: t.split_cap(),
                split_wave: t.split_wave(),
                split_min_keys: t.split_min_keys(),
                min_blocks: t.min_blocks(),
                bf16_min_blocks: t.bf16_min_blocks(),
                nvfp4_min_blocks: t.nvfp4_min_blocks(),
                min_groups: 1,
                reduce_min_blocks: t.reduce_min_blocks(),
                fp8_mma: t.fp8_mma() != 0,
                fp8_predecode: false,
                bf16_kv_l1: t.bf16_kv_l1() != 0,
            }
        }
    }
}

fn gqa256_entry(exact: bool, kv: &str, x_bf16: bool, y_bf16: bool) -> Option<&'static str> {
    let base = match (exact, kv) {
        (false, "fp8") => "tessera_gqa256_attend_fp8",
        (false, "bf16") => "tessera_gqa256_attend_bf16",
        (false, "f32") => "tessera_gqa256_attend_f32",
        (false, "nvfp4_g16") => "tessera_gqa256_attend_nvfp4",
        (true, "fp8") => "tessera_gqa256_f32_fp8",
        (true, "bf16") => "tessera_gqa256_f32_bf16",
        (true, "f32") => "tessera_gqa256_f32_f32",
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

fn gqa256_splits(groups: usize, picks: usize, tile: usize, tune: GqaKnobs) -> usize {
    let max_tiles = picks.div_ceil(tile).max(1);
    if let Some(n) = tune.splits {
        return n.min(max_tiles);
    }
    let cap = tune.split_cap.min(max_tiles);
    if let Some(goal) = tune.split_goal {
        return goal.div_ceil(groups.max(1)).next_power_of_two().min(cap);
    }
    if let Some(wave) = tune.split_wave {
        return tessera_cuda_attention::wave_splits(groups, picks, wave, cap, tune.split_min_keys);
    }
    let ends: &[usize] = &[16, 32, 64, 128];
    (1usize << ends.iter().filter(|&&end| groups <= end).count()).min(cap)
}

fn gqa256_fixed(
    base: &'static str,
    entry: &'static str,
    defs: impl IntoIterator<Item = (&'static str, usize)>,
) -> Source {
    let text = tessera_device::cuda_prefixed(base, defs);
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

/// Grouped-Q split-K listed attention for head dimension 256.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.exact { "fast_gqa256_f32_attend" } else { "fast_gqa256_attend" },
    sizes = [self.rows.most(), self.heads, self.kv_heads, self.keys.most(), self.picks, self.splits],
    work = self.rows.most() * self.heads * self.picks * GQA256_WIDTH,
    accepts = gqa256_accepts,
    emits = gqa256_emits,
    needs = gqa256_needs(self),
    order = Order::PerConfig,
    source = gqa256_attn_source(self),
    launches = gqa256_launches,
    load = gqa256_load,
    load_key = tessera_lower::load_key(((self.exact, self.rows, self.queries, self.heads, self.kv_heads, self.keys, self.context), (self.kept.name(), self.is_index, self.picks, self.ragged, self.has_sinks, self.scale.to_bits()), (self.window, self.splits, self.min_blocks, self.fp8_mma, self.fp8_predecode, self.kv_l1, self.x_bf16, self.y_bf16, self.kv_form.name(), self.entry))),
    unproven,
)]
struct FastGqa256 {
    exact: bool,
    rows: Extent,
    queries: usize,
    heads: usize,
    kv_heads: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    is_index: bool,
    picks: usize,
    ragged: bool,
    has_sinks: bool,
    scale: f32,
    window: (usize, usize),
    splits: usize,
    min_blocks: Option<u32>,
    fp8_mma: bool,
    fp8_predecode: bool,
    kv_l1: bool,
    x_bf16: bool,
    y_bf16: bool,
    kv_form: &'static dyn Stored,
    entry: &'static str,
}

fn gqa256_tile(exact: bool, kv: &str) -> usize {
    match (exact, kv) {
        (true, "f32") => 8,
        (false, "fp8" | "nvfp4_g16") => GQA256_FP8_TILE,
        _ => 16,
    }
}

impl FastGqa256 {
    fn hgroups(&self) -> usize {
        self.kv_heads * (self.heads / self.kv_heads).div_ceil(16)
    }

    fn tile_keys(&self) -> usize {
        gqa256_tile(self.exact, self.kv_form.name())
    }

    fn smem(&self) -> usize {
        match (self.exact, self.kv_form.name()) {
            (false, "fp8") if self.fp8_mma => GQA256_FP8_MMA_SMEM,
            (false, "fp8") => GQA256_FP8_SMEM,
            (false, "nvfp4_g16") => GQA256_NVFP4_SMEM,
            (false, _) => GQA256_SMEM,
            (true, "fp8") if self.fp8_predecode => GQA256_F32_SMEM,
            (true, "fp8") => GQA256_F32_FP8_SMEM,
            (true, _) => GQA256_F32_SMEM,
        }
    }
}

fn gqa256_accepts(k: &FastGqa256, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.x_bf16, form),
        1 | 2 => form.name() == k.kv_form.name(),
        3 => form.name() == "u32",
        4 | 5 => !k.ragged || form.name() == "u32",
        6 => io_match(!k.has_sinks && k.x_bf16, form),
        _ => false,
    }
}

fn gqa256_emits(k: &FastGqa256, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn gqa256_needs(k: &FastGqa256) -> Needs {
    Needs {
        fp16_tile: !k.exact,
        mxfp8_tile: k.fp8_mma,
        ..needs(Backend::Cuda, k.smem(), GQA256_THREADS)
    }
}

fn gqa256_attn_source(k: &FastGqa256) -> Source {
    let (base, key) = match (k.exact, k.kv_form.name()) {
        (true, _) => (gqa256_f32_source(), "GQA256_F32_MIN_BLOCKS"),
        (false, "fp8") => (gqa256_source(), "GQA256_FP8_MIN_BLOCKS"),
        (false, "nvfp4_g16") => (gqa256_source(), "GQA256_NVFP4_MIN_BLOCKS"),
        (false, _) => (gqa256_source(), "GQA256_MIN_BLOCKS"),
    };
    let mut defs: Vec<(&'static str, usize)> = k
        .min_blocks
        .map(|v| (key, v as usize))
        .into_iter()
        .collect();
    if k.fp8_mma {
        defs.push(("GQA256_FP8_MMA", 1));
    }
    if k.fp8_predecode {
        defs.push(("GQA256_F32_FP8_PREDECODE", 1));
    }
    if k.kv_l1 {
        defs.push(("ATTN_CP_CA", 1));
    }
    gqa256_fixed(base, k.entry, io_defs(defs, k.x_bf16, k.y_bf16, false))
}

fn gqa256_load(k: &FastGqa256, _: usize) -> Option<Load> {
    let rows = k.rows.most();
    let groups = rows * k.hgroups() * k.splits;
    let seen = k.picks.min(k.keys.most()).max(1);
    let q_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * rows * k.heads * GQA256_WIDTH) as f64;
    let kv_mul = 2 * (k.heads / k.kv_heads).div_ceil(16);
    let kv_bytes = (kv_mul * k.kv_form.bytes(rows * seen * k.kv_heads * GQA256_WIDTH)) as f64;
    let out_stride = match k.splits {
        1 => GQA256_WIDTH,
        s => s * GQA256_STRIDE,
    };
    let out_bytes = (y_elem * rows * k.heads * out_stride) as f64;
    Some(Load {
        threads: groups * GQA256_THREADS,
        group: GQA256_THREADS,
        trips: seen.div_ceil(k.tile_keys() * k.splits) as f64,
        reads: vec![kv_bytes, q_bytes],
        written: out_bytes,
        flight: 1024.0,
        ..Load::default()
    })
}

fn gqa256_launches(k: &FastGqa256, step: &Step) -> Vec<Launch> {
    let table = step
        .kept_for(k.kept, k.is_index)
        .unwrap_or_else(|| step.read(3));
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.out(),
        Arg::value(&k.scale),
        Arg::size(k.rows),
        Arg::count(k.queries),
        Arg::size(k.keys),
    ];
    args.extend(
        [
            k.context,
            k.heads,
            k.kv_heads,
            k.picks,
            usize::from(k.ragged),
            k.window.0,
            k.window.1,
            k.splits,
        ]
        .into_iter()
        .map(Arg::count),
    );
    args.push(table);
    args.push(Arg::count(page_shift(k.kept)));
    args.push(Arg::count(usize::from(k.has_sinks)));
    args.push(Arg::KeptHost(step.reads[1]));
    args.push(Arg::KeptHost(step.reads[2]));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.splits,
            down: k.rows.most() * k.hgroups(),
            threads: GQA256_THREADS,
        },
    }]
}

/// Warp-level reduction of split-K GQA-256 partials.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_gqa256_reduce",
    sizes = [self.lists.most(), self.splits, GQA256_WIDTH],
    work = self.lists.most() * self.splits * GQA256_WIDTH,
    accepts = gqa256_red_accepts,
    emits = gqa256_red_emits,
    needs = gqa256_red_needs(self),
    order = Order::PerConfig,
    source = gqa256_red_source(self),
    launches = gqa256_red_launches,
    load = gqa256_red_load,
    load_key = tessera_lower::load_key((self.lists, self.splits, self.min_blocks, self.y_bf16)),
    unproven,
)]
struct FastGqa256Reduce {
    lists: Extent,
    splits: usize,
    min_blocks: Option<u32>,
    y_bf16: bool,
}

fn gqa256_red_accepts(_: &FastGqa256Reduce, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn gqa256_red_emits(r: &FastGqa256Reduce, form: &dyn Stored) -> bool {
    io_match(r.y_bf16, form)
}

fn gqa256_red_needs(_: &FastGqa256Reduce) -> Needs {
    needs(Backend::Cuda, 0, GQA256_REDUCE_THREADS)
}

fn gqa256_red_source(r: &FastGqa256Reduce) -> Source {
    let def = r
        .min_blocks
        .map(|v| ("GQA256_REDUCE_MIN_BLOCKS", v as usize));
    let entry = if r.y_bf16 {
        "bf16_tessera_gqa256_reduce"
    } else {
        "tessera_gqa256_reduce"
    };
    gqa256_fixed(gqa256_source(), entry, io_defs(def, false, r.y_bf16, false))
}

fn gqa256_red_load(r: &FastGqa256Reduce, _: usize) -> Option<Load> {
    let lists = r.lists.most();
    let blocks = lists.div_ceil(GQA256_REDUCE_THREADS / 32);
    let y_elem = if r.y_bf16 { 2 } else { 4 };
    Some(Load {
        threads: blocks * GQA256_REDUCE_THREADS,
        group: GQA256_REDUCE_THREADS,
        trips: r.splits as f64,
        reads: vec![(4 * lists * r.splits * GQA256_STRIDE) as f64],
        written: (y_elem * lists * GQA256_WIDTH) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn gqa256_red_launches(r: &FastGqa256Reduce, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::size(r.lists),
            Arg::count(r.splits),
        ],
        shape: Shape::Grid {
            across: r.lists.most().div_ceil(GQA256_REDUCE_THREADS / 32),
            down: 1,
            threads: GQA256_REDUCE_THREADS,
        },
    }]
}

/// Lowers listed `Op::Attend` (`D=256`) to CUDA GQA.
fn check_gqa256_mode(tree: &Tree, at: T, exact: bool) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.picked || a.rel_bias || a.tree || a.slot_bias {
        return None;
    }
    let (q, k, v) = (node.args[0], node.args[1], node.args[2]);
    let &[seqs, most, kv_heads, GQA256_WIDTH] = &tree.node(k).shape[..] else {
        return None;
    };
    if tree.node(v).shape.last() != Some(&GQA256_WIDTH) {
        return None;
    }
    let span = parse_span(
        tree,
        a.ragged,
        &node.args,
        seqs,
        most,
        Some(GQA256_WIDTH),
        true,
    )?;
    if span.rows == 0 || kv_heads == 0 || !span.heads.is_multiple_of(kv_heads) {
        return None;
    }
    if !a.ragged && a.mask.causal() && span.queries > most {
        return None;
    }
    let ids = node.args[a.ids_arg()?];
    let picks = *tree.node(ids).shape.last()?;
    if picks == 0 {
        return None;
    }
    let want_compute = if exact { Compute::Exact } else { Compute::Bf16 };
    if tree.compute_at(at) != want_compute {
        return Some(Err(format!(
            "cuda gqa256 requires {want_compute:?} compute"
        )));
    }
    let gqa = span.heads / kv_heads;
    if exact && gqa < 2 {
        return Some(Err(format!("gqa={gqa} (requires at least 2)")));
    }
    let (q_form, y_form) = (tree.node(q).form, node.form);
    let kv_form = tree.node(k).form;
    if let Err(e) = io_forms("gqa256", [q_form, y_form, kv_form, tree.node(v).form]) {
        return Some(Err(e));
    }
    let sinks = match a.sinks_arg() {
        Some(si) => {
            let s = node.args[si];
            if tree.node(s).shape.len() > 1 {
                return None;
            }
            if !plain_io(tree.node(s).form) {
                return Some(Err("gqa256 sinks require f32 or bf16".into()));
            }
            s
        }
        None => q,
    };
    let hgroups = kv_heads * gqa.div_ceil(16);
    let Some(groups) = span.rows.checked_mul(hgroups) else {
        return Some(Err("gqa256 grid rows overflow".into()));
    };
    let Some(lists) = span.rows.checked_mul(span.heads) else {
        return Some(Err("gqa256 output lists overflow".into()));
    };
    let tune = GqaKnobs::at(tree, span.rows, exact);
    if groups < tune.min_groups {
        return Some(Err(format!(
            "gqa256 groups={groups} (requires at least {})",
            tune.min_groups
        )));
    }
    let tile = gqa256_tile(exact, kv_form.name());
    let splits = gqa256_splits(groups, picks, tile, tune);
    let tile_u64 = tile as u64;
    let span_u64 = u64::try_from(picks)
        .ok()
        .and_then(|p| p.checked_add(tile_u64 - 1))
        .and_then(|n| (n / tile_u64).div_ceil(splits as u64).checked_mul(tile_u64))
        .and_then(|per| per.checked_mul(splits as u64));
    let u32_max = u32::MAX as usize;
    let fits_u32 = span_u64.is_some_and(|end| end <= (u32::MAX as u64) - tile_u64)
        && lists <= u32_max
        && groups <= u32_max
        && span.queries <= u32_max
        && span.keys.most() <= u32_max
        && span.context <= u32_max;
    if !fits_u32 {
        return Some(Err("gqa256 geometry exceeds u32 launch bounds".into()));
    }
    let (x_bf16, y_bf16) = (q_form.name() == "bf16", y_form.name() == "bf16");
    let attend_y_bf16 = splits == 1 && y_bf16;
    let Some(entry) = gqa256_entry(exact, kv_form.name(), x_bf16, attend_y_bf16) else {
        return Some(Err(format!(
            "gqa256 kv form {} (supports fp8, bf16, f32, nvfp4_g16)",
            kv_form.name()
        )));
    };
    let is_index = match (&tree.node(k).term, &tree.node(v).term) {
        (Term::Op(Op::Append(ki)), Term::Op(Op::Append(vi))) => {
            let (ks, vs) = (tree.is_sparse_kept(*ki), tree.is_sparse_kept(*vi));
            if ks != vs {
                return Some(Err("gqa256 key and value use different page pools".into()));
            }
            !ks
        }
        _ => false,
    };
    let rows_ext = if a.ragged {
        tree.node(q).extents[0]
    } else {
        let (se, qe) = (tree.node(q).extents[0], tree.node(q).extents[1]);
        if qe.runtime() {
            return None;
        }
        se.times(span.queries)
    };
    let lists_ext = rows_ext.times(span.heads);
    let (before, after) = a.mask.window(most);
    let window = (before.min(u32::MAX as usize), after.min(u32::MAX as usize));
    let is_bf16 = !exact && kv_form.name() == "bf16";
    let is_nvfp4 = !exact && kv_form.name() == "nvfp4_g16";
    let min_blocks = tune
        .min_blocks
        .or_else(|| is_bf16.then_some(tune.bf16_min_blocks).flatten())
        .or_else(|| is_nvfp4.then_some(tune.nvfp4_min_blocks).flatten())
        .map(|v| v as u32);
    let attend = FastGqa256 {
        exact,
        rows: rows_ext,
        queries: span.queries,
        heads: span.heads,
        kv_heads,
        keys: span.keys,
        context: span.context,
        kept: span.kept,
        is_index,
        picks,
        ragged: a.ragged,
        has_sinks: a.sinks,
        scale: a.scale,
        window,
        splits,
        min_blocks,
        fp8_mma: !exact && kv_form.name() == "fp8" && tune.fp8_mma,
        fp8_predecode: exact && kv_form.name() == "fp8" && tune.fp8_predecode,
        kv_l1: is_bf16 && tune.bf16_kv_l1,
        x_bf16,
        y_bf16: attend_y_bf16,
        kv_form,
        entry,
    };
    let reads = [
        Read::Node(q),
        Read::Node(k),
        Read::Node(v),
        Read::Node(ids),
        Read::Node(span.slots),
        Read::Node(span.positions),
        Read::Node(sinks),
    ];
    if splits == 1 {
        return Some(Ok(vec![Draft::new(attend, reads, lists * GQA256_WIDTH)]));
    }
    let reduce = FastGqa256Reduce {
        lists: lists_ext,
        splits,
        min_blocks: tune.reduce_min_blocks.map(|v| v as u32),
        y_bf16,
    };
    Some(Ok(vec![
        Draft::new(attend, reads, lists * splits * GQA256_STRIDE),
        Draft::new(reduce, [Read::Draft(0)], lists * GQA256_WIDTH),
    ]))
}

fn check_gqa256(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_gqa256_mode(tree, at, false)
}

fn check_gqa256_f32(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_gqa256_mode(tree, at, true)
}

cuda_rule!("fast_gqa256_attend", check = check_gqa256);
cuda_rule!("fast_gqa256_f32_attend", check = check_gqa256_f32);
