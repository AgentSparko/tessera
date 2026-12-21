//! Split-width radix top-k for wide rows on CUDA and ROCm.

use tessera_device::Backend;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree, load_key,
    module::LANES, sites,
};

const MAX_SPLITS: usize = 64;
/// The route kernels take each smaller `k`.
const MIN_K: usize = 33;
const MIN_WIDTH: usize = 4096;
const MIN_ROW_ROWS: usize = 64;
const MIN_ROW_WIDTH: usize = 16_384;
/// Thread groups one launch aims for.
const TARGET_GROUPS: usize = 128;
/// The most splits the target gives.
const TARGET_SPLITS: usize = 32;
/// Entries each split holds at least.
const SPLIT_WIDTH: usize = 2048;
/// Tie words the load estimate counts.
const TIE_WORDS: usize = 2048;

tessera_lower::knob_table! {
    kernel "fast_top_k" as PlanTune;
    target_ctas = TARGET_GROUPS, knob 1..=1024;
    small_target_ctas, knob 1..=1024, unset;
    splits, knob 1..=MAX_SPLITS as u64, dynamic;
    target_splits = TARGET_SPLITS, knob 1..=MAX_SPLITS as u64;
    min_width = MIN_WIDTH, knob 1024..=1_048_576;
    min_row_width = MIN_ROW_WIDTH, knob 1024..=1_048_576;
    min_row_rows = MIN_ROW_ROWS, knob 1..=1024;
    row_max_width = 0, knob 0..=1_048_576;
    mid_row_max_width = 0, knob 0..=1_048_576;
    row_wide_min_width = 0, knob 0..=1_048_576;
    row_wide_max_rows = 0, knob 0..=1024;
    row_full_min_width = 0, knob 0..=1_048_576;
    min_width = 2048, chip "sm_120";
    min_row_width = 2048, chip "sm_120";
    min_row_rows = 1, chip "sm_120";
    row_max_width = 12_288, chip "sm_120";
    mid_row_max_width = 16_384, chip "sm_120";
    row_wide_max_rows = 96, chip "sm_120";
    small_target_ctas = 64, chip "sm_121";
    target_splits = 16, chip "sm_121";
    min_width = 2048, chip "sm_121";
    min_row_width = 2048, chip "sm_121";
    min_row_rows = 1, chip "sm_121";
    row_max_width = 12_288, chip "sm_121";
    mid_row_max_width = 16_384, chip "sm_121";
    row_wide_min_width = 16_384, chip "sm_121";
    row_wide_max_rows = 96, chip "sm_121";
    row_full_min_width = 49_152, chip "sm_121";
}

tessera_lower::knob_table! {
    kernel "rocm_top_k" as RocmPlanTune;
    target_ctas = 64, knob 1..=1024;
    small_target_ctas = 40, knob 1..=1024;
    splits, knob 1..=MAX_SPLITS as u64, dynamic;
    target_splits = TARGET_SPLITS, knob 1..=MAX_SPLITS as u64;
    min_width = 2048, knob 1024..=1_048_576;
    min_row_width = 2048, knob 1024..=1_048_576;
    min_row_rows = 1, knob 1..=1024;
    row_max_width = 8192, knob 0..=1_048_576;
    mid_row_max_width = 16_384, knob 0..=1_048_576;
    row_wide_min_width = 16_384, knob 0..=1_048_576;
    row_wide_max_rows = 0, knob 0..=1024;
    row_full_min_width = 32_768, knob 0..=1_048_576;
    waves_per_eu = 0, knob 0..=16;
}

const ROCM_NAMES: [&str; 6] = [
    "rocm_top_k_hist",
    "rocm_top_k_filter",
    "rocm_top_k",
    "rocm_top_k_row",
    "rocm_top_k_row_wide",
    "rocm_top_k_row_full",
];
const ROCM_ENTRIES: [&str; 6] = [
    "rocm_topk_hist",
    "rocm_topk_filter",
    "rocm_topk_finish",
    "rocm_topk_row",
    "rocm_topk_row_wide",
    "rocm_topk_row_full",
];

tessera_device::device_module!(rocm_src = Rocm("topk.kernel", include_str!("topk.cu")));

tessera_lower::kernel_base! {
    kernel "topk";
    abstract {
        // Names for hist, filter, finish, row, wide and full.
        names: [&'static str; 6],
        entries: [&'static str; 6],
    }
    concrete {
        // Each thread owns eight bins of one digit.
        bins: TOPK_BINS = 2048;
        threads: TOPK_THREADS = 256;
        wide_threads: TOPK_WIDE_THREADS = 512;
        full_threads: TOPK_FULL_THREADS = 1024;
        max_splits: TOPK_MAX_SPLITS = MAX_SPLITS;
        // Tied entries one row keeps in scratch.
        cand_cap: TOPK_CAND_CAP = 65536;
        // Entries the row kernel holds in shared memory.
        row_buf: TOPK_ROW_BUF = 3840;
        max_k: TOPK_MAX_K = 2048;
        // Fewest groups one unit holds, for each kernel.
        hist_groups: TOPK_HIST_GROUPS = 4;
        filter_groups: TOPK_FILTER_GROUPS = 4;
        finish_groups: TOPK_FINISH_GROUPS = 2;
        row_groups: TOPK_ROW_GROUPS = 3;
        wide_groups: TOPK_WIDE_GROUPS = 2;
        full_groups: TOPK_FULL_GROUPS = 1;
    }
}

/// The base sizes its launches and buffers from each value.
const fn required(_: &Port) -> &'static [&'static str] {
    &[
        "bins",
        "threads",
        "wide_threads",
        "full_threads",
        "max_splits",
        "cand_cap",
        "row_buf",
        "max_k",
    ]
}

const HIST: usize = 0;
const FILTER: usize = 1;
const FINISH: usize = 2;
const ROW: usize = 3;
const ROW_WIDE: usize = 4;
const ROW_FULL: usize = 5;

#[derive(Clone, Debug)]
enum Target {
    Cuda(&'static Port, Box<Tune>),
    Rocm { waves_per_eu: usize, bf16: bool },
}

/// One backend's file and its values after knobs.
#[derive(Clone, Debug)]
struct Text {
    target: Target,
}

impl Text {
    fn bins(&self) -> usize {
        match &self.target {
            Target::Cuda(_, t) => t.bins(),
            Target::Rocm { .. } => 2048,
        }
    }

    fn max_splits(&self) -> usize {
        match &self.target {
            Target::Cuda(_, t) => t.max_splits(),
            Target::Rocm { .. } => MAX_SPLITS,
        }
    }

    fn cand_cap(&self) -> usize {
        match &self.target {
            Target::Cuda(_, t) => t.cand_cap(),
            Target::Rocm { .. } => 65536,
        }
    }

    fn row_buf(&self) -> usize {
        match &self.target {
            Target::Cuda(_, t) => t.row_buf(),
            Target::Rocm { .. } => 3840,
        }
    }

    fn max_k(&self) -> usize {
        match &self.target {
            Target::Cuda(_, t) => t.max_k(),
            Target::Rocm { .. } => 2048,
        }
    }

    fn bf16(&self) -> bool {
        matches!(self.target, Target::Rocm { bf16: true, .. })
    }

    fn name(&self, which: usize) -> &'static str {
        match &self.target {
            Target::Cuda(port, _) => port.names[which],
            Target::Rocm { .. } => ROCM_NAMES[which],
        }
    }

    fn key(&self) -> (u8, u64) {
        match &self.target {
            Target::Cuda(_, t) => (0, load_key(**t)),
            Target::Rocm { waves_per_eu, bf16 } => (1, load_key((*waves_per_eu, *bf16))),
        }
    }

    fn threads(&self, which: usize) -> usize {
        match (&self.target, which) {
            (Target::Cuda(_, t), ROW_FULL) => t.full_threads(),
            (Target::Cuda(_, t), ROW_WIDE) => t.wide_threads(),
            (Target::Cuda(_, t), _) => t.threads(),
            (Target::Rocm { .. }, ROW_FULL) => 1024,
            (Target::Rocm { .. }, ROW_WIDE) => 512,
            (Target::Rocm { .. }, _) => 256,
        }
    }

    fn warps(&self, which: usize) -> usize {
        self.threads(which) / LANES
    }

    /// Header words of one candidate row.
    fn header(&self) -> usize {
        4 + 2 * self.max_splits()
    }

    fn cand_stride(&self, k: usize) -> usize {
        self.header() + 2 * k + 2 * self.cand_cap()
    }

    /// Histogram words of each split of `rows`.
    fn hist_words(&self, rows: usize, splits: usize) -> usize {
        rows * splits * self.bins()
    }

    /// The load of one group for each split.
    fn split_load(
        &self,
        which: usize,
        rows: usize,
        width: usize,
        splits: usize,
        read_bytes: &[usize],
        written_words: usize,
    ) -> Option<Load> {
        let trips = self.trips(which, width.div_ceil(splits));
        self.load(
            which,
            rows * splits,
            trips,
            1024.0,
            read_bytes,
            written_words,
        )
    }

    /// Candidate words a typical load moves for `rows`.
    fn cand_words(&self, rows: usize, k: usize) -> usize {
        rows * (self.header() + 2 * k + TIE_WORDS)
    }

    /// Shared words of the kernel `which`.
    fn shared(&self, which: usize) -> usize {
        let (bins, threads, warps) = (self.bins(), self.threads(which), self.warps(which));
        match which {
            HIST => bins,
            FILTER => threads + 2 * warps + 9,
            FINISH => 2 * self.max_k() + bins + warps + 14,
            _ => (2 * self.row_buf()).max(4096) + 2 * warps + 18,
        }
    }

    fn needs(&self, which: usize) -> Needs {
        match &self.target {
            Target::Cuda(port, _) => port
                .module
                .needs(4 * self.shared(which), self.threads(which)),
            Target::Rocm { .. } => {
                // Worst-case static LDS in the compiled ROCm TU.
                let tu = self.shared(ROW_FULL).max(self.shared(FINISH));
                tessera_device::needs(Backend::Rocm, 4 * tu, self.threads(which))
            }
        }
    }

    fn source(&self, which: usize) -> Source {
        match &self.target {
            Target::Cuda(port, tune) => port.source(**tune, port.entries[which]),
            Target::Rocm { waves_per_eu, bf16 } => {
                let defs = [
                    ("TOPK_BINS", 2048),
                    ("TOPK_THREADS", 256),
                    ("TOPK_WIDE_THREADS", 512),
                    ("TOPK_FULL_THREADS", 1024),
                    ("TOPK_MAX_SPLITS", MAX_SPLITS),
                    ("TOPK_CAND_CAP", 65536),
                    ("TOPK_ROW_BUF", 3840),
                    ("TOPK_MAX_K", 2048),
                    ("ROCM_TOPK_WAVES", *waves_per_eu),
                    ("TOPK_BF16", usize::from(*bf16)),
                ];
                Source::rocm(
                    tessera_device::cuda_prefixed(rocm_src(), defs),
                    ROCM_ENTRIES[which],
                )
            }
        }
    }

    fn load(
        &self,
        which: usize,
        groups: usize,
        trips: f64,
        flight: f64,
        read_bytes: &[usize],
        written_words: usize,
    ) -> Option<Load> {
        let group = self.threads(which);
        let mut load = Load {
            threads: groups * group,
            group,
            trips,
            flight,
            written: (4 * written_words) as f64,
            ..Load::default()
        };
        load.reads = read_bytes.iter().map(|&b| b as f64).collect();
        Some(load)
    }

    fn launch(
        &self,
        which: usize,
        step: &Step,
        across: usize,
        down: usize,
        counts: &[usize],
        live: Extent,
    ) -> Vec<Launch> {
        let shape = Shape::grid((across, down), self.threads(which));
        let mut args: Vec<Arg> = (0..step.reads.len()).map(|i| step.read(i)).collect();
        args.push(step.out());
        args.extend(counts.iter().copied().map(Arg::count));
        args.push(Arg::size(live));
        vec![Launch { args, shape }]
    }

    /// Passes over `width` entries, four for each thread.
    fn trips(&self, which: usize, width: usize) -> f64 {
        width.div_ceil(self.threads(which) * 4) as f64
    }
}

/// Input 0 is the score rows, the scratch is u32.
fn rows_then_u32(k: &Topk, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        form.name() == if k.text.bf16() { "bf16" } else { "f32" }
    } else {
        form.name() == "u32"
    }
}

/// One of the file's six kernels, by `stage`.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.text.name(self.stage),
    sizes = self.counts(),
    accepts = rows_then_u32,
    emits = form.name() == "u32",
    work = self.work(),
    needs = self.text.needs(self.stage),
    order = Order::PerConfig,
    source = self.text.source(self.stage),
    launches = topk_launches,
    load = topk_load,
    load_key = load_key((self.stage, self.counts(), self.live, self.text.key())),
    unproven,
)]
struct Topk {
    text: Text,
    stage: usize,
    rows: usize,
    width: usize,
    live: Extent,
    k: usize,
    splits: usize,
    first: usize,
    whole: usize,
}

impl Topk {
    /// The sizes the stage's entry takes, in order.
    fn counts(&self) -> Vec<usize> {
        let Self {
            rows,
            width,
            k,
            splits,
            first,
            whole,
            ..
        } = self;
        match self.stage {
            HIST => vec![*rows, *width, *splits],
            FILTER => vec![*rows, *width, *k, *splits],
            FINISH => vec![*rows, *width, *k, *splits, *first, *whole],
            _ => vec![*rows, *width, *k, *first, *whole],
        }
    }

    fn work(&self) -> usize {
        match self.stage {
            HIST | FILTER => self.rows * self.width,
            FINISH => self.rows * self.k * 12,
            _ => self.rows * (self.width * 2 + self.k * 12),
        }
    }
}

fn topk_load(k: &Topk, _: usize) -> Option<Load> {
    let text = &k.text;
    let elem = if text.bf16() { 2 } else { 4 };
    let whole = k.rows * k.width * elem;
    let hist = text.hist_words(k.rows, k.splits);
    let cand = text.cand_words(k.rows, k.k);
    let picked = k.rows * k.k;
    match k.stage {
        HIST => text.split_load(k.stage, k.rows, k.width, k.splits, &[whole], hist),
        FILTER => text.split_load(k.stage, k.rows, k.width, k.splits, &[whole, 4 * hist], cand),
        FINISH => text.load(k.stage, k.rows, 32.0, 256.0, &[4 * cand], picked),
        _ => {
            let trips = text.trips(k.stage, k.width * 2);
            text.load(k.stage, k.rows, trips, 1024.0, &[whole, whole], picked)
        }
    }
}

fn topk_launches(k: &Topk, step: &Step) -> Vec<Launch> {
    let (across, down) = match k.stage {
        HIST | FILTER => (k.splits, k.rows),
        _ => (k.rows, 1),
    };
    k.text
        .launch(k.stage, step, across, down, &k.counts(), k.live)
}

struct PlanParams {
    target_ctas: usize,
    small_target_ctas: Option<usize>,
    target_splits: usize,
    min_width: usize,
    min_row_width: usize,
    min_row_rows: usize,
    row_max_width: usize,
    mid_row_max_width: usize,
    row_wide_min_width: usize,
    row_wide_max_rows: usize,
    row_full_min_width: usize,
}

macro_rules! plan_params {
    ($p:expr, $small:expr) => {
        PlanParams {
            target_ctas: $p.target_ctas(),
            small_target_ctas: $small,
            target_splits: $p.target_splits(),
            min_width: $p.min_width(),
            min_row_width: $p.min_row_width(),
            min_row_rows: $p.min_row_rows(),
            row_max_width: $p.row_max_width(),
            mid_row_max_width: $p.mid_row_max_width(),
            row_wide_min_width: $p.row_wide_min_width(),
            row_wide_max_rows: $p.row_wide_max_rows(),
            row_full_min_width: $p.row_full_min_width(),
        }
    };
}

fn plan_drafts(
    tree: &Tree,
    site: sites::Top,
    mut text: Text,
    plan: &PlanParams,
    allow_bf16: bool,
    pick_splits: impl FnOnce(usize) -> usize,
) -> Option<Result<Vec<Draft>, String>> {
    let sites::Top {
        x,
        rows,
        width,
        k,
        first,
        whole,
    } = site;
    let u32_max = u32::MAX as usize;
    let max_stride = (text.threads(ROW_FULL) * 8).max(text.max_splits());
    if !(MIN_K..=text.max_k()).contains(&k)
        || rows == 0
        || rows > u32_max
        || width <= k
        || width < plan.min_width
        || width > u32_max - max_stride
        || whole > u32_max
        || first.checked_add(width).is_none_or(|e| e > u32_max)
    {
        return None;
    }
    let form = tree.node(x).form.name();
    match (form, allow_bf16) {
        ("f32", _) => {}
        ("bf16", true) => {
            if let Target::Rocm { bf16, .. } = &mut text.target {
                *bf16 = true;
            }
        }
        (_, true) => return Some(Err(format!("input form {form} (requires f32 or bf16)"))),
        (_, false) => return Some(Err(format!("input form {form} (requires f32)"))),
    }
    let base_target = plan.target_ctas;
    let target = if rows <= 8 {
        plan.small_target_ctas
            .map_or(base_target, |s| s.min(base_target))
    } else {
        base_target
    };
    let max_splits = (width / SPLIT_WIDTH).clamp(1, text.max_splits());
    let prefer_row = width <= plan.row_max_width || (rows >= 16 && width <= plan.mid_row_max_width);
    let default_splits = if prefer_row {
        1
    } else {
        (target / rows).clamp(1, max_splits.min(plan.target_splits))
    };
    let splits = pick_splits(default_splits).clamp(1, max_splits);
    let live = if first == 0 {
        tree.node(x)
            .extents
            .last()
            .copied()
            .unwrap_or(Extent::Fixed(width))
    } else {
        Extent::Fixed(width)
    };
    let stage = |stage, splits| Topk {
        text: text.clone(),
        stage,
        rows,
        width,
        live,
        k,
        splits,
        first,
        whole,
    };
    if splits < 2 {
        if rows < plan.min_row_rows || width < plan.min_row_width {
            return None;
        }
        let kind = if plan.row_full_min_width > 0 && width >= plan.row_full_min_width {
            ROW_FULL
        } else if (plan.row_wide_min_width > 0 && width >= plan.row_wide_min_width)
            || (plan.row_wide_max_rows > 0 && rows <= plan.row_wide_max_rows)
        {
            ROW_WIDE
        } else {
            ROW
        };
        return Some(Ok(vec![Draft::new(
            stage(kind, 1),
            [Read::Node(x)],
            rows * k,
        )]));
    }
    let hist_len = text.hist_words(rows, splits);
    let cand_len = rows * text.cand_stride(k);
    Some(Ok(vec![
        Draft::new(stage(HIST, splits), [Read::Node(x)], hist_len),
        Draft::new(
            stage(FILTER, splits),
            [Read::Node(x), Read::Draft(0)],
            cand_len,
        ),
        Draft::new(
            stage(FINISH, splits),
            [Read::Node(x), Read::Draft(1)],
            rows * k,
        ),
    ]))
}

/// Drafts the split or row kernels with `port`'s file.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let site: sites::Top = tree.site(at)?;
    let target = tessera_lower::plan_target(tree, site.rows);
    let text = Text {
        target: Target::Cuda(port, Box::new(port.tune(&tree.knobs, &target))),
    };
    let plan = PlanTune::at(&tree.knobs, target);
    let params = plan_params!(plan, plan.small_target_ctas());
    plan_drafts(tree, site, text, &params, false, |d| plan.splits(|| d))
}

fn check_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let site: sites::Top = tree.site(at)?;
    let target = tessera_lower::plan_target(tree, site.rows);
    let plan = RocmPlanTune::at(&tree.knobs, target);
    let text = Text {
        target: Target::Rocm {
            waves_per_eu: plan.waves_per_eu(),
            bf16: false,
        },
    };
    let params = plan_params!(plan, Some(plan.small_target_ctas()));
    plan_drafts(tree, site, text, &params, true, |d| plan.splits(|| d))
}

tessera_device::rocm_rule!("rocm_top_k", check = check_rocm);

tessera_lower::kernel_module! {
    file = "topk.cu",
    base = crate::topk,
    rule = "fast_top_k",
    names = [
        "fast_top_k_hist",
        "fast_top_k_filter",
        "fast_top_k",
        "fast_top_k_row",
        "fast_top_k_row_wide",
        "fast_top_k_row_full",
    ],
    entries = [
        "tessera_topk_hist",
        "tessera_topk_filter",
        "tessera_topk_finish",
        "tessera_topk_row",
        "tessera_topk_row_wide",
        "tessera_topk_row_full",
    ],
}
