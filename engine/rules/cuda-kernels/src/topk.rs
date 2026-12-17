//! Split-width radix top-k for wide rows on CUDA.

use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree, load_key,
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

/// One backend's file and its values after knobs.
#[derive(Clone, Copy, Debug)]
struct Text {
    port: &'static Port,
    tune: Tune,
}

impl Text {
    fn threads(&self, which: usize) -> usize {
        match which {
            ROW_FULL => self.tune.full_threads(),
            ROW_WIDE => self.tune.wide_threads(),
            _ => self.tune.threads(),
        }
    }

    fn warps(&self, which: usize) -> usize {
        self.threads(which) / LANES
    }

    /// Header words of one candidate row.
    fn header(&self) -> usize {
        4 + 2 * self.tune.max_splits()
    }

    fn cand_stride(&self, k: usize) -> usize {
        self.header() + 2 * k + 2 * self.tune.cand_cap()
    }

    /// Histogram words of each split of `rows`.
    fn hist_words(&self, rows: usize, splits: usize) -> usize {
        rows * splits * self.tune.bins()
    }

    /// The load of one group for each split.
    fn split_load(
        &self,
        which: usize,
        rows: usize,
        width: usize,
        splits: usize,
        read_words: &[usize],
        written_words: usize,
    ) -> Option<Load> {
        let trips = self.trips(which, width.div_ceil(splits));
        self.load(
            which,
            rows * splits,
            trips,
            1024.0,
            read_words,
            written_words,
        )
    }

    /// Candidate words a typical load moves for `rows`.
    fn cand_words(&self, rows: usize, k: usize) -> usize {
        rows * (self.header() + 2 * k + TIE_WORDS)
    }

    /// Shared words of the kernel `which`.
    fn shared(&self, which: usize) -> usize {
        let (bins, threads, warps) = (self.tune.bins(), self.threads(which), self.warps(which));
        match which {
            HIST => bins,
            FILTER => threads + 2 * warps + 8,
            FINISH => 2 * self.tune.max_k() + bins + warps + 14,
            _ => (2 * self.tune.row_buf()).max(4096) + 2 * warps + 18,
        }
    }

    fn needs(&self, which: usize) -> Needs {
        self.port
            .module
            .needs(4 * self.shared(which), self.threads(which))
    }

    fn source(&self, which: usize) -> Source {
        self.port.source(self.tune, self.port.entries[which])
    }

    fn load(
        &self,
        which: usize,
        groups: usize,
        trips: f64,
        flight: f64,
        read_words: &[usize],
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
        load.reads = read_words.iter().map(|&w| (4 * w) as f64).collect();
        Some(load)
    }

    fn launch(
        &self,
        which: usize,
        step: &Step,
        across: usize,
        down: usize,
        counts: &[usize],
    ) -> Vec<Launch> {
        let shape = Shape::grid((across, down), self.threads(which));
        vec![Launch::plain(step, counts, shape)]
    }

    /// Passes over `width` entries, four for each thread.
    fn trips(&self, which: usize, width: usize) -> f64 {
        width.div_ceil(self.threads(which) * 4) as f64
    }
}

/// Input 0 is the f32 rows, the scratch is u32.
fn rows_then_u32(_: &Topk, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        form.name() == "f32"
    } else {
        form.name() == "u32"
    }
}

/// One of the file's four kernels, by `stage`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.text.port.names[self.stage],
    sizes = self.counts(),
    accepts = rows_then_u32,
    emits = form.name() == "u32",
    work = self.work(),
    needs = self.text.needs(self.stage),
    order = Order::PerConfig,
    source = self.text.source(self.stage),
    launches = topk_launches,
    load = topk_load,
    load_key = load_key((self.stage, self.counts(), self.text.tune)),
    unproven,
)]
struct Topk {
    text: Text,
    stage: usize,
    rows: usize,
    width: usize,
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
        } = *self;
        match self.stage {
            HIST => vec![rows, width, splits],
            FILTER => vec![rows, width, k, splits],
            FINISH => vec![rows, width, k, splits, first, whole],
            _ => vec![rows, width, k, first, whole],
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
    let text = k.text;
    let whole = k.rows * k.width;
    let hist = text.hist_words(k.rows, k.splits);
    let cand = text.cand_words(k.rows, k.k);
    let picked = k.rows * k.k;
    match k.stage {
        HIST => text.split_load(k.stage, k.rows, k.width, k.splits, &[whole], hist),
        FILTER => text.split_load(k.stage, k.rows, k.width, k.splits, &[whole, hist], cand),
        FINISH => text.load(k.stage, k.rows, 32.0, 256.0, &[cand], picked),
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
    k.text.launch(k.stage, step, across, down, &k.counts())
}

/// Drafts the split or row kernels with `port`'s file.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let sites::Top {
        x,
        rows,
        width,
        k,
        first,
        whole,
    } = tree.site(at)?;
    let target = tessera_lower::plan_target(tree, rows);
    let text = Text {
        port,
        tune: port.tune(&tree.knobs, &target),
    };
    if !(MIN_K..=text.tune.max_k()).contains(&k) || rows == 0 || width <= k {
        return None;
    }
    let plan = PlanTune::at(&tree.knobs, target);
    if width < plan.min_width() {
        return None;
    }
    if tree.node(x).form.name() != "f32" {
        return Some(Err(format!(
            "input form {} (requires f32)",
            tree.node(x).form.name()
        )));
    }
    let base_target = plan.target_ctas();
    let target = if rows <= 8 {
        plan.small_target_ctas()
            .map_or(base_target, |s| s.min(base_target))
    } else {
        base_target
    };
    let max_splits = (width / SPLIT_WIDTH).clamp(1, text.tune.max_splits());
    let prefer_row =
        width <= plan.row_max_width() || (rows >= 16 && width <= plan.mid_row_max_width());
    let splits = plan
        .splits(|| {
            if prefer_row {
                1
            } else {
                (target / rows).clamp(1, max_splits.min(plan.target_splits()))
            }
        })
        .clamp(1, max_splits);
    let stage = |stage, splits| Topk {
        text,
        stage,
        rows,
        width,
        k,
        splits,
        first,
        whole,
    };
    if splits < 2 {
        if rows < plan.min_row_rows() || width < plan.min_row_width() {
            return None;
        }
        let full_min = plan.row_full_min_width();
        let wide_min = plan.row_wide_min_width();
        let wide_rows = plan.row_wide_max_rows();
        let kind = if full_min > 0 && width >= full_min {
            ROW_FULL
        } else if (wide_min > 0 && width >= wide_min) || (wide_rows > 0 && rows <= wide_rows) {
            ROW_WIDE
        } else {
            ROW
        };
        let row = stage(kind, 1);
        return Some(Ok(vec![Draft::new(row, [Read::Node(x)], rows * k)]));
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
