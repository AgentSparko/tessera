//! Intel Xe2 SIMD16 decode GEMV lowering rule.

use tessera_device::epilogue::{bias_bf16, per_col};
use tessera_graph::{Op, Order};
use tessera_linear::io::{epi_accepts, push_epi_reads, weight_x_accepts, x_accepts};
use tessera_linear::{MmDims, match_cuda_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Backend, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term, Tree,
};

const COMMON: &str = include_str!("common.kernel");
const DOTS: &str = include_str!("gemv_dots.kernel");
const SOURCE: &str = include_str!("gemv.kernel");
pub(crate) const V2_SOURCE: &str = include_str!("gemv_mxfp8_v2.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const GUESS: f64 = 1.0e-12;
const SG_COUNT: usize = 8;
const MXFP8_V2_KILL: &str = "TESSERA_DISABLE_GEMV_MXFP8_V2";

#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for the MXFP8 V2 GEMV kernels"
)]
fn mxfp8_v2_enabled() -> bool {
    std::env::var_os(MXFP8_V2_KILL).as_deref() != Some(std::ffi::OsStr::new("1"))
}

tessera_lower::knob_table! {
    kernel "intel_gemv";
    // Rows 1..=16 ride GEMV, rows >= 17 ride XMX.
    max_m = 16, knob 1..=64;
    narrow_max_n = 512, knob 0..=2048;
    r2_min_n = 2048, knob 512..=32768;
    // Scaled forms split rows at a lower width.
    wide_min_n = 1024, knob 256..=8192;
    split_k = 4, knob 1..=4;
    split_k_scaled = 8, knob 1..=8;
    // MXFP8 Split-K shares weight loads across ROW_CHUNK rows.
    row_chunk = 4, knob 1..=4;
    reg_dot = 1, knob 0..=1;
    // MXFP8 defaults to hoisted register-dot word loads.
    mxfp8_reg = 1, knob 0..=1;
    // Coalesced 4-block unpack, enabled per chip.
    mxfp8_v2 = 0, knob 0..=1;
    mxfp8_v2 = 1, chip "0xe223";
    // MXFP8 hands off to XMX tiles at this row count.
    mxfp8_mm_min_m = 17, knob 0..=64;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GemvForm {
    Bf16,
    F16,
    Fp8,
    F32,
    Int4,
    Q4_0,
    Q8_0,
    Mxfp8,
}

impl GemvForm {
    pub(crate) fn info(self) -> (&'static str, &'static str, &'static str, usize) {
        match self {
            GemvForm::Bf16 => ("bf16", "FORM_BF16", "intel_gemv_bf16", 0),
            GemvForm::F16 => ("f16", "FORM_F16", "intel_gemv_f16", 0),
            GemvForm::Fp8 => ("fp8", "FORM_FP8", "intel_gemv_fp8", 0),
            GemvForm::F32 => ("f32", "FORM_F32", "intel_gemv_f32", 0),
            GemvForm::Int4 => ("int4", "FORM_INT4", "intel_gemv_int4_g32", 72),
            GemvForm::Q4_0 => ("q4_0", "FORM_Q4_0", "intel_gemv_q4_0", 72),
            GemvForm::Q8_0 => ("q8_0", "FORM_Q8_0", "intel_gemv_q8_0", 136),
            GemvForm::Mxfp8 => ("mxfp8", "FORM_MXFP8", "intel_gemv_mxfp8", 132),
        }
    }

    fn scaled(self) -> bool {
        self.info().3 > 0
    }

    #[cfg(any(test, feature = "testutil"))]
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        [
            Self::Bf16,
            Self::F16,
            Self::Fp8,
            Self::F32,
            Self::Int4,
            Self::Q4_0,
            Self::Q8_0,
            Self::Mxfp8,
        ]
        .into_iter()
        .find(|form| form.info().0 == name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Sched {
    WideR2,
    Coop,
    WideM,
    SplitK,
}

impl Sched {
    fn info(self) -> (&'static str, &'static str) {
        match self {
            Sched::WideR2 => ("r2", "SCHED_WIDE_R2"),
            Sched::Coop => ("coop", "SCHED_COOP"),
            Sched::WideM => ("m", "SCHED_WIDE_M"),
            Sched::SplitK => ("sk", "SCHED_SPLIT_K"),
        }
    }

    pub(crate) fn sg_count(self, form: GemvForm, split: usize, chunk: usize) -> usize {
        // Keep split=2 chunked Split-K at 8 sub-groups for zero spill.
        if self == Sched::SplitK && form.scaled() && split == 2 && chunk >= 4 {
            SG_COUNT
        } else if matches!(self, Sched::WideR2 | Sched::SplitK) && form.scaled() {
            16
        } else {
            SG_COUNT
        }
    }

    pub(crate) fn threads(self, form: GemvForm, split: usize, chunk: usize) -> usize {
        self.sg_count(form, split, chunk) * 16
    }

    fn cols(self, form: GemvForm) -> usize {
        if form.scaled() || form == GemvForm::Fp8 {
            4
        } else {
            2
        }
    }

    pub(crate) fn groups(self, n: usize, form: GemvForm, split: usize, chunk: usize) -> usize {
        let sg = self.sg_count(form, split, chunk);
        match self {
            Sched::Coop => n,
            Sched::WideR2 => n.div_ceil(sg * self.cols(form)),
            Sched::SplitK => n.div_ceil((sg / split.max(1)) * self.cols(form)),
            Sched::WideM => n.div_ceil(sg),
        }
    }

    pub(crate) fn smem(
        self,
        form: GemvForm,
        split: usize,
        chunk: usize,
        reg: bool,
        maxm: usize,
        v2: bool,
    ) -> usize {
        let sg = self.sg_count(form, split, chunk);
        // Register dots keep blocks in registers, bypassing SLM.
        let sbuf = if form.scaled() && !reg {
            sg * form.info().3 * 4
        } else {
            0
        };
        match self {
            // V2 Coop chunks four rows into one four-slot buffer.
            Sched::Coop if v2 => sg * if maxm >= 4 { 4 } else { 1 } * 4,
            // Coop stores one partial per sub-group and row.
            Sched::Coop => sbuf + sg * maxm * 4,
            Sched::SplitK => sbuf + sg * self.cols(form) * 4,
            _ => sbuf,
        }
    }
}

/// Largest Split-K strip count dividing `sg` without idle strips.
fn balanced_split(split: usize, blocks: usize, sg: usize) -> usize {
    let mut s = split.min(blocks.max(1));
    while s >= 2 && !sg.is_multiple_of(s) {
        s -= 1;
    }
    s.max(1)
}

type GemvCache = std::sync::Mutex<
    std::collections::HashMap<(u8, u8, usize, bool, usize, u8, u8), (&'static str, &'static str)>,
>;

#[allow(clippy::too_many_arguments)]
fn gemv_source(
    form: GemvForm,
    sched: Sched,
    split: usize,
    reg: bool,
    v2: bool,
    maxm: usize,
    chunk: usize,
    x_bf16: bool,
    y_bf16: bool,
) -> Source {
    // Cache one specialized source per (form, sched, knobs) tuple.
    static CACHE: std::sync::OnceLock<GemvCache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let key = (
        form as u8,
        sched as u8,
        split,
        reg,
        maxm,
        chunk as u8,
        x_bf16 as u8 | ((y_bf16 as u8) << 1) | ((v2 as u8) << 2),
    );
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let (text, entry) = *guard.entry(key).or_insert_with(|| {
        let (ftag, fdef, _, _) = form.info();
        let (stag, sdef) = sched.info();
        let sg = sched.sg_count(form, split, chunk);
        let act = match (x_bf16, y_bf16) {
            (false, false) => "",
            (true, false) => "_x",
            (false, true) => "_y",
            (true, true) => "_a",
        };
        let tag = if sched == Sched::SplitK {
            format!("sk{split}")
        } else {
            stag.to_string()
        };
        let entry: &'static str =
            Box::leak(format!("intel_gemv_{ftag}{act}_{tag}").into_boxed_str());
        let mut prefix = format!(
            "#define {fdef} 1\n#define {sdef} 1\n#define SG_COUNT {sg}u\n\
             #define INTEL_GEMV_ENTRY {entry}\n#define MAX_M {maxm}\n"
        );
        if sched == Sched::SplitK {
            prefix.push_str(&format!("#define SPLIT_K {split}u\n"));
            // Multi-row Split-K shares weight loads across row chunks.
            if form.scaled() && chunk > 1 && maxm > 1 {
                prefix.push_str(&format!("#define ROW_CHUNK {chunk}\n"));
            }
        }
        if form.scaled() && reg {
            prefix.push_str("#define REG_DOT 1\n");
        }
        if v2 {
            prefix.push_str(&format!(
                "#define MXFP8_V2 1\n#define SG_THREADS {}\n",
                sg * 16
            ));
        }
        if x_bf16 {
            prefix.push_str("#define X_BF16 1\n");
        }
        if y_bf16 {
            prefix.push_str("#define Y_BF16 1\n");
        }
        let body = if v2 { V2_SOURCE } else { SOURCE };
        // The V2 body follows a closed dots block.
        let tail = if v2 { "#endif\n" } else { "" };
        let full = Box::leak(format!("{prefix}{COMMON}{DOTS}{tail}{body}").into_boxed_str());
        (full, entry)
    });
    Source::only(Backend::Intel, text, entry)
}

/// Intel Xe2 SIMD16 decode GEMV with fused epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.info().2,
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS,
    accepts = gemv_accepts,
    emits = gemv_emits,
    needs = gemv_needs(self),
    order = Order::PerConfig,
    source = gemv_source(
        self.kind,
        self.sched,
        self.split,
        self.reg,
        self.v2,
        self.maxm,
        self.chunk,
        self.x_bf16,
        self.y_bf16,
    ),
    launches = gemv_launches,
    shape = gemv_shape(self),
    load = gemv_load,
)]
struct IntelGemv {
    m: usize,
    n: usize,
    k: usize,
    mode: u32,
    x_bf16: bool,
    y_bf16: bool,
    sched: Sched,
    kind: GemvForm,
    form: &'static dyn Stored,
    split: usize,
    reg: bool,
    v2: bool,
    maxm: usize,
    chunk: usize,
}

fn gemv_needs(k: &IntelGemv) -> Needs {
    Needs {
        lanes: 0,
        group_bytes: k.sched.smem(k.kind, k.split, k.chunk, k.reg, k.maxm, k.v2),
        group_threads: k.sched.threads(k.kind, k.split, k.chunk),
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

fn gemv_shape(k: &IntelGemv) -> Shape {
    Shape::grid(
        (k.sched.groups(k.n, k.kind, k.split, k.chunk), 1),
        k.sched.threads(k.kind, k.split, k.chunk),
    )
}

pub(crate) fn accepts_epi(mode: u32, y_bf16: bool, input: usize, form: &dyn Stored) -> bool {
    let o_bf16 = if per_col(mode) {
        bias_bf16(mode)
    } else {
        y_bf16
    };
    epi_accepts(mode, input, 2, o_bf16, form)
}

fn gemv_accepts(k: &IntelGemv, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        // Per-column operands follow `bias_bf16`, others follow `y_bf16`.
        return accepts_epi(k.mode, k.y_bf16, input, form);
    }
    weight_x_accepts(input, k.x_bf16, k.form, form)
}

fn gemv_emits(k: &IntelGemv, form: &dyn Stored) -> bool {
    x_accepts(k.y_bf16, form)
}

fn gemv_load(k: &IntelGemv, _: usize) -> Option<Load> {
    let groups = k.sched.groups(k.n, k.kind, k.split, k.chunk);
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (x_elem * k.m * k.k) as f64];
    push_epi_reads(&mut reads, k.mode, k.y_bf16, k.m, k.n);
    let step_k = if k.kind.scaled() { 512 } else { 128 };
    let trip = Ops {
        float: 8.0,
        int: if k.kind == GemvForm::F32 { 0.0 } else { 1.0 },
        loads: 1.0,
        width: if k.kind == GemvForm::F32 { 32.0 } else { 16.0 },
        fresh: 1.0,
        ..Ops::default()
    };
    let threads = k.sched.threads(k.kind, k.split, k.chunk);
    let div = match k.sched {
        Sched::Coop => SG_COUNT,
        Sched::SplitK => k.split.max(1),
        _ => 1,
    };
    let base_trips = k.k.div_ceil(step_k) as f64 / div as f64;
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: base_trips,
        reads,
        written: (y_elem * k.m * k.n) as f64,
        flight: 1024.0,
        group_bytes: k.sched.smem(k.kind, k.split, k.chunk, k.reg, k.maxm, k.v2) as f64,
        trip,
    })
}

fn gemv_launches(k: &IntelGemv, step: &Step) -> Vec<Launch> {
    let args = crate::linear_args(step, k.mode, [k.m, k.n, k.k]);
    vec![Launch {
        args,
        shape: gemv_shape(k),
    }]
}

struct GemvSite {
    x: T,
    w: T,
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    sched: Sched,
    kind: GemvForm,
    form: &'static dyn Stored,
    split: usize,
    reg: bool,
    v2: bool,
    maxm: usize,
    chunk: usize,
}

impl MmDims for GemvSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

/// The scaled schedule's strip count, chunk and register dots.
pub(crate) fn scaled_choice(tune: &Tune, kind: GemvForm, n: usize, k: usize) -> SchedChoice {
    let chunk = tune.row_chunk();
    let sg_base = Sched::SplitK.sg_count(kind, 8, 1);
    // An idle strip stalls at the work-group barrier.
    let blocks = (k >> 5) / 16;
    // Register dots skip the shared-memory staging path.
    let reg = if kind == GemvForm::Mxfp8 {
        tune.mxfp8_reg() == 1
    } else {
        tune.reg_dot() == 1
    };
    // Divisors of the sub-group count keep every strip busy.
    let split = balanced_split(tune.split_k_scaled(), blocks, sg_base);
    let sg = Sched::SplitK.sg_count(kind, split, chunk);
    let strips = split >= 2 && sg.is_multiple_of(split);
    let wide = n >= tune.r2_min_n() || n >= tune.wide_min_n();
    let narrow = n <= tune.narrow_max_n() && k >= 512;
    let sched = if wide && strips {
        Sched::SplitK
    } else if narrow {
        Sched::Coop
    } else {
        Sched::WideM
    };
    SchedChoice {
        sched,
        split,
        chunk,
        reg,
    }
}

/// The scaled schedule decision: schedule, strips, chunk, dots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SchedChoice {
    pub(crate) sched: Sched,
    pub(crate) split: usize,
    pub(crate) chunk: usize,
    pub(crate) reg: bool,
}

/// Launch sizes for one scaled schedule: sub-groups, threads, groups, SLM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scaled_dims(
    kind: GemvForm,
    choice: SchedChoice,
    n: usize,
    maxm: usize,
) -> (usize, usize, usize, usize) {
    let SchedChoice {
        sched,
        split,
        chunk,
        reg,
    } = choice;
    (
        sched.sg_count(kind, split, chunk),
        sched.threads(kind, split, chunk),
        sched.groups(n, kind, split, chunk),
        sched.smem(kind, split, chunk, reg, maxm, true),
    )
}

fn check_gemv(tree: &Tree, mat: T) -> Option<Result<GemvSite, String>> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n == 0 || k == 0 {
        return None;
    }
    let elems = tree.elements(x);
    if !elems.is_multiple_of(k) {
        return None;
    }
    let m = elems / k;
    let target = tessera_lower::plan_target(tree, m);
    let tune = Tune::at(&tree.knobs, target);
    if m == 0 || m > tune.max_m() {
        return None;
    }
    // Cap compiled tile rows at power-of-two <= 16.
    let maxm = m.min(16).next_power_of_two();
    let x_bf16 = match tree.node(x).form.name() {
        "f32" => false,
        "bf16" => true,
        other => {
            return Some(Err(format!("intel_gemv needs f32 or bf16 x, got {other}")));
        }
    };
    let y_bf16 = match node.form.name() {
        "f32" => false,
        "bf16" => true,
        other => {
            return Some(Err(format!(
                "intel_gemv needs f32 or bf16 out, got {other}"
            )));
        }
    };
    if !tree.leaf(w) {
        return Some(Err("intel_gemv requires a leaf weight".into()));
    }
    let form = tree.node(w).form;
    let kind = match form.name() {
        "bf16" => GemvForm::Bf16,
        "f16" => GemvForm::F16,
        "fp8" => GemvForm::Fp8,
        "f32" => GemvForm::F32,
        "int4_g32" if k.is_multiple_of(32) => GemvForm::Int4,
        "int4_g32" => return Some(Err(format!("k={k} is not a multiple of 32 for int4_g32"))),
        "q4_0" if k.is_multiple_of(32) => GemvForm::Q4_0,
        "q4_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q4_0"))),
        "q8_0" if k.is_multiple_of(32) => GemvForm::Q8_0,
        "q8_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q8_0"))),
        "mxfp8" if k.is_multiple_of(32) => GemvForm::Mxfp8,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 32 for mxfp8"))),
        other => {
            return Some(Err(format!(
                "weight form {other} unsupported by intel_gemv"
            )));
        }
    };
    let chunk = tune.row_chunk();
    let sg_base = Sched::SplitK.sg_count(kind, 8, 1);
    // Cap split to whole depth strips dividing `sg_base`.
    let blocks = if kind.scaled() { (k >> 5) / 16 } else { k >> 8 };
    let (split, reg) = if kind.scaled() {
        // MXFP8 defaults to hoisted register-dot word loads.
        let reg = if kind == GemvForm::Mxfp8 {
            tune.mxfp8_reg() == 1
        } else {
            tune.reg_dot() == 1
        };
        (balanced_split(tune.split_k_scaled(), blocks, sg_base), reg)
    } else {
        (
            balanced_split(tune.split_k(), blocks, sg_base),
            tune.reg_dot() == 1,
        )
    };
    let sg = Sched::SplitK.sg_count(kind, split, chunk);
    let strips = split >= 2 && sg.is_multiple_of(split);
    let wide = n >= tune.r2_min_n() || (kind.scaled() && n >= tune.wide_min_n());
    // Schedule depends on `(n, k)` alone.
    let narrow = n <= tune.narrow_max_n() && k >= 512;
    let sched = if kind.scaled() {
        if wide && strips {
            Sched::SplitK
        } else if narrow {
            Sched::Coop
        } else {
            Sched::WideM
        }
    } else if narrow {
        Sched::Coop
    } else if wide {
        Sched::WideR2
    } else {
        Sched::WideM
    };
    // Defer MXFP8 and shallow-K wide-N BF16 to XMX.
    let mm_min = tune.mxfp8_mm_min_m();
    if (kind == GemvForm::Mxfp8
        && mm_min > 0
        && m >= mm_min
        && crate::mm::mm_site_accepts(tree, mat))
        || (kind == GemvForm::Bf16 && crate::mm::mm_small_k(tree, mat))
    {
        return None;
    }
    // V2 unpacks four 128-K blocks a step in fp16.
    let v2 = kind == GemvForm::Mxfp8
        && reg
        && k.is_multiple_of(128)
        && matches!(sched, Sched::SplitK | Sched::Coop | Sched::WideM)
        && tune.mxfp8_v2() == 1
        && mxfp8_v2_enabled();
    Some(Ok(GemvSite {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        y_bf16,
        sched,
        kind,
        form,
        split,
        reg,
        v2,
        maxm,
        chunk,
    }))
}

fn gemv_site(tree: &Tree, mat: T) -> Option<GemvSite> {
    check_gemv(tree, mat)?.ok()
}

fn propose_intel_gemv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    // `match_cuda_site` handles bf16 fused epilogues via `store_epi_1`.
    let (site, epi) = match_cuda_site(tree, at, gemv_site)?;
    let (m, n, k) = (site.m, site.n, site.k);
    let kernel = IntelGemv {
        m,
        n,
        k,
        mode: epi.mode,
        x_bf16: site.x_bf16,
        y_bf16: if epi.mode == 0 {
            site.y_bf16
        } else {
            epi.y_bf16
        },
        sched: site.sched,
        kind: site.kind,
        form: site.form,
        split: site.split,
        reg: site.reg,
        v2: site.v2,
        maxm: site.maxm,
        chunk: site.chunk,
    };
    let mut reads = vec![Read::Node(site.x), Read::Node(site.w)];
    reads.extend(epi.other.map(Read::Node));
    reads.extend(epi.bias2.map(Read::Node));
    Some(vec![Draft::new(kernel, reads, site.m * site.n)])
}

fn why_gemv(tree: &Tree, at: T) -> Option<String> {
    check_gemv(tree, at)?.err()
}

tessera_device::device_rule!(
    INTEL_LACKS,
    "intel_gemv",
    propose_intel_gemv,
    why = why_gemv
);
