//! Intel Xe2 XMX BF16 DPAS matmul lowering rule.

use tessera_device::epilogue::{EPI_BIAS_BF16, bias_bf16, has_bias2, has_other, per_col};
use tessera_graph::Order;
use tessera_linear::io::{epi_accepts, push_epi_reads, weight_x_accepts, x_accepts};
use tessera_linear::{MatmulBase, MmDims, check_mm_base_f16, match_cuda_site, match_epi_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree,
};

const COMMON: &str = include_str!("common.kernel");
const SOURCE: &str = include_str!("mm.kernel");
const REDUCE: &str = include_str!("mm_reduce.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const GUESS: f64 = 1.0e-12;
const BK: usize = 32;
/// Rows at or below this keep the Split-K tiles.
const SPLIT_MAX_M: usize = 64;
const RED_THREADS: usize = 256;
const BF16_V2_KILL: &str = "TESSERA_DISABLE_MM_BF16_V2";
const SMALLK_KILL: &str = "TESSERA_DISABLE_MM_SMALLK";

#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switches for BF16 matmul variants"
)]
fn env_on(kill: &str) -> bool {
    std::env::var_os(kill).as_deref() != Some(std::ffi::OsStr::new("1"))
}

tessera_lower::knob_table! {
    kernel "intel_mm";
    min_m = 17, knob 1..=64;
    // Scaled forms ride XMX tiles under the bf16 floor.

    // Tile::R16 covers m = 2..8.
    min_m_scaled = 2, knob 1..=16;
    min_n = 16, knob 1..=256;
    min_k = 64, knob 16..=256;
    band = 8, knob 1..=64;
    block_m, knob 16..=128, unset;
    block_n, knob 32..=128, unset;
    // Low-M tiles leave most Xe2 cores idle.

    // One m=32, n=4096 tile launches 64 R32 groups.

    // Two groups share each Xe2 core.

    // A narrow n = 16..128 tile launches one or two groups.

    // Split the K depth until the grid reaches `split_k_wgs`.

    // `split_k_max` and the strip depth cap each split.

    // One extra pass reduces the partial planes.

    // So a single-group tile still fills all 32 cores.

    // Rows above `SPLIT_MAX_M` keep one split.

    // Their 1024-group grids stay untouched.

    // `split_k_min_k` leaves shallow GEMMs on one pass.
    split_k_wgs = 256, knob 0..=1024;
    split_k_max = 32, knob 1..=64;
    split_k_min_k = 1024, knob 0..=16_384;
    // Shallow-K wide-N BF16 matmuls ride Tile::R16 from m=1.
    bf16_small_k_min_n = 0, knob 0..=65536;
    bf16_small_k_min_n = 4096, chip "0xe223";
    bf16_small_k_max_k = 512, knob 0..=4096;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MmForm {
    Bf16,
    F16,
    Fp8,
    Int4,
    Q4_0,
    Q8_0,
    Mxfp8,
}

impl MmForm {
    fn meta(self) -> (&'static str, &'static str, &'static str) {
        match self {
            MmForm::Bf16 => ("bf16", "FORM_BF16", "intel_mm_bf16"),
            MmForm::F16 => ("f16", "FORM_F16", "intel_mm_f16"),
            MmForm::Fp8 => ("fp8", "FORM_FP8", "intel_mm_fp8"),
            MmForm::Int4 => ("int4", "FORM_INT4", "intel_mm_int4_g32"),
            MmForm::Q4_0 => ("q4_0", "FORM_Q4_0", "intel_mm_q4_0"),
            MmForm::Q8_0 => ("q8_0", "FORM_Q8_0", "intel_mm_q8_0"),
            MmForm::Mxfp8 => ("mxfp8", "FORM_MXFP8", "intel_mm_mxfp8"),
        }
    }

    fn tag(self) -> &'static str {
        self.meta().0
    }

    fn define(self) -> &'static str {
        self.meta().1
    }

    fn name(self) -> &'static str {
        self.meta().2
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tile {
    R16,
    R32,
    R64,
    R64x32,
    R16x32,
    R64x128,
    R128x128,
}

impl Tile {
    fn dims(self) -> (usize, usize) {
        match self {
            Tile::R16 => (16, 64),
            Tile::R32 => (32, 64),
            Tile::R64 => (64, 64),
            Tile::R64x32 => (64, 32),
            Tile::R16x32 => (16, 32),
            Tile::R64x128 => (64, 128),
            Tile::R128x128 => (128, 128),
        }
    }

    fn threads(self) -> usize {
        match self {
            Tile::R128x128 => 512,
            Tile::R64x128 => 256,
            Tile::R16x32 => 64,
            _ => 128,
        }
    }

    fn define(self) -> &'static str {
        match self {
            Tile::R16 => "TILE_R16",
            Tile::R32 => "TILE_R32",
            Tile::R64 => "TILE_R64",
            Tile::R64x32 => "TILE_R64X32",
            Tile::R16x32 => "TILE_R16X32",
            Tile::R64x128 => "TILE_R64X128",
            Tile::R128x128 => "TILE_R128X128",
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Tile::R16 => "r16",
            Tile::R32 => "r32",
            Tile::R64 => "r64",
            Tile::R64x32 => "r64x32",
            Tile::R16x32 => "r16x32",
            Tile::R64x128 => "r64x128",
            Tile::R128x128 => "r128x128",
        }
    }

    fn smem(self) -> usize {
        let (bm, bn) = self.dims();
        let ksteps = BK / 16;
        // Both staging buffers live at once: double the one-buffer bytes.
        2 * (ksteps * bm * 16 * 2 + ksteps * 8 * bn * 4 + bn * 4)
    }
    /// V2 BF16 SLM bytes without the scale plane.
    fn smem_no_ss(self) -> usize {
        let (bm, bn) = self.dims();
        let ksteps = BK / 16;
        2 * (ksteps * bm * 16 * 2 + ksteps * 8 * bn * 4)
    }

    fn smem_for(self, no_ss: bool) -> usize {
        if no_ss {
            self.smem_no_ss()
        } else {
            self.smem()
        }
    }
}

fn pick_tile(
    m: usize,
    n: usize,
    min_n: usize,
    bm_opt: Option<usize>,
    bn_opt: Option<usize>,
) -> Tile {
    if let (Some(bm), Some(bn)) = (bm_opt, bn_opt) {
        return match (bm, bn) {
            (16, 32) => Tile::R16x32,
            (64, 32) => Tile::R64x32,
            (16, _) => Tile::R16,
            (32, _) => Tile::R32,
            (128, _) => Tile::R128x128,
            (_, 128) => Tile::R64x128,
            _ => Tile::R64,
        };
    }
    // Narrow tiles when a 64-wide block would waste half.
    let narrow = n >= min_n && n <= 32;
    if narrow && m <= 16 {
        Tile::R16x32
    } else if m <= 16 {
        Tile::R16
    } else if m <= 32 {
        Tile::R32
    } else if m >= 128 && n >= 128 && m.div_ceil(128) * n.div_ceil(128) >= 32 {
        Tile::R128x128
    } else if n >= 128 && m.div_ceil(64) * n.div_ceil(128) >= 32 {
        Tile::R64x128
    } else if narrow && m.div_ceil(64) * n.div_ceil(32) >= 16 {
        Tile::R64x32
    } else {
        Tile::R64
    }
}

type SourceCache =
    std::sync::Mutex<std::collections::HashMap<(u8, u8, u8), (&'static str, &'static str)>>;

/// Work groups the tile grid launches at one K split.
fn tiles_of(m: usize, n: usize, tile: Tile) -> usize {
    let (bm, bn) = tile.dims();
    m.div_ceil(bm) * n.div_ceil(bn)
}

// Rounding keeps each 32-wide scale block aligned.

/// K elements one split covers, rounded to a block.
fn kstep(k: usize, ks: usize) -> usize {
    if ks == 1 {
        k
    } else {
        k.div_ceil(ks).div_ceil(BK) * BK
    }
}

// Rounding `kstep` up can leave a trailing strip empty.

// The reduce would sum that plane as garbage.

// So shrink the split to the covering strips.

/// Splits whose every strip holds rows.
fn strips(k: usize, ks: usize) -> usize {
    if ks == 1 {
        1
    } else {
        k.div_ceil(kstep(k, ks)).min(ks)
    }
}

// Each strip keeps two K blocks, keeping staging full.

// The split stays under `max_split`.

// Rows above `SPLIT_MAX_M` already fill the device.

// A shallow `k` keeps the one-pass tile.

/// K splits that bring a tile grid up to `min_wgs`.
fn pick_split(
    m: usize,
    n: usize,
    k: usize,
    tile: Tile,
    min_wgs: usize,
    max_split: usize,
    min_k: usize,
) -> usize {
    if min_wgs == 0 || m > SPLIT_MAX_M || k < min_k {
        return 1;
    }
    let tiles = tiles_of(m, n, tile);
    if tiles >= min_wgs {
        return 1;
    }
    let cap = (k / BK / 2).min(max_split).max(1);
    let ks = strips(k, min_wgs.div_ceil(tiles).min(cap));
    if ks < 2 { 1 } else { ks }
}

fn mm_source(form: MmForm, tile: Tile, x_bf16: bool, y_bf16: bool, bf16_v2: bool) -> Source {
    // Cache one specialized source per tile and mode.
    static CACHE: std::sync::OnceLock<SourceCache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let key = (
        form as u8,
        tile as u8,
        x_bf16 as u8 | ((y_bf16 as u8) << 1) | ((bf16_v2 as u8) << 2),
    );
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let (text, entry) = *guard.entry(key).or_insert_with(|| {
        let act = match (x_bf16, y_bf16) {
            (false, false) => "",
            (true, false) => "_x",
            (false, true) => "_y",
            (true, true) => "_a",
        };
        let suffix = if form == MmForm::Bf16 && !bf16_v2 {
            "_v1"
        } else {
            ""
        };
        let entry: &'static str = Box::leak(
            format!("intel_mm_{}{act}_{}{suffix}", form.tag(), tile.tag()).into_boxed_str(),
        );
        let mut prefix = format!(
            "#define {} 1\n#define {} 1\n#define INTEL_MM_ENTRY {entry}\n",
            form.define(),
            tile.define(),
        );
        if form == MmForm::Bf16 {
            prefix.push_str(&format!("#define BF16_V2 {}\n", usize::from(bf16_v2)));
        }
        if x_bf16 {
            prefix.push_str("#define X_BF16 1\n");
        }
        if y_bf16 {
            prefix.push_str("#define Y_BF16 1\n");
        }
        let full = Box::leak(format!("{prefix}{COMMON}{SOURCE}").into_boxed_str());
        (full, entry)
    });
    Source::only(Backend::Intel, text, entry)
}

/// Intel Xe2 BF16 DPAS tiled matmul with fused epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.name(),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS,
    accepts = mm_accepts,
    emits = mm_emits,
    needs = mm_needs(self),
    order = Order::PerConfig,
    source = mm_source(
        self.kind,
        self.tile,
        self.x_bf16,
        self.y_bf16,
        self.bf16_v2,
    ),
    launches = mm_launches,
    shape = mm_shape(self),
    load = mm_load,
)]
struct IntelMm {
    m: usize,
    n: usize,
    k: usize,
    mode: u32,
    x_bf16: bool,
    y_bf16: bool,
    band: usize,
    tile: Tile,
    kind: MmForm,
    form: &'static dyn Stored,
    ks: usize,
    bf16_v2: bool,
}

fn mm_needs(k: &IntelMm) -> Needs {
    Needs {
        lanes: 0,
        group_bytes: k.tile.smem_for(k.bf16_v2),
        group_threads: k.tile.threads(),
        compiler: true,
        lacks: INTEL_LACKS,
        bf16_tile: true,
        ..Needs::default()
    }
}

fn mm_shape(k: &IntelMm) -> Shape {
    let (tiles, threads) = (tiles_of(k.m, k.n, k.tile) * k.ks, k.tile.threads());
    Shape::grid((tiles, 1), threads)
}

fn mm_accepts(k: &IntelMm, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        return crate::gemv::accepts_epi(k.mode, k.y_bf16, input, form);
    }
    weight_x_accepts(input, k.x_bf16, k.form, form)
}

fn mm_emits(k: &IntelMm, form: &dyn Stored) -> bool {
    x_accepts(k.y_bf16, form)
}

fn mm_load(k: &IntelMm, _: usize) -> Option<Load> {
    let tiles = tiles_of(k.m, k.n, k.tile);
    let threads = k.tile.threads();
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    // Split-K writes one f32 partial plane per strip.

    // Otherwise the output narrows with `Y_BF16`.
    let y_elem = if k.ks > 1 || !k.y_bf16 { 4 } else { 2 };
    let span = k.k.div_ceil(k.ks);
    let mut reads = vec![
        k.form.bytes(k.n * span) as f64,
        (x_elem * k.m * span) as f64,
    ];
    if k.ks == 1 {
        push_epi_reads(&mut reads, k.mode, k.y_bf16, k.m, k.n);
    }
    let mut load = Load {
        threads: tiles * k.ks * threads,
        group: threads,
        trips: span.div_ceil(BK) as f64,
        reads,
        written: (y_elem * k.ks * k.m * k.n) as f64,
        flight: 1024.0,
        group_bytes: k.tile.smem_for(k.bf16_v2) as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn mm_launches(k: &IntelMm, step: &Step) -> Vec<Launch> {
    let mut args = crate::linear_args(step, k.mode, [k.m, k.n, k.k]);
    args.push(Arg::count(k.band));
    args.push(Arg::count(k.ks));
    args.push(Arg::count(kstep(k.k, k.ks)));
    vec![Launch {
        args,
        shape: mm_shape(k),
    }]
}

struct IntelSite {
    x: T,
    w: T,
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    band: usize,
    tile: Tile,
    kind: MmForm,
    form: &'static dyn Stored,
    ks: usize,
    small_k: bool,
}

impl MmDims for IntelSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

fn mm_base(tree: &Tree, mat: T) -> Option<Result<MatmulBase, String>> {
    let base = match check_mm_base_f16(tree, mat, false, 1)? {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    if tree.node(mat).form.name() == "f16" {
        return Some(Err("output form f16 (requires f32 or bf16)".into()));
    }
    if base.x_f16 {
        return Some(Err("input form f16 (requires f32 or bf16)".into()));
    }
    Some(Ok(base))
}

fn small_k_hit(tune: &Tune, kind: MmForm, n: usize, k: usize) -> bool {
    kind == MmForm::Bf16
        && tune.bf16_small_k_min_n() > 0
        && env_on(SMALLK_KILL)
        && n >= tune.bf16_small_k_min_n()
        && k <= tune.bf16_small_k_max_k()
        && k >= tune.min_k()
        && k.is_multiple_of(32)
        && n.is_multiple_of(64)
}

fn check_mm(tree: &Tree, mat: T) -> Option<Result<IntelSite, String>> {
    // One-pass bf16 DPAS needs Compute::Bf16. Exact falls back.
    if tree.compute_at(mat) != Compute::Bf16 {
        return Some(Err("compute_at is not Bf16".into()));
    }
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        form,
        ..
    } = match mm_base(tree, mat)? {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let y_bf16 = tree.node(mat).form.name() == "bf16";
    let target = tessera_lower::plan_target(tree, m);
    let tune = Tune::at(&tree.knobs, target);
    if n < tune.min_n() {
        return Some(Err(format!("n={n} is below min_n={}", tune.min_n())));
    }
    if k < tune.min_k() {
        return Some(Err(format!("k={k} is below min_k={}", tune.min_k())));
    }
    let kind = match form.name() {
        "bf16" => MmForm::Bf16,
        "f16" => MmForm::F16,
        "fp8" => MmForm::Fp8,
        "int4_g32" if k.is_multiple_of(32) => MmForm::Int4,
        "int4_g32" => return Some(Err(format!("k={k} is not a multiple of 32 for int4_g32"))),
        "q4_0" if k.is_multiple_of(32) => MmForm::Q4_0,
        "q4_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q4_0"))),
        "q8_0" if k.is_multiple_of(32) => MmForm::Q8_0,
        "q8_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q8_0"))),
        "mxfp8" if k.is_multiple_of(32) => MmForm::Mxfp8,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 32 for mxfp8"))),
        other => {
            return Some(Err(format!(
                "weight form {other} (supports bf16, f16, fp8, int4_g32, q4_0, q8_0, mxfp8)"
            )));
        }
    };
    // MXFP8 shares the GEMV row floor for parity.
    let small_k = small_k_hit(&tune, kind, n, k);
    let (m_floor, m_knob) = if kind == MmForm::Mxfp8 {
        let gate = crate::gemv::Tune::at(&tree.knobs, target)
            .mxfp8_mm_min_m()
            .max(tune.min_m_scaled());
        (gate, "mxfp8_mm_min_m")
    } else if small_k {
        (1, "bf16_small_k")
    } else {
        (tune.min_m(), "min_m")
    };
    if m < m_floor {
        return Some(Err(format!("m={m} is below {m_knob}={m_floor}")));
    }
    let tile = pick_tile(m, n, tune.min_n(), tune.block_m(), tune.block_n());
    let ks = pick_split(
        m,
        n,
        k,
        tile,
        tune.split_k_wgs(),
        tune.split_k_max(),
        tune.split_k_min_k(),
    );
    Some(Ok(IntelSite {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        y_bf16,
        band: tune.band(),
        tile,
        kind,
        form,
        ks,
        small_k,
    }))
}

fn mm_site(tree: &Tree, mat: T) -> Option<IntelSite> {
    check_mm(tree, mat)?.ok()
}

/// True when `intel_mm` accepts this site.
pub(crate) fn mm_site_accepts(tree: &Tree, mat: T) -> bool {
    check_mm(tree, mat).is_some_and(|r| r.is_ok())
}

/// True when `intel_mm` claims a shallow-K wide-N BF16 site.
pub(crate) fn mm_small_k(tree: &Tree, mat: T) -> bool {
    check_mm(tree, mat).is_some_and(|r| r.is_ok_and(|s| s.small_k))
}

/// Merge Split-K partial planes with the fused epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_mm_reduce",
    sizes = [self.m, self.n, self.ks],
    work = self.m * self.n * self.ks,
    guess = GUESS,
    accepts = red_accepts,
    emits = red_emits,
    needs = Needs {
        lanes: 0,
        group_threads: RED_THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    },
    order = Order::PerConfig,
    source = red_source(self.y_bf16),
    launches = red_launches,
    load = red_load,
)]
struct IntelMmReduce {
    m: usize,
    n: usize,
    ks: usize,
    mode: u32,
    y_bf16: bool,
}

fn red_source(y_bf16: bool) -> Source {
    static CACHE: [std::sync::OnceLock<&'static str>; 2] =
        [std::sync::OnceLock::new(), std::sync::OnceLock::new()];
    let text = *CACHE[usize::from(y_bf16)].get_or_init(|| {
        let prefix = if y_bf16 { "#define Y_BF16 1\n" } else { "" };
        Box::leak(format!("{prefix}{COMMON}{REDUCE}").into_boxed_str())
    });
    Source::only(Backend::Intel, text, "intel_mm_reduce")
}

fn red_accepts(k: &IntelMmReduce, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        _ => {
            let o_bf16 = if per_col(k.mode) {
                bias_bf16(k.mode)
            } else {
                k.y_bf16
            };
            epi_accepts(k.mode, input, 1, o_bf16, form)
        }
    }
}

fn red_emits(k: &IntelMmReduce, form: &dyn Stored) -> bool {
    x_accepts(k.y_bf16, form)
}

fn red_load(r: &IntelMmReduce, _: usize) -> Option<Load> {
    let total = r.m * r.n;
    let groups = total.div_ceil(RED_THREADS);
    let y_elem = if r.y_bf16 { 2 } else { 4 };
    let mut reads = vec![(4 * total * r.ks) as f64];
    push_epi_reads(&mut reads, r.mode, r.y_bf16, r.m, r.n);
    Some(Load {
        threads: groups * RED_THREADS,
        group: RED_THREADS,
        trips: r.ks as f64,
        reads,
        written: (y_elem * total) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn red_launches(r: &IntelMmReduce, step: &Step) -> Vec<Launch> {
    let pick = |on, idx| step.read(if on { idx } else { 0 });
    vec![Launch {
        args: vec![
            step.read(0),
            pick(has_other(r.mode), 1),
            pick(has_bias2(r.mode), 2),
            step.out(),
            Arg::count(r.m),
            Arg::count(r.n),
            Arg::count(r.ks),
            Arg::value(&r.mode),
        ],
        shape: Shape::grid(((r.m * r.n).div_ceil(RED_THREADS), 1), RED_THREADS),
    }]
}

fn propose_intel_mm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) =
        match_epi_site(tree, at, mm_site).or_else(|| match_cuda_site(tree, at, mm_site))?;
    let ks = site.ks;
    let y_bf16 = if epi.mode == 0 {
        site.y_bf16
    } else {
        epi.y_bf16
    };
    // Per-output epilogue operands share `Y_BF16`, so reject mixed dtypes.
    if epi.other.is_some() && !per_col(epi.mode) && epi.o_bf16 != y_bf16 {
        return None;
    }
    let epi_mode = if per_col(epi.mode) && epi.o_bf16 {
        epi.mode | EPI_BIAS_BF16
    } else {
        epi.mode
    };
    let kernel = IntelMm {
        m: site.m,
        n: site.n,
        k: site.k,
        // A split strip writes raw partials.

        // The epilogue rides the reduce pass.
        mode: if ks > 1 { 0 } else { epi_mode },
        x_bf16: site.x_bf16,
        y_bf16: ks == 1 && y_bf16,
        band: site.band,
        tile: site.tile,
        kind: site.kind,
        form: site.form,
        ks,
        bf16_v2: site.kind == MmForm::Bf16 && env_on(BF16_V2_KILL),
    };
    if ks > 1 {
        let reduce = IntelMmReduce {
            m: site.m,
            n: site.n,
            ks,
            mode: epi_mode,
            y_bf16,
        };
        let mut reads = vec![Read::Draft(0)];
        reads.extend(epi.other.map(Read::Node));
        reads.extend(epi.bias2.map(Read::Node));
        return Some(vec![
            Draft::new(
                kernel,
                [Read::Node(site.x), Read::Node(site.w)],
                ks * site.m * site.n,
            ),
            Draft::new(reduce, reads, site.m * site.n),
        ]);
    }
    let mut reads = vec![Read::Node(site.x), Read::Node(site.w)];
    if let Some(other) = epi.other {
        reads.push(Read::Node(other));
    }
    if let Some(bias2) = epi.bias2 {
        reads.push(Read::Node(bias2));
    }
    Some(vec![Draft::new(kernel, reads, site.m * site.n)])
}

fn why_mm(tree: &Tree, at: T) -> Option<String> {
    check_mm(tree, at)?.err()
}

tessera_device::device_rule!(INTEL_LACKS, "intel_mm", propose_intel_mm, why = why_mm);
